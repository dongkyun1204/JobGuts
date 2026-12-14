"""
JOBGUTS 3단계 — Upstage Solar 에이전트 (src/agent.py)
=====================================================
1·2단계 산출물을 연결해 사용자의 보유 기술·직무·경력 조건에 맞는 연관 기술을
추천하는 Function Calling 에이전트.

  도구 1  lookup_tech_dict        : 기술 사전 조회(표준명 변환, 모호하면 확인 요청)
  도구 2  search_association_rules: rules.json 에서 연관규칙 조회(Support/Conf/Interest)
  도구 3  get_posting_evidence    : 실제 채용공고 원문 근거 문장 추출
  도구 4  verify_and_filter_results: 보유 기술 제외 + 근거 부족 표시/조건 변경 명시

원칙
  * 모든 통계 수치는 파이썬 도구가 계산한 값만 사용한다(Solar는 수치를 만들지 않는다).
  * 결과는 '공고 내 동시 언급 통계'이며 학습 선후관계나 취업 성공을 의미하지 않는다.

환경 변수: UPSTAGE_API_KEY (.env 는 프로젝트 루트와 src/ 양쪽 모두 확인한다)
"""
from __future__ import annotations

import difflib
import json
import os
import re
import sys
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE_DIR = Path(__file__).resolve().parents[1]
DICT_PATH = BASE_DIR / "data" / "tech_dictionary.json"
RULES_PATH = BASE_DIR / "data" / "results" / "rules.json"
CLEANED_PATH = BASE_DIR / "data" / "processed" / "cleaned_jobs.parquet"

UPSTAGE_BASE_URL = "https://api.upstage.ai/v1"
UPSTAGE_MODEL = os.environ.get("UPSTAGE_MODEL", "solar-pro")

JOB_GROUPS = ["Backend", "Frontend", "Fullstack", "Data/AI"]
CAREER_GROUPS = ["신입/경력무관", "경력(최소1~3년)", "경력(3년+)"]
CAREER_CODE = {"ENTRY": "신입/경력무관", "EXP13": "경력(최소1~3년)", "EXP3P": "경력(3년+)"}
MIN_EVIDENCE_POSTINGS = 10   # '근거 충분' 판단 기준(공고 수)
MAX_EVIDENCE_EXCERPTS = 10   # 도구 3이 한 번에 발췌할 수 있는 근거 공고 상한


class AgentError(RuntimeError):
    """설정 오류(API 키 누락 등)처럼 사용자 안내가 필요한 예외."""


# ================================================================ 환경 설정
def load_api_key() -> str | None:
    """루트 .env 와 src/.env 를 모두 확인해 UPSTAGE_API_KEY 를 읽는다(루트 우선)."""
    load_dotenv(BASE_DIR / ".env")                  # 루트 우선
    load_dotenv(BASE_DIR / "src" / ".env", override=False)  # 없으면 src/.env 도 확인
    key = os.environ.get("UPSTAGE_API_KEY", "").strip()
    return key or None


# ================================================================ 데이터 백엔드
_BACKEND: dict = {}


def _variant_key(name: str) -> str:
    return re.sub(r"[.\s\-_/]", "", name).lower()


def get_backend() -> dict:
    """기술 사전 + 연관규칙 + 정제 공고를 지연 로딩해 공유한다(한 번만 로드)."""
    if _BACKEND:
        return _BACKEND

    import pandas as pd
    from normalize import apply_mapping

    with open(DICT_PATH, encoding="utf-8") as f:
        dictionary = json.load(f)
    with open(RULES_PATH, encoding="utf-8") as f:
        rules_db = json.load(f)
    df = pd.read_parquet(CLEANED_PATH)

    mapping = dictionary["resolved_mapping"]
    backend = {
        "aliases": dictionary["aliases"],                      # 소문자 별칭 -> 기준명
        "mapping": mapping,                                    # 원본 표기 -> 기준명
        "context_verified": dictionary.get("context_verified", {}),
        "protected": dictionary.get("protected_separations", []),
        "rules_db": rules_db,
        "df": df,
        # 공고별 정규화 기술 집합(증거 검색용, 분석 대상만)
        "posting_techs": [
            set(apply_mapping(t, mapping)) if jg in JOB_GROUPS else None
            for t, jg in zip(df["techs"], df["job_group"])
        ],
        "canonical_universe": set(dictionary["aliases"].values()) | set(
            v for v in mapping.values()),
    }
    _BACKEND.update(backend)
    return _BACKEND


# ================================================================ 도구 1: 기술 사전 조회
def _resolve_one(tech: str) -> dict:
    """표기 하나를 기준명으로 변환. 모호하면 확인 질문 정보를 반환한다."""
    b = get_backend()
    t = tech.strip()
    if not t:
        return {"input": tech, "status": "empty"}
    if t in b["mapping"]:
        return {"input": t, "canonical": b["mapping"][t], "status": "ok"}
    low = t.lower()
    if low in b["aliases"]:
        return {"input": t, "canonical": b["aliases"][low], "status": "ok"}
    if low in b["context_verified"]:
        cand = b["context_verified"][low]
        return {"input": t, "status": "ambiguous",
                "candidates": [cand],
                "question": (f"'{t}'는 약어입니다. '{cand}'(으)로 해석할까요? "
                             f"다른 기술을 뜻한다면 정확한 이름을 알려주세요.")}
    # 유사 표기 제안
    known = list(b["aliases"].keys()) + sorted(b["canonical_universe"])
    suggestions = difflib.get_close_matches(low, known, n=3, cutoff=0.75)
    if len(suggestions) == 1 and suggestions[0] in b["aliases"]:
        return {"input": t, "status": "ok", "canonical": b["aliases"][suggestions[0]],
                "note": f"'{t}'를 '{suggestions[0]}' 표기로 인식했습니다."}
    return {"input": t, "status": "not_found",
            "suggestions": [b["aliases"].get(s, s) for s in suggestions],
            "question": (f"'{t}'을(를) 기술 사전에서 찾을 수 없습니다."
                         + (f" 이 중 하나인가요: {', '.join(suggestions)}?" if suggestions else ""))}


def lookup_tech_dict(techs: list[str]) -> dict:
    """도구 1: 사용자 입력 기술을 기술 사전에서 조회해 표준 기술명으로 변환한다."""
    results = [_resolve_one(t) for t in techs]
    resolved = [r["canonical"] for r in results if r.get("status") == "ok"]
    ambiguous = [r for r in results if r.get("status") in ("ambiguous", "not_found")]
    return {
        "resolved_techs": sorted(set(resolved)),
        "details": results,
        "needs_user_confirmation": ambiguous,
        "note": ("Java/JavaScript, React/React Native, Spring/Spring Boot 처럼 "
                 "구분되는 기술은 별개로 유지된다."),
    }


# ================================================================ 도구 2: 연관규칙 조회
def _rule_pool(job_group: str | None, career_group: str | None) -> tuple[str, list[dict], dict]:
    """직무 > 경력 > 전체 순으로 가장 구체적인 규칙 풀을 고른다."""
    b = get_backend()
    by_group = b["rules_db"]["by_group"]
    if job_group:
        key = f"직무/{job_group}"
        if key in by_group:
            return key, by_group[key]["rules"], by_group[key]
    if career_group:
        key = f"경력/{career_group}"
        if key in by_group:
            return key, by_group[key]["rules"], by_group[key]
    pool = b["rules_db"]["overall_after"]
    return "전체(정규화 후)", pool["rules"], pool


def _collect_recommendations(rules: list[dict], owned: set[str]) -> list[dict]:
    cands: dict[str, dict] = {}
    for rule in rules:
        ante, cons = set(rule["antecedent"]), set(rule["consequent"])
        if not (ante & owned) or (cons & owned):
            continue
        strength = len(ante & owned) / len(ante)
        for tech in rule["consequent"]:
            cur = cands.get(tech)
            if cur is None or (strength, rule["support_count"]) > (cur["_s"], cur["support_count"]):
                cands[tech] = {**rule, "_s": strength}
    ranked = sorted(cands.values(), key=lambda r: (-r["_s"], -r["support_count"], -r["interest"]))
    return [{
        "tech": t, "rule": f"{'+'.join(r['antecedent'])} → {t}",
        "antecedent": r["antecedent"],
        "support_count": r["support_count"], "support_ratio": r["support_ratio"],
        "confidence": r["confidence"], "consequent_base_rate": r["consequent_base_rate"],
        "interest": r["interest"], "lift": r.get("lift"),
    } for r in ranked for t in r["consequent"]]


def search_association_rules(techs: list[str], job_group: str | None = None,
                             career_group: str | None = None, max_results: int = 10) -> dict:
    """도구 2: 보유 기술을 조건부로 하는 연관규칙을 조회한다.

    antecedent 가 보유 기술과 교집합이 있고 consequent 는 보유 밖인 규칙 중
    (antecedent 일치 강도, 지지도) 순으로 상위를 반환한다.
    집단 내 규칙이 부족하면 전체 규칙으로 확대한 사실을 명시한다(조건 변경).
    """
    lookup = lookup_tech_dict(techs)
    owned = set(lookup["resolved_techs"])
    if not owned:
        return {"error": "인식된 보유 기술이 없습니다. lookup_tech_dict 결과를 확인하세요.",
                "lookup": lookup}

    scope, rules, meta = _rule_pool(job_group, career_group)
    recs = _collect_recommendations(rules, owned)[:max_results]

    condition_note = None
    if not recs and scope != "전체(정규화 후)":
        scope, rules, meta = _rule_pool(None, None)
        recs = _collect_recommendations(rules, owned)[:max_results]
        condition_note = ("요청 집단에서 조건을 만족하는 규칙이 부족해 "
                          "전체 공고 집합으로 범위를 확대했습니다(조건 변경 명시).")

    return {
        "scope": scope, "n_baskets_in_scope": meta["n_baskets"],
        "owned_techs_used": sorted(owned),
        "recommendations": recs, "condition_note": condition_note,
        "unresolved_inputs": lookup["needs_user_confirmation"],
        "metric_definition": {
            "support_count/ratio": "기술 조합이 등장한 공고 수 / 전체 공고 중 비율",
            "confidence": "조건 기술을 포함한 공고 중 결과 기술도 포함한 비율",
            "interest": "confidence - 결과 기술의 기본 등장 비율",
            "lift": "향상도 = confidence / 결과 기술의 기본 등장 비율 "
                    "(1.0 초과면 우연보다 함께 요구되는 양의 연관관계)",
        },
    }


# ================================================================ 도구 3: 공고 원문 근거
def _evidence_sentence(text: str, techs: list[str]) -> str:
    low = text.lower()
    pos = []
    for name in sorted(techs, key=len, reverse=True):
        i = low.find(name.lower())
        if i >= 0:
            pos.append((i, i + len(name)))
    if not pos:
        return re.sub(r"\s+", " ", text[:120]).strip()
    s, e = max(0, min(p[0] for p in pos) - 30), min(len(text), max(p[1] for p in pos) + 50)
    return re.sub(r"\s+", " ", text[s:e]).strip()


def _scope_mask(job_group: str | None, career_group: str | None) -> list[bool]:
    """직무·경력 조건에 맞는 분석 대상 공고 마스크(둘 다 없으면 분석 대상 전체)."""
    b = get_backend()
    df = b["df"]
    mask = df["job_group"].isin(JOB_GROUPS)
    if job_group:
        mask &= df["job_group"] == job_group
    if career_group:
        mask &= df["career_group_kr"] == career_group
    return mask.tolist()


def get_posting_evidence(techs: list[str], job_group: str | None = None,
                         career_group: str | None = None,
                         max_results: int | None = 3) -> dict:
    """도구 3: 기술 조합이 실제로 함께 등장한 공고의 회사·직무명·본문 근거 문장.

    발췌 건수를 명시한 경우 1 ~ MAX_EVIDENCE_EXCERPTS(10) 건으로 제한하고(초과 요청은
    잘린다), max_results=None 이면 매칭된 전체 공고의 근거를 반환한다(웹 새로고침용 풀).
    """
    if max_results is not None:
        max_results = max(1, min(int(max_results), MAX_EVIDENCE_EXCERPTS))
    b = get_backend()
    lookup = lookup_tech_dict(techs)
    need = set(lookup["resolved_techs"])
    if not need:
        return {"error": "인식된 기술이 없습니다.", "lookup": lookup}
    mask = _scope_mask(job_group, career_group)

    matched, evidence = 0, []
    for i, techs_set in enumerate(b["posting_techs"]):
        if not mask[i] or techs_set is None or not need.issubset(techs_set):
            continue
        matched += 1
        if max_results is None or len(evidence) < max_results:
            row = b["df"].iloc[i]
            evidence.append({
                "company": row["company"], "title": row["title"],
                "job_group": row["job_group"], "career": row["career_group_kr"],
                "posting_id": f"{row['source']}:{row['job_id']}",
                "evidence_sentence": _evidence_sentence(row["raw_text"], sorted(need)),
            })
    return {
        "techs_searched": sorted(need), "scope_filters": {
            "job_group": job_group, "career_group": career_group},
        "matched_postings": matched, "evidence": evidence,
        "note": "근거 문장은 공고 본문(raw_text)에서 기술명이 등장한 부분을 발췌한 것이다.",
    }


# ================================================================ 도구 4: 검증·필터
def verify_and_filter_results(recommended_techs: list[str], owned_techs: list[str],
                              job_group: str | None = None,
                              career_group: str | None = None) -> dict:
    """도구 4: 보유 기술 제외 + 근거 공고 수 확인(부족하면 자료 부족/조건 변경 명시)."""
    b = get_backend()
    lookup = lookup_tech_dict(owned_techs)
    owned = set(lookup["resolved_techs"])
    mask = _scope_mask(job_group, career_group)

    kept, removed, insufficient = [], [], []
    for tech in recommended_techs:
        canon = _resolve_one(tech).get("canonical", tech)
        if canon in owned:
            removed.append(canon)
            continue
        postings = sum(1 for i, s in enumerate(b["posting_techs"])
                       if mask[i] and s is not None and canon in s)
        item = {"tech": canon, "evidence_postings": postings}
        if postings < MIN_EVIDENCE_POSTINGS:
            item["status"] = f"자료 부족(조건 내 근거 공고 {postings}건 < {MIN_EVIDENCE_POSTINGS}건)"
            insufficient.append(item)
        else:
            item["status"] = "근거 충분"
            kept.append(item)

    note = None
    if not kept and (job_group or career_group):
        wide = _scope_mask(None, None)
        wide_counts = {}
        for item in insufficient:
            wide_counts[item["tech"]] = sum(
                1 for i, s in enumerate(b["posting_techs"])
                if wide[i] and s is not None and item["tech"] in s)
        note = ("선택 집단에서 근거가 부족합니다. 직무·경력 조건을 넓히면 "
                + ", ".join(f"{k} {v}건" for k, v in wide_counts.items())
                + " 의 근거 공고를 확보할 수 있습니다(조건 변경 명시).")
    return {"owned_techs": sorted(owned), "removed_as_owned": sorted(set(removed)),
            "kept": kept, "insufficient": insufficient, "relaxation_note": note,
            "min_evidence_postings": MIN_EVIDENCE_POSTINGS}


# ================================================================ 보유 기술 매칭 공고 검색(웹 전용)
def search_postings_by_techs(techs: list[str], job_group: str | None = None,
                             career_group: str | None = None,
                             max_results: int | None = 10) -> dict:
    """보유 기술(표준명)을 요구하는 채용공고 검색. 웹 '매칭 채용공고' 섹션용.

    직무·경력 필터를 적용해 입력 기술과 1개라도 겹치는 공고를 찾는다.
    입력 기술을 모두 포함한 공고(전체 일치)를 우선하고, 나머지는 겹치는 기술
    수 내림차순(일부 일치)으로 함께 반환한다.
    max_results=None 이면 매칭된 전체 공고를 반환한다(웹 새로고침 무작위 추출용 풀).
    """
    if max_results is not None:
        max_results = max(1, min(int(max_results), 200))
    b = get_backend()
    lookup = lookup_tech_dict(techs)
    owned = set(lookup["resolved_techs"])
    if not owned:
        return {"error": "인식된 기술이 없습니다.", "lookup": lookup}
    mask = _scope_mask(job_group, career_group)

    all_rows: list[tuple[int, set[str]]] = []
    partial_rows: list[tuple[int, set[str]]] = []
    total = 0
    for i, techs_set in enumerate(b["posting_techs"]):
        if not mask[i] or techs_set is None:
            continue
        overlap = owned & techs_set
        if not overlap:
            continue
        total += 1
        (all_rows if len(overlap) == len(owned) else partial_rows).append((i, overlap))
    partial_rows.sort(key=lambda p: -len(p[1]))

    def to_record(i: int, overlap: set[str]) -> dict:
        row = b["df"].iloc[i]
        return {
            "company": row["company"], "title": row["title"],
            "posting_id": f"{row['source']}:{row['job_id']}",
            "job_group": row["job_group"], "career": row["career_group_kr"],
            "matched_techs": sorted(overlap), "n_matched": len(overlap),
            "required_techs": sorted(b["posting_techs"][i]),
            "text_snippet": _evidence_sentence(row["raw_text"], sorted(overlap)),
        }

    selected = [to_record(i, ov) for i, ov in (all_rows + partial_rows)]
    if max_results is not None:
        selected = selected[:max_results]
    return {
        "techs_searched": sorted(owned),
        "filters": {"job_group": job_group, "career_group": career_group},
        "matched_postings_total": total,
        "all_match_count": len(all_rows),
        "partial_match_count": len(partial_rows),
        "postings": selected,
    }


# ================================================================ 에이전트(OpenAI 호환 FC)
TOOL_SPECS = [
    {"type": "function", "function": {
        "name": "lookup_tech_dict",
        "description": "사용자 입력 기술을 JOBGUTS 기술 사전에서 조회해 표준 기술명으로 변환한다. "
                       "별칭이 모호하거나 사전에 없으면 확인 질문 정보를 반환한다.",
        "parameters": {"type": "object", "properties": {
            "techs": {"type": "array", "items": {"type": "string"},
                      "description": "사용자가 입력한 기술명 목록"}},
            "required": ["techs"]}}},
    {"type": "function", "function": {
        "name": "search_association_rules",
        "description": "2단계에서 계산한 연관규칙(rules.json)에서 보유 기술을 조건부로 하는 "
                       "규칙을 조회한다. Support(공고 수·비율), Confidence, Interest, Lift(향상도)를 반환한다.",
        "parameters": {"type": "object", "properties": {
            "techs": {"type": "array", "items": {"type": "string"}, "description": "표준 기술명 목록"},
            "job_group": {"type": "string", "enum": JOB_GROUPS, "description": "관심 직무(선택)"},
            "career_group": {"type": "string", "enum": CAREER_GROUPS, "description": "경력 구분(선택)"},
            "max_results": {"type": "integer", "description": "반환할 규칙 수(기본 10)"}},
            "required": ["techs"]}}},
    {"type": "function", "function": {
        "name": "get_posting_evidence",
        "description": "기술 조합이 실제로 함께 등장한 채용공고의 회사명·직무명·본문 근거 문장을 추출한다.",
        "parameters": {"type": "object", "properties": {
            "techs": {"type": "array", "items": {"type": "string"}, "description": "함께 등장을 확인할 기술 목록"},
            "job_group": {"type": "string", "enum": JOB_GROUPS, "description": "직무 필터(선택)"},
            "career_group": {"type": "string", "enum": CAREER_GROUPS, "description": "경력 필터(선택)"},
            "max_results": {"type": "integer", "description": "발췌 건수(1~10, 기본 3)"}},
            "required": ["techs"]}}},
    {"type": "function", "function": {
        "name": "verify_and_filter_results",
        "description": "추천 기술 중 사용자가 이미 보유한 기술을 제외하고, 근거 공고 수가 부족한 "
                       "항목을 표시한다. 조건 완화 필요 시 안내 문구를 반환한다.",
        "parameters": {"type": "object", "properties": {
            "recommended_techs": {"type": "array", "items": {"type": "string"}, "description": "검증할 추천 기술"},
            "owned_techs": {"type": "array", "items": {"type": "string"}, "description": "사용자 보유 기술"},
            "job_group": {"type": "string", "enum": JOB_GROUPS, "description": "직무 필터(선택)"},
            "career_group": {"type": "string", "enum": CAREER_GROUPS, "description": "경력 필터(선택)"}},
            "required": ["recommended_techs", "owned_techs"]}}},
]

TOOL_FUNCTIONS = {
    "lookup_tech_dict": lookup_tech_dict,
    "search_association_rules": search_association_rules,
    "get_posting_evidence": get_posting_evidence,
    "verify_and_filter_results": verify_and_filter_results,
}

SYSTEM_PROMPT = """당신은 국내 IT 채용공고 기술 조합 분석 프로젝트(JOBGUTS)의 추천 비서다.
사용자의 보유 기술·관심 직무·경력 조건에서 추가로 살펴볼 기술을 연관규칙과 실제 공고 근거와 함께 안내한다.

[작업 절차]
1. lookup_tech_dict 으로 사용자 기술을 표준명으로 변환한다. 별칭이 모호하거나(예: 'TS', 'RN') 사전에 없으면
   확인 질문을 사용자에게 먼저 던지고 답을 기다린다. Java/JavaScript, React/React Native,
   Spring/Spring Boot 는 서로 다른 기술이므로 절대 섞지 않는다.
2. search_association_rules 로 직무·경력 조건에 맞는 규칙을 조회한다.
3. 대표 추천 기술 2~3개에 대해 get_posting_evidence 로 실제 공고 근거를 확인한다.
4. verify_and_filter_results 로 보유 기술을 제외하고 근거 부족 항목을 걸러낸 뒤 최종 답을 만든다.

[엄수 규칙]
- 모든 수치(Support 건수·비율, Confidence, Interest, 근거 공고 수)는 도구가 반환한 값만 그대로 인용한다.
  절대 수치를 추측하거나 만들지 않는다. 도구 결과에 없는 통계는 말하지 않는다.
- 이미 보유한 기술은 추천 목록에서 제외하고, 근거 공고 수가 기준 미만이면 '자료 부족'으로 표시한다.
- 조건을 확대해 결과를 냈다면 반드시 그 사실을 명시한다.
- Support(건수와 비율 구분), Confidence, Interest(=Confidence − 결과 기술의 기본 등장 비율),
  Lift(향상도 = Confidence ÷ 결과 기술의 기본 등장 비율, 1.0 초과면 양의 연관관계)의 의미를
  처음 소개할 때 한 줄씩 설명한다.
- 최종 답변 마지막에 반드시 다음 문구를 포함한다:
  "이 결과는 채용공고 내 동시 언급 통계이며, 학습 선후관계나 취업 성공을 보장하지 않습니다.\""""


class SolarAgent:
    """Upstage Solar(OpenAI 호환 API) 기반 Function Calling 에이전트."""

    def __init__(self, api_key: str | None = None):
        from openai import OpenAI
        self.api_key = api_key or load_api_key()
        if not self.api_key:
            raise AgentError(
                "UPSTAGE_API_KEY 가 설정되지 않았습니다. 프로젝트 루트 또는 src/ 의 "
                ".env 파일에 UPSTAGE_API_KEY=... 를 추가하세요.")
        self.client = OpenAI(api_key=self.api_key, base_url=UPSTAGE_BASE_URL)
        self.model = UPSTAGE_MODEL
        self.tool_log: list[dict] = []

    def _execute(self, name: str, arguments: str) -> dict:
        try:
            args = json.loads(arguments or "{}")
            result = TOOL_FUNCTIONS[name](**args)
        except Exception as e:  # 도구 오류도 모델에게 전달해 재시도하게 한다
            result = {"error": f"{type(e).__name__}: {e}"}
        try:
            parsed_args = json.loads(arguments or "{}")
        except Exception:
            parsed_args = {}
        self.tool_log.append({
            "tool": name, "arguments": parsed_args,
            "summary": self._summarize(name, result),
        })
        return result

    @staticmethod
    def _summarize(name: str, result) -> str:
        if not isinstance(result, dict):
            return str(result)[:200]
        if name == "lookup_tech_dict":
            return (f"표준명 {len(result.get('resolved_techs', []))}개 인식, "
                    f"확인 필요 {len(result.get('needs_user_confirmation', []))}개")
        if name == "search_association_rules":
            recs = result.get("recommendations", [])
            return (f"범위={result.get('scope')}, 추천 {len(recs)}개"
                    + (f" (예: {recs[0]['tech']} 지지도 {recs[0]['support_count']}공고)" if recs else ""))
        if name == "get_posting_evidence":
            return (f"근거 공고 {result.get('matched_postings', 0)}건 중 "
                    f"{len(result.get('evidence', []))}건 발췌")
        if name == "verify_and_filter_results":
            return (f"유지 {len(result.get('kept', []))}개, 보유 제외 "
                    f"{len(result.get('removed_as_owned', []))}개, 자료 부족 "
                    f"{len(result.get('insufficient', []))}개")
        return json.dumps(result, ensure_ascii=False)[:200]

    def run(self, user_input: str, job_group: str | None = None,
            career_group: str | None = None, max_turns: int = 8) -> dict:
        """에이전트 루프. 반환: {answer, tool_log, model}."""
        self.tool_log = []
        context = (f"[사용자 조건] 보유 기술 입력: {user_input}\n"
                   f"관심 직무: {job_group or '선택 안 함'}\n"
                   f"경력 구분: {career_group or '선택 안 함'}\n"
                   f"위 조건으로 작업 절차에 따라 도구를 사용해 답변하세요.")
        messages = [{"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": context}]
        last_content = ""
        for _ in range(max_turns):
            resp = self.client.chat.completions.create(
                model=self.model, messages=messages,
                tools=TOOL_SPECS, temperature=0.2)
            msg = resp.choices[0].message
            if getattr(msg, "tool_calls", None):
                messages.append({"role": "assistant", "content": msg.content or "",
                                 "tool_calls": [tc.model_dump() for tc in msg.tool_calls]})
                for tc in msg.tool_calls:
                    result = self._execute(tc.function.name, tc.function.arguments)
                    messages.append({"role": "tool", "tool_call_id": tc.id,
                                     "content": json.dumps(result, ensure_ascii=False)})
                continue
            last_content = msg.content or ""
            break
        return {"answer": last_content or "(응답 없음)", "tool_log": self.tool_log,
                "model": self.model}


if __name__ == "__main__":  # 간단 CLI: 도구 백엔드 스모크
    get_backend()
    print("[backend] 로드 완료")
    print(json.dumps(lookup_tech_dict(["자바", "스프링부트", "TS"]), ensure_ascii=False, indent=2))





