"""
JOBGUTS 2단계 — Apriori 연관규칙 분석 (src/apriori_analysis.py)
================================================================
입력 :
  - data/processed/cleaned_jobs.parquet  (1단계 정제 결과)
  - data/tech_dictionary.json            (normalize.py 가 만든 기술 사전)
출력 (data/results/) :
  - rules.json                          : 전체 규칙(Support/Confidence/Interest)
  - comparison1_normalization.{csv,md}  : 정규화 전후 비교
  - comparison2_confidence_interest.{csv,md} : Confidence vs Interest
  - comparison3_groups.{csv,md}         : 직무·경력 집단별 비교 + 근거 공고

실험 통제
  * 장바구니 = 공고 1건, 항목 = 기술 1개. 같은 공고 내 중복 기술은 집합으로 1회만 센다.
  * 정규화 전후 비교는 '동일 공고 집합(기술 목록 1개 이상인 분석 대상 공고) +
    동일 입력 필드(1단계에서 선택한 techs) + 동일 최소 지지도'로 수행해 순수 표기
    통일 효과만 비교한다.
  * 직무·경력 집단 분석은 해당 집단 안에서 지지도·신뢰도·관심도를 모두 독립 계산한다.
  * itemset 크기는 3 이하, 규칙은 confidence >= MIN_CONFIDENCE 만 저장한다.
"""
from __future__ import annotations

import itertools
import json
import re
import sys
from collections import Counter
from datetime import date
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from normalize import apply_mapping  # 기술 사전 적용 함수 재사용

BASE_DIR = Path(__file__).resolve().parents[1]
CLEANED_PATH = BASE_DIR / "data" / "processed" / "cleaned_jobs.parquet"
DICT_PATH = BASE_DIR / "data" / "tech_dictionary.json"
RESULTS_DIR = BASE_DIR / "data" / "results"

JOB_GROUPS = ["Backend", "Frontend", "Fullstack", "Data/AI"]
CAREER_GROUPS = {"ENTRY": "신입/경력무관", "EXP13": "경력(최소1~3년)", "EXP3P": "경력(3년+)"}

MAX_ITEMSET = 3              # 최대 기술 조합 크기
MIN_SUPPORT_COUNT = 20       # 전체 분석 최소 지지도(공고 수)
MIN_SUPPORT_COUNT_GROUP = 10 # 집단별 분석 최소 지지도(공고 수)
MIN_CONFIDENCE = 0.2         # 규칙 저장 기준


# ================================================================ 장바구니 구성
def load_data() -> tuple[pd.DataFrame, dict]:
    df = pd.read_parquet(CLEANED_PATH)
    with open(DICT_PATH, encoding="utf-8") as f:
        dictionary = json.load(f)
    mapping = dictionary["resolved_mapping"]
    return df, mapping


def raw_items(techs) -> set[str]:
    items = techs if techs is not None else []
    return {str(t).strip() for t in items if str(t).strip()}


def build_universe(df: pd.DataFrame) -> pd.DataFrame:
    """분석 대상(직무 4그룹) 중 기술 목록이 1개 이상인 공고 = 장바구니 우주.

    정규화 전후 비교의 '동일한 공고 집합'을 보장하기 위해 원본 표기 기준으로 정의한다.
    """
    mask = df["job_group"].isin(JOB_GROUPS) & df["techs"].map(lambda x: len(raw_items(x)) > 0)
    return df[mask].reset_index(drop=True)


def baskets_from(rows: pd.DataFrame, mapping: dict[str, str] | None) -> list[frozenset]:
    """mapping=None 이면 정규화 전 표기, 아니면 정규화 후 기준명으로 장바구니 생성."""
    out = []
    for techs in rows["techs"]:
        items = apply_mapping(techs, mapping) if mapping else sorted(raw_items(techs))
        out.append(frozenset(items))
    return out


# ================================================================ Apriori 핵심
def frequent_itemsets(baskets: list[frozenset], min_count: int,
                      max_k: int = MAX_ITEMSET) -> dict[int, dict[frozenset, int]]:
    """Apriori: 후보 생성-가지치기-계산. 같은 공고 내 중복 기술은 frozenset이 이미 제거한다."""
    counts: Counter = Counter()
    for b in baskets:
        counts.update(b)
    freq = {1: {frozenset([i]): c for i, c in counts.items() if c >= min_count}}
    f1 = freq[1]
    for k in range(2, max_k + 1):
        prev = freq[k - 1]
        if not prev:
            break
        cand: Counter = Counter()
        for b in baskets:
            if len(b) < k:
                continue
            items = sorted(x for x in b if frozenset([x]) in f1)
            for combo in itertools.combinations(items, k):
                fs = frozenset(combo)
                if k > 2 and not all(fs - {x} in prev for x in fs):
                    continue  # Apriori 가지치기: (k-1)-부분집합이 빈발해야 후보 유지
                cand[fs] += 1
        freq[k] = {fs: c for fs, c in cand.items() if c >= min_count}
        if not freq[k]:
            break
    return freq


def generate_rules(freq: dict[int, dict[frozenset, int]], n_baskets: int,
                   min_conf: float = MIN_CONFIDENCE) -> list[dict]:
    """빈발 항목집합 -> 규칙. 모든 규칙에 Support(건수/비율), Confidence, Interest 계산."""
    rules = []
    for k in (2, 3):
        for fs, cnt in freq.get(k, {}).items():
            items = sorted(fs)
            for r in range(1, k):
                for ante in itertools.combinations(items, r):
                    a, c = frozenset(ante), fs - frozenset(ante)
                    cnt_a = freq[1][a] if r == 1 else freq[r][a]
                    cnt_c = freq[1][c] if k - r == 1 else freq[k - r][c]
                    conf = cnt / cnt_a
                    base = cnt_c / n_baskets
                    rules.append({
                        "antecedent": sorted(a), "consequent": sorted(c),
                        "support_count": cnt,
                        "support_ratio": round(cnt / n_baskets, 4),
                        "confidence": round(conf, 4),
                        "consequent_base_rate": round(base, 4),
                        "interest": round(conf - base, 4),
                        "lift": round(conf / base, 2) if base > 0 else None,  # 분모 0 예외
                    })
    rules = [r for r in rules if r["confidence"] >= min_conf]
    rules.sort(key=lambda r: (-r["support_count"], -r["confidence"]))
    return rules


def rule_key(rule: dict) -> tuple:
    return (tuple(rule["antecedent"]), tuple(rule["consequent"]))


def rule_str(rule: dict) -> str:
    return f"{'+'.join(rule['antecedent'])} → {'+'.join(rule['consequent'])}"


def analyze(baskets: list[frozenset], min_count: int) -> dict:
    freq = frequent_itemsets(baskets, min_count)
    rules = generate_rules(freq, len(baskets))
    return {
        "n_baskets": len(baskets),
        "min_support_count": min_count,
        "n_items_frequent": len(freq.get(1, {})),
        "frequent_itemsets": {
            str(k): [{"items": sorted(fs), "count": c}
                     for fs, c in sorted(freq[k].items(), key=lambda x: (-x[1], sorted(x[0])))]
            for k in (2, 3) if k in freq
        },
        "rules": rules,
    }


# ================================================================ 저장 유틸
def write_csv(path: Path, headers: list[str], rows: list[list]) -> None:
    import csv as _csv
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = _csv.writer(f)
        w.writerow(headers)
        w.writerows(rows)


def md_table(headers: list[str], rows: list[list]) -> str:
    def esc(x):
        return str(x).replace("|", "\\|").replace("\n", " ")
    lines = ["| " + " | ".join(esc(h) for h in headers) + " |",
             "|" + "|".join("---" for _ in headers) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(esc(x) for x in row) + " |")
    return "\n".join(lines)


# ================================================================ 비교 1: 정규화 전후
def comparison1(universe: pd.DataFrame, mapping: dict, before: dict, after: dict) -> list[str]:
    """동일 공고 집합·동일 필드·동일 최소 지지도에서 순수 표기 통일 효과만 비교한다."""
    n_unique_before = len({i for b in baskets_from(universe, None) for i in b})
    n_unique_after = len({i for b in baskets_from(universe, mapping) for i in b})

    # 주요 변환 사례(이 우주 안에서 실제 병합된 표기만)
    freq_raw: Counter = Counter()
    for techs in universe["techs"]:
        freq_raw.update(raw_items(techs))
    conversions = [
        [raw, canon, freq_raw.get(raw, 0)]
        for raw, canon in sorted(mapping.items(), key=lambda kv: -freq_raw.get(kv[0], 0))
        if raw != canon and freq_raw.get(raw, 0) > 0
    ][:15]

    # 상위 규칙 순위 변화: before 상위 10개를 정규화한 키로 after 순위와 비교
    def canon_key(r):
        return (tuple(sorted(mapping.get(x, x) for x in r["antecedent"])),
                tuple(sorted(mapping.get(x, x) for x in r["consequent"])))

    after_rank = {rule_key(r): i for i, r in enumerate(after["rules"], 1)}
    rank_rows, overlap = [], 0
    for i, r in enumerate(before["rules"][:10], 1):
        key = canon_key(r)
        j = after_rank.get(key)
        if j:
            overlap += 1
        rank_rows.append([
            i, rule_str(r), r["support_count"],
            rule_str({"antecedent": key[0], "consequent": key[1]}),
            j if j else "소멸(지지도 미달)", f"{j - i:+d}" if j else "-",
        ])

    metrics = [
        ["분석 공고 집합(장바구니 수)", f"{before['n_baskets']:,}", f"{after['n_baskets']:,}", "동일 집합"],
        ["고유 기술명 수(빈발 항목)", f"{before['n_items_frequent']:,}", f"{after['n_items_frequent']:,}",
         "표기 통일로 감소"],
        ["빈발 2-조합 수", len(before["frequent_itemsets"].get("2", [])),
         len(after["frequent_itemsets"].get("2", [])), "병합으로 지지도 상승"],
        ["빈발 3-조합 수", len(before["frequent_itemsets"].get("3", [])),
         len(after["frequent_itemsets"].get("3", [])), ""],
        ["연관규칙 수(conf≥%.1f)" % MIN_CONFIDENCE, len(before["rules"]), len(after["rules"]), ""],
        ["상위 10규칙의 전후 겹침", overlap, overlap, "같은 규칙이 유지되는 정도"],
    ]

    write_csv(RESULTS_DIR / "comparison1_normalization_metrics.csv",
              ["지표", "정규화 전", "정규화 후", "비고"], metrics)
    write_csv(RESULTS_DIR / "comparison1_normalization_conversions.csv",
              ["원본 표기", "정규화 기준명", "해당 공고 수"], conversions)
    write_csv(RESULTS_DIR / "comparison1_normalization_top_rules.csv",
              ["전_순위", "전_규칙", "전_지지도(공고)", "후_규칙(정규화명)", "후_순위", "순위변화"], rank_rows)

    md = ["# 비교 1 — 기술명 정규화 전후 비교", "",
          f"- 실험 조건: 동일 공고 집합({before['n_baskets']:,}건, 기술 목록 1개 이상), "
          f"동일 입력 필드(techs), 동일 최소 지지도({MIN_SUPPORT_COUNT}공고), itemset≤{MAX_ITEMSET}",
          "", "## 1-1. 핵심 지표", "",
          md_table(["지표", "정규화 전", "정규화 후", "비고"], metrics), "",
          f"- 고유 표기 수(우주 내 전체): {n_unique_before:,} → {n_unique_after:,}", "",
          "## 1-2. 주요 변환 사례 (상위 15)", "",
          md_table(["원본 표기", "정규화 기준명", "해당 공고 수"], conversions), "",
          "## 1-3. 상위 규칙의 순위 변화 (전체 상위 10개 기준)", "",
          md_table(["전 순위", "전 규칙", "전 지지도(공고)", "후 규칙(정규화명)", "후 순위", "변화"],
                   rank_rows), ""]
    (RESULTS_DIR / "comparison1_normalization.md").write_text("\n".join(md), encoding="utf-8")

    print(f"    [비교1] 정규화 전후 (동일 조건: 공고 {before['n_baskets']:,}건, "
          f"min_support={MIN_SUPPORT_COUNT}공고)")
    print(f"      - 빈발 2-조합: {len(before['frequent_itemsets'].get('2', []))}개 → "
          f"{len(after['frequent_itemsets'].get('2', []))}개, "
          f"3-조합: {len(before['frequent_itemsets'].get('3', []))}개 → "
          f"{len(after['frequent_itemsets'].get('3', []))}개")
    print(f"      - 규칙 수: {len(before['rules'])}개 → {len(after['rules'])}개, "
          f"상위 10규칙 겹침 {overlap}개")
    print(f"      - 대표 변환: "
          + ", ".join(f"{r[0]}→{r[1]}({r[2]}공고)" for r in conversions[:5]))
    return md


# ================================================================ 비교 2: Confidence vs Interest
def comparison2(after: dict) -> list[str]:
    rules = after["rules"]
    by_conf = sorted(rules, key=lambda r: (-r["confidence"], -r["support_count"]))[:10]
    by_int = sorted(rules, key=lambda r: (-r["interest"], -r["confidence"]))[:10]
    overlap = {rule_key(r) for r in by_conf} & {rule_key(r) for r in by_int}

    def rows(rs):
        return [[rule_str(r), r["support_count"], r["support_ratio"], r["confidence"],
                 r["consequent_base_rate"], r["interest"]] for r in rs]

    headers = ["규칙", "지지도(공고)", "지지도(비율)", "Confidence", "결과기술 기본비율", "Interest"]
    all_rows = ([r + ["Confidence 상위"] for r in rows(by_conf)]
                + [r + ["Interest 상위"] for r in rows(by_int)])
    write_csv(RESULTS_DIR / "comparison2_confidence_interest.csv", headers + ["구분"], all_rows)

    md = ["# 비교 2 — Confidence 상위 규칙 vs Interest 상위 규칙", "",
          f"- 대상: 정규화 후 전체 규칙 {len(rules):,}개 중 각각 상위 10개 "
          f"(Interest = Confidence − 결과 기술의 기본 등장 비율)", "",
          f"- 두 상위 10 목록의 겹침: **{len(overlap)}개 / 10개**", "",
          "## 2-1. Confidence 상위 10", "", md_table(headers, rows(by_conf)), "",
          "## 2-2. Interest 상위 10", "", md_table(headers, rows(by_int)), "",
          "## 2-3. 해석 포인트", "",
          "- Confidence 상위에는 결과 기술 자체가 흔한 규칙(기본 비율 높음)이 섞일 수 있다.",
          "- Interest는 그 효과를 빼서 실제 동반 관계가 유의미한 규칙을 가려낸다.",
          "- 두 목록에 모두 등장하는 규칙은 안정적으로 강한 동반 관계로 볼 수 있다.", ""]
    (RESULTS_DIR / "comparison2_confidence_interest.md").write_text("\n".join(md), encoding="utf-8")

    print(f"    [비교2] Confidence 상위10 ∩ Interest 상위10 = {len(overlap)}개")
    for tag, rs in (("Conf", by_conf[:3]), ("Int ", by_int[:3])):
        for r in rs:
            print(f"      - {tag}: {rule_str(r)} (conf={r['confidence']:.2f}, "
                  f"기본비율={r['consequent_base_rate']:.2f}, interest={r['interest']:+.2f})")
    return md


# ================================================================ 비교 3: 직무·경력 집단별
def evidence_examples(rows: pd.DataFrame, mapping: dict, ante: list[str], cons: list[str],
                      n: int = 3) -> list[dict]:
    """규칙(antecedent+consequent 전체를 보유한 공고)의 실제 원문 근거를 뽑는다."""
    need = set(ante) | set(cons)
    out = []
    for _, r in rows.iterrows():
        techs = apply_mapping(r["techs"], mapping)
        if not need.issubset(set(techs)):
            continue
        text = r["raw_text"] or ""
        low = text.lower()
        positions = []
        for name in sorted(need, key=len, reverse=True):
            i = low.find(name.lower())
            if i >= 0:
                positions.append((i, i + len(name)))
        snippet = ""
        if positions:
            s = max(0, min(p[0] for p in positions) - 30)
            e = min(len(text), max(p[1] for p in positions) + 40)
            snippet = re.sub(r"\s+", " ", text[s:e]).strip()
        out.append({
            "company": r["company"], "title": r["title"],
            "source": r["source"], "job_id": str(r["job_id"]),
            "career": r["career_group_kr"], "snippet": snippet,
        })
        if len(out) >= n:
            break
    return out


def comparison3(universe: pd.DataFrame, mapping: dict) -> tuple[list[str], dict]:
    by_group: dict[str, dict] = {}
    summary_rows, evidence_rows, md = [], [], [
        "# 비교 3 — 직무·경력 집단별 기술 조합 차이", "",
        f"- 조건: 집단 안에서 지지도·신뢰도·관심도를 모두 독립 계산 "
        f"(최소 지지도 {MIN_SUPPORT_COUNT_GROUP}공고, conf≥{MIN_CONFIDENCE}, itemset≤{MAX_ITEMSET})",
        ""]

    groups: list[tuple[str, pd.DataFrame]] = (
        [(f"직무/{g}", universe[universe["job_group"] == g]) for g in JOB_GROUPS]
        + [(f"경력/{CAREER_GROUPS[c]}", universe[universe["career_group"] == c]) for c in CAREER_GROUPS]
    )
    for name, rows in groups:
        baskets = baskets_from(rows, mapping)
        baskets = [b for b in baskets if b]          # 집단 내 분석은 비어 있지 않은 장바구니만
        if not baskets:
            continue
        res = analyze(baskets, MIN_SUPPORT_COUNT_GROUP)
        by_group[name] = res

        pairs = res["frequent_itemsets"].get("2", [])[:5]
        top_rules = sorted(res["rules"], key=lambda r: -r["interest"])[:3]

        summary_rows.append([name, res["n_baskets"],
                             ", ".join("+".join(p["items"]) + f"({p['count']})" for p in pairs),
                             "; ".join(f"{rule_str(r)} [conf {r['confidence']:.2f}/기본 "
                                       f"{r['consequent_base_rate']:.2f}/I {r['interest']:+.2f}]"
                                       for r in top_rules)])
        md += [f"## {name} (장바구니 {res['n_baskets']:,}개)", "",
               "### 빈발 조합 Top5", "",
               md_table(["기술 조합", "공고 수", "집단 내 비율"],
                        [[" + ".join(p["items"]), p["count"],
                          f"{p['count'] / res['n_baskets']:.1%}"] for p in pairs]), "",
               "### Interest 상위 규칙 Top3", "",
               md_table(["규칙", "지지도(공고)", "Confidence", "결과기술 기본비율", "Interest"],
                        [[rule_str(r), r["support_count"], r["confidence"],
                          r["consequent_base_rate"], r["interest"]] for r in top_rules]), ""]
        if top_rules:  # 대표 규칙 1개의 실제 근거 공고
            sig = top_rules[0]
            ev = evidence_examples(rows, mapping, sig["antecedent"], sig["consequent"])
            md += [f"### 근거 공고 예시 — {rule_str(sig)}", ""]
            for e in ev:
                md.append(f"- **{e['company']}** · {e['title']} ({e['source']}:{e['job_id']}, {e['career']})")
                md.append(f"  - 본문: “{e['snippet'][:150]}”")
                evidence_rows.append([name, rule_str(sig), e["company"], e["title"],
                                      f"{e['source']}:{e['job_id']}", e['snippet'][:200]])
            md.append("")

    write_csv(RESULTS_DIR / "comparison3_groups_summary.csv",
              ["집단", "장바구니 수", "빈발 조합 Top5(공고 수)", "Interest 상위 규칙 Top3"], summary_rows)
    if evidence_rows:
        write_csv(RESULTS_DIR / "comparison3_groups_evidence.csv",
                  ["집단", "대표 규칙", "회사", "공고 제목", "공고 ID", "본문 발췌"], evidence_rows)
    (RESULTS_DIR / "comparison3_groups.md").write_text("\n".join(md), encoding="utf-8")

    print(f"    [비교3] 집단별 분석(집단 내 독립 계산, min_support={MIN_SUPPORT_COUNT_GROUP}공고)")
    for row in summary_rows:
        print(f"      - {row[0]} (n={row[1]:,}): top 조합 {row[2].split(';')[0][:70]}")
    return md, by_group


# ================================================================ main
def main() -> int:
    print("=" * 74)
    print("JOBGUTS 2단계 — Apriori 연관규칙 분석")
    print("=" * 74)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df, mapping = load_data()
    universe = build_universe(df)
    print(f"[1] 분석 대상(장바구니 우주): {len(universe):,}건 "
          f"(직무 {', '.join(JOB_GROUPS)} × 기술 목록 1개 이상)")

    baskets_before = baskets_from(universe, None)
    baskets_after = baskets_from(universe, mapping)
    print(f"[2] Apriori 실행 (itemset≤{MAX_ITEMSET}, min_support={MIN_SUPPORT_COUNT}공고, "
          f"min_conf={MIN_CONFIDENCE})")
    before = analyze(baskets_before, MIN_SUPPORT_COUNT)
    after = analyze(baskets_after, MIN_SUPPORT_COUNT)
    print(f"    - 정규화 전: 빈발항목 {before['n_items_frequent']:,}개, "
          f"규칙 {len(before['rules']):,}개")
    print(f"    - 정규화 후: 빈발항목 {after['n_items_frequent']:,}개, "
          f"규칙 {len(after['rules']):,}개")

    print("[3] 집단별 분석(직무 4그룹 + 경력 3그룹) + 비교3 결과 생성")
    _, by_group = comparison3(universe, mapping)

    payload = {
        "meta": {
            "generated_at": str(date.today()),
            "basket_definition": "공고 1개 = 장바구니, 기술 1개 = 항목(같은 공고 내 중복 1회)",
            "universe": (f"1단계 분석 대상(직무 {', '.join(JOB_GROUPS)}) 중 기술 목록 1개 이상 "
                         f"= {len(universe):,}건. 정규화 전후 동일 집합/동일 필드(techs)"),
            "max_itemset": MAX_ITEMSET,
            "min_support_count": MIN_SUPPORT_COUNT,
            "min_support_count_group": MIN_SUPPORT_COUNT_GROUP,
            "min_confidence": MIN_CONFIDENCE,
            "metrics": ["support_count", "support_ratio", "confidence",
                        "consequent_base_rate", "interest(=confidence-base)", "lift"],
        },
        "overall_before": before,
        "overall_after": after,
        "by_group": by_group,
    }
    with open(RESULTS_DIR / "rules.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)
    print(f"[4] 전체 규칙 저장: rules.json "
          f"(전 {len(before['rules']):,} + 후 {len(after['rules']):,} + 집단별)")

    print("[5] 발표용 비교1·비교2 결과 생성")
    comparison1(universe, mapping, before, after)
    comparison2(after)

    print()
    print("=" * 74)
    print("핵심 요약")
    print("=" * 74)
    n_pairs_b = len(before["frequent_itemsets"].get("2", []))
    n_pairs_a = len(after["frequent_itemsets"].get("2", []))
    print(f"1) 정규화 효과: 빈발 2-조합 {n_pairs_b}개 → {n_pairs_a}개, "
          f"고유 빈발 기술명 {before['n_items_frequent']}개 → {after['n_items_frequent']}개")
    top = after["rules"][:3]
    for r in top:
        print(f"   - {rule_str(r)}: 지지도 {r['support_count']}공고({r['support_ratio']:.1%}), "
              f"conf {r['confidence']:.2f}, interest {r['interest']:+.2f}")
    print("2) Confidence vs Interest 상위 10 겹침과 차이 → comparison2 참고")
    print("3) 직무·경력 집단별 조합 차이 → comparison3 참고")
    print("완료.")
    return 0


if __name__ == "__main__":
    sys.exit(main())





