"""에이전트 도구 단위 테스트 (LLM 호출 없이 4개 도구 검증)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import agent

ok = True


def check(name, cond, detail=""):
    global ok
    status = "PASS" if cond else "FAIL"
    if not cond:
        ok = False
    print(f"[{status}] {name} {detail}")


agent.get_backend()
check("backend 로드", True)

# --- 도구 1: lookup_tech_dict ---
r = agent.lookup_tech_dict(["자바", "스프링부트", "Javascript", "리액트"])
check("lookup 한글/별칭 변환", r["resolved_techs"] == ["Java", "JavaScript", "React", "Spring Boot"],
      str(r["resolved_techs"]))
r = agent.lookup_tech_dict(["TS"])
check("lookup 모호 약어 → 확인 요청", r["needs_user_confirmation"] and
      r["needs_user_confirmation"][0]["status"] == "ambiguous")
r = agent.lookup_tech_dict(["아무기술123"])
check("lookup 미등록 → not_found", r["needs_user_confirmation"][0]["status"] == "not_found")

# --- 도구 2: search_association_rules ---
r = agent.search_association_rules(["Java", "Spring"], job_group="Backend", max_results=5)
check("rules 백엔드 조회", len(r["recommendations"]) >= 3 and r["scope"] == "직무/Backend",
      f"scope={r['scope']}, 추천 {len(r['recommendations'])}개")
top = r["recommendations"][0]
check("rules 지표 포함", all(k in top for k in
      ["support_count", "support_ratio", "confidence", "consequent_base_rate", "interest", "lift"]))
if top.get("lift") is not None and top["consequent_base_rate"] > 0:
    check("rules lift 공식(=conf/base)",
          abs(top["lift"] * top["consequent_base_rate"] - top["confidence"]) <= 0.05,
          f"lift={top['lift']}x")
check("rules 보유기술 미포함", "Java" not in [x["tech"] for x in r["recommendations"]])
r = agent.search_association_rules(["PyTorch"], career_group="신입/경력무관")
check("rules 경력 스코프", r["scope"] == "경력/신입/경력무관", r["scope"])

# --- 도구 3: get_posting_evidence ---
r = agent.get_posting_evidence(["Java", "Spring Boot"], job_group="Backend", max_results=2)
check("evidence 근거 추출", r["matched_postings"] > 0 and len(r["evidence"]) == 2,
      f"매칭 {r['matched_postings']}건")
ev = r["evidence"][0]
check("evidence 필드", all(k in ev for k in ["company", "title", "posting_id", "evidence_sentence"]))
check("evidence 문장에 기술 언급", "java" in ev["evidence_sentence"].lower()
      or "spring" in ev["evidence_sentence"].lower())

r = agent.get_posting_evidence(["Java"], job_group="Backend", max_results=10)
check("evidence 최대 10건 발췌", len(r["evidence"]) == 10, f"{len(r['evidence'])}건")
r = agent.get_posting_evidence(["Java"], job_group="Backend", max_results=99)
check("evidence 상한 클램프(99→10)", len(r["evidence"]) <= 10, f"{len(r['evidence'])}건")

# --- 도구 4: verify_and_filter_results ---
r = agent.verify_and_filter_results(
    ["Docker", "Kubernetes", "Java"], ["Java", "Spring"], job_group="Backend")
check("verify 보유 제외", "Java" in r["removed_as_owned"], str(r["removed_as_owned"]))
check("verify 근거 확인", all("status" in x for x in r["kept"] + r["insufficient"]))
techs_kept = {x["tech"]: x for x in r["kept"]}
check("verify Docker 근거 충분", "Docker" in techs_kept and
      techs_kept["Docker"]["evidence_postings"] >= 10)

# --- 보유 기술 매칭 공고 검색 ---
r = agent.search_postings_by_techs(["Java"], job_group="Backend", max_results=5)
check("match 총계", r["matched_postings_total"] > 0, f"{r['matched_postings_total']}건")
check("match 카드 필드", all(k in r["postings"][0] for k in
      ["company", "title", "posting_id", "job_group", "career",
       "matched_techs", "required_techs", "text_snippet"]))
check("match 최대건수 제한", len(r["postings"]) <= 5)
check("match 포함 확인", all("Java" in p["matched_techs"] for p in r["postings"]))
r = agent.search_postings_by_techs(["Java", "Spring"], job_group="Backend", max_results=10)
check("match 전체일치 우선", r["all_match_count"] == 0 or r["postings"][0]["n_matched"] == 2,
      f"전체일치 {r['all_match_count']}건")
nms = [p["n_matched"] for p in r["postings"]]
check("match 일치수 내림차순", nms == sorted(nms, reverse=True), str(nms[:6]))
r = agent.search_postings_by_techs(["Java"], job_group="Backend", max_results=None)
check("match 풀 전체 반환(None)", len(r["postings"]) == r["matched_postings_total"],
      f"{len(r['postings'])}/{r['matched_postings_total']}")
r = agent.get_posting_evidence(["Java", "Spring Boot"], job_group="Backend",
                                max_results=None)
check("evidence 풀 전체 반환(None)", len(r["evidence"]) == r["matched_postings"],
      f"{len(r['evidence'])}/{r['matched_postings']}")

# --- env 로더 ---
key = agent.load_api_key()
check("env 키 로드(src/.env)", bool(key) and key.startswith("up_"), "키 존재만 확인")

print()
print("AGENT TOOLS:", "ALL PASS" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
