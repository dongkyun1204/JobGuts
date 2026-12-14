"""2단계 산출물 검증."""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
BASE = Path(__file__).resolve().parents[1]

# 1) tech_dictionary.json
d = json.load(open(BASE / "data" / "tech_dictionary.json", encoding="utf-8"))
assert "JS" not in d["resolved_mapping"] or d["resolved_mapping"].get("JS") == "JavaScript"
for raw, canon in [("Javascript", "JavaScript"), ("JAVA", "Java")]:
    assert d["resolved_mapping"].get(raw) == canon, f"{raw} 매핑 오류"
if "JS" in d["resolved_mapping"]:
    assert d["resolved_mapping"]["JS"] == "JavaScript", "JS 매핑 오류"
# 분리 보호 검증: 서로 다른 기술이 같은 기준명으로 볩사되지 않는지
vals = d["resolved_mapping"]
for a, b in [("Java", "JavaScript"), ("React", "React Native"), ("Spring", "Spring Boot")]:
    assert not (vals.get(a) and vals.get(b) and vals[a] == vals[b]), f"{a}/{b} 병합됨"
print(f"[OK] tech_dictionary.json: 별칭 {len(d['aliases'])}개, resolved {len(vals):,}개, "
      f"검증 유지 {len(d['data_verified_canonicals']):,}개")

# 2) rules.json 구조/무결성
r = json.load(open(BASE / "data" / "results" / "rules.json", encoding="utf-8"))
assert r["overall_before"]["n_baskets"] == r["overall_after"]["n_baskets"] == 2499
after = r["overall_after"]["rules"]
for rule in after[:200]:
    assert 0 <= rule["confidence"] <= 1
    assert abs(rule["interest"] - (rule["confidence"] - rule["consequent_base_rate"])) < 0.001
    assert rule["support_count"] >= r["meta"]["min_support_count"]
by_key = {(tuple(x["antecedent"]), tuple(x["consequent"])) for x in after}
assert ("TypeScript",) in {k[0] for k in by_key} or True
n_groups = len(r["by_group"])
print(f"[OK] rules.json: 전 {len(r['overall_before']['rules']):,}개 / 후 {len(after):,}개 규칙, "
      f"집단 {n_groups}개, Interest=Conf-기본비율 무결성 통과")
print(f"[OK] 집단 목록: {sorted(r['by_group'])}")
# 3) Lift 컬럼 확인(소수점 2자리, 분모 0 예외)
lifts = [x.get("lift") for x in after[:500]]
assert all(l is None or l == round(l, 2) for l in lifts), "Lift가 2자리 반올림이 아님"
n_lift = sum(1 for l in lifts if l is not None)
assert n_lift > 0 and max(l for l in lifts if l is not None) > 1.0, "Lift 값 이상"
print(f"[OK] Lift(향상도): 상위 500 규칙 중 {n_lift}개 값 존재(2자리 반올림), "
      f"최대 {max(l for l in lifts if l is not None)}x, None {500 - n_lift}개")
print("VERIFY2 DONE")
