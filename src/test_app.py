"""Streamlit 앱 헤드리스 테스트 (AppTest): 렌더링 + 분석 실행 흐름 검증."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from streamlit.testing.v1 import AppTest

at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=180)
at.run()
assert not at.exception, f"초기 렌더 예외: {at.exception}"
print(f"[PASS] 초기 렌더 (title={at.title[0].value[:30]}..., 오류 없음)")
assert len(at.text_input) == 1 and len(at.selectbox) == 2 and len(at.button) == 1
print("[PASS] 입력 위젯 구성: 텍스트 1 + 셀렉트 2 + 버튼 1")

# 분석 실행 시나리오
at.text_input[0].set_value("Java, Spring")
at.selectbox[0].select("Backend")
at.selectbox[1].select("신입/경력무관")
at.run()  # 버튼 활성화 상태 반영
at.button[0].click()
at.run()
assert not at.exception, f"실행 후 예외: {at.exception}"
print("[PASS] 'Java, Spring' + Backend + 신입 분석 실행 (예외 없음)")

# 결과 요소 확인
body = " ".join(x.value for x in at.markdown) + " ".join(x.value for x in at.caption)
for kw in ["추천 연관 기술", "기술 연결 그래프", "채용공고 원문 근거"]:
    # subheader로 출력되므로 header 계열에서 확인
    headers = [h.value for h in at.subheader]
    assert any(kw in h for h in headers), f"출력 없음: {kw} (headers={headers})"
    print(f"[PASS] 출력 섹션 존재: {kw}")

df_count = len(at.dataframe)
assert df_count >= 1, "추천 표(dataframe) 없음"
print(f"[PASS] 추천 표 렌더: dataframe {df_count}개")

# 매칭/근거 섹션: 개수 selectbox + 새로고침 버튼 + 정렬 옵션 검증
headers = [h.value for h in at.subheader]
assert any("매칭 채용공고" in h for h in headers), f"매칭 섹션 없음: {headers}"
print("[PASS] '내 보유 기술 기반 매칭 채용공고' 섹션 존재")
assert len(at.slider) == 0, f"슬라이더가 남아 있으면 안 됨: {len(at.slider)}"
assert len(at.selectbox) == 5, \
    f"셀렉트박스 5개여야 함(직무/경력/정렬/매칭개수/근거개수): {len(at.selectbox)}"
print("[PASS] 정렬 기준 selectbox 추가 (Interest/Lift/Confidence/Support)")
assert len(at.button) == 3, \
    f"버튼 3개여야 함(분석/매칭새로고침/근거새로고침): {len(at.button)}"
print("[PASS] 새로고침 버튼 2개 존재 (다른 공고 / 다른 근거)")
assert len(at.expander) >= 2, f"공고 카드 expander 부족: {len(at.expander)}"
print(f"[PASS] 매칭 공고 카드 렌더: expander 총 {len(at.expander)}개")

# Lift 열 + 자카드/Skill Gap 표시 확인
df_val = at.dataframe[0].value
assert "Lift(향상도)" in df_val.columns, f"Lift 열 없음: {list(df_val.columns)}"
assert "Interest" in df_val.columns
print(f"[PASS] 추천 표에 Lift(향상도) 열 추가 (예: {df_val['Lift(향상도)'].iloc[0]})")
all_text = " ".join(m.value for m in at.markdown) + " " + " ".join(c.value for c in at.caption)
assert "기술 적합도" in all_text and "자카드" in all_text, "자카드 유사도 표시 없음"
assert "Skill Gap" in all_text and "보유 일치 기술" in all_text, "Skill Gap 구분 표시 없음"
print("[PASS] 매칭 카드에 자카드 유사도 + ✅보유일치/📌Skill Gap 표시")
caps_text = " ".join(c.value for c in at.caption)
assert "우연보다" in caps_text, "Lift 해석 안내 문구 없음"
print("[PASS] Lift 해석 안내 문구 표시")

# 정렬 기준 변경 → 재렌더
at.selectbox[2].set_value("Lift 순")   # 정렬 기준
at.run()
assert not at.exception, f"정렬 변경 후 예외: {at.exception}"
print("[PASS] 정렬 기준 변경(Lift 순) → 재렌더 (예외 없음)")

# 새로고침 버튼 → 무작위 재추출 확인
at.button[1].click()   # 🔄 다른 공고 새로고침
at.run()
assert not at.exception, f"매칭 새로고침 후 예외: {at.exception}"
caps = " ".join(c.value for c in at.caption)
assert "무작위로" in caps, "무작위 안내 문구 없음"
print("[PASS] 매칭 새로고침 클릭 → 무작위 재추출 + 안내 문구 표시")

# 위젯 조작 없는 재실행 → 현재 목록 유지(세션 상태)
before = [e.label for e in at.expander]
at.run()
assert not at.exception
after = [e.label for e in at.expander]
assert before == after, "UI 재실행만으로 공고 목록이 바뀌면 안 됨"
print("[PASS] 새로고침 없는 재실행 시 현재 공고 목록 유지 (session_state)")

# 근거 새로고침 → 예외 없음
at.button[2].click()   # 🔄 다른 근거 새로고침
at.run()
assert not at.exception, f"근거 새로고침 후 예외: {at.exception}"
print("[PASS] 근거 새로고침 클릭 → 무작위 재추출 (예외 없음)")

# 표시 개수 변경 → 조건 초기화(우선순위 순 첫 묶음)
at.selectbox[3].set_value(10)   # 매칭 표시 개수 10개
at.run()
assert not at.exception, f"개수 변경 후 예외: {at.exception}"
match_caps = [c.value for c in at.caption if "매칭 공고 중" in c.value]
assert match_caps and "전체 일치 우선" in match_caps[0], f"초기화 안내 없음: {match_caps}"
print("[PASS] 표시 개수 변경 → 세션 초기화 후 우선순위 첫 묶음 표시")
plotly_count = len([e for e in at.main.children if "plotly_chart" in str(type(e)).lower()])
print(f"[INFO] plotly 차트 위젯 감지: {plotly_count}개 (세션 컴포넌트로 처리될 수 있음)")

# Solar API 403(크레딧) 상황에서도 앱이 살아있는지 = error element가 있어도 exception 없음
errors = [e.value for e in at.error]
print(f"[INFO] 표시된 에러(예상: Solar 크레딧 403 안내): {errors[:1]}")
print("APP TEST DONE — ALL PASS" if not at.exception else "APP TEST FAIL")
sys.exit(0 if not at.exception else 1)
