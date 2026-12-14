"""
JOBGUTS 3단계 — Streamlit 웹 애플리케이션 (app.py)
===================================================
보유 기술·관심 직무·경력을 입력하면 Upstage Solar 에이전트가 4개 도구를 호출해
연관 기술을 추천하고, 근거 공고 원문·기술 연결 그래프를 함께 보여준다.

실행: streamlit run app.py
환경: UPSTAGE_API_KEY (.env — 프로젝트 루트 또는 src/ 위치 모두 자동 인식)
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import networkx as nx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import agent as jobguts  # src/agent.py — 도구 + SolarAgent

st.set_page_config(page_title="JOBGUTS — IT 채용공고 기술 조합 분석",
                   page_icon="🧩", layout="wide")

JOB_OPTIONS = ["전체", "Backend", "Frontend", "Fullstack", "Data/AI"]
CAREER_OPTIONS = ["전체", "신입/경력무관", "경력(최소1~3년)", "경력(3년+)"]
DISCLAIMER = ("※ 본 결과는 채용공고 내 **동시 언급 통계**이며, 학습 선후관계나 "
              "취업 성공을 보장하지 않습니다.")


# ================================================================ 캐시 리소스
@st.cache_resource(show_spinner="기술 사전·연관규칙·채용공고 데이터를 불러오는 중...")
def load_backend() -> bool:
    jobguts.get_backend()
    return True


@st.cache_resource
def get_solar_agent():
    try:
        return jobguts.SolarAgent(), None
    except jobguts.AgentError as e:
        return None, str(e)


def parse_techs(raw: str) -> list[str]:
    parts = [p.strip() for p in raw.replace(",", " ").split()]
    return [p for p in parts if p]


def select_postings(state_key: str, pool_size: int, n: int, cond_key: tuple,
                    refresh: bool) -> tuple[list[int], bool]:
    """공고 묶음 선택 상태 관리(st.session_state).

    - 조건 변경(보유 기술·직무·경력·표시 개수) 또는 최초: 우선순위 순서의 첫 N개로
      초기화해 '새 조건에 맞는 첫 공고 묶음'을 보여준다.
    - 새로고침 버튼: 전체 풀에서 무작위 N개를 다시 뽑는다(전체 < N이면 전체 그대로).
    - 그 외 UI 조작(그래프·다른 옵션 등): 세션에 저장된 선택을 그대로 유지한다.
    반환: (선택된 풀 인덱스 목록, 무작위 추출 여부)
    """
    cur = st.session_state.get(state_key)
    if cur is None or cur["cond"] != cond_key:
        sel = list(range(min(n, pool_size)))
        st.session_state[state_key] = {"cond": cond_key, "sel": sel, "random": False}
    elif refresh:
        if n >= pool_size:
            sel = list(range(pool_size))  # 전체가 N보다 적으면 전체를 그대로 표시
        else:
            sel = random.sample(range(pool_size), n)
        st.session_state[state_key] = {"cond": cond_key, "sel": sel, "random": True}
    return st.session_state[state_key]["sel"], st.session_state[state_key]["random"]


# ================================================================ 기술 그래프
def build_graph(owned: list[str], recommendations: list[dict]):
    """보유 기술 -> 추천 기술 연결 그래프(networkx)와 plotly figure 를 만든다."""
    G = nx.Graph()
    for t in owned:
        G.add_node(t, kind="owned")
    for rec in recommendations:
        G.add_node(rec["tech"], kind="recommended")
        for src_tech in rec["antecedent"]:
            if src_tech in owned:
                G.add_edge(src_tech, rec["tech"], weight=rec["support_count"],
                           rule=rec["rule"], conf=rec["confidence"],
                           interest=rec["interest"])
    if G.number_of_nodes() == 0:
        return None
    pos = nx.spring_layout(G, seed=42, k=1.6 / max(1, len(G) ** 0.5))

    edge_traces = []
    for u, v, data in G.edges(data=True):
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        edge_traces.append(go.Scatter(
            x=[x0, x1, None], y=[y0, y1, None], mode="lines",
            line=dict(width=1.5 + min(data["weight"], 200) / 60, color="#aab3bd"),
            hoverinfo="text",
            text=(f"{data['rule']}<br>Support {data['weight']}공고 · "
                  f"Conf {data['conf']:.2f} · Interest {data['interest']:+.2f}"),
            hoverlabel=dict(font=dict(size=12)),
        ))
    node_x, node_y, node_text, node_color, node_size = [], [], [], [], []
    for n, data in G.nodes(data=True):
        x, y = pos[n]
        node_x.append(x)
        node_y.append(y)
        is_owned = data["kind"] == "owned"
        node_color.append("#2f6fde" if is_owned else "#f28c28")
        deg = G.degree(n)
        node_size.append(26 if is_owned else 18 + 6 * deg)
        node_text.append(("보유: " if is_owned else "추천: ") + n)
    node_trace = go.Scatter(
        x=node_x, y=node_y, mode="markers+text", text=[n for n in G.nodes()],
        textposition="top center", hoverinfo="text", hovertext=node_text,
        marker=dict(color=node_color, size=node_size, line=dict(width=1, color="#ffffff")))
    fig = go.Figure(data=edge_traces + [node_trace])
    fig.update_layout(
        title="기술 연결 그래프 (파랑=보유, 주황=추천 / 선이 굵을수록 근거 공고 多)",
        showlegend=False, hovermode="closest", margin=dict(l=20, r=20, t=50, b=20),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        height=520)
    return fig


# ================================================================ 사이드바
with st.sidebar:
    st.header("🧩 JOBGUTS")
    st.caption("국내 IT 채용공고 기술 조합 분석 · Upstage Solar 에이전트")
    st.divider()
    st.subheader("지표 정의")
    st.markdown(
        "- **Support(공고 수/비율)**: 기술 조합이 등장한 공고 수와 비율\n"
        "- **Confidence**: 조건 기술을 포함한 공고 중 결과 기술도 포함한 비율\n"
        "- **Interest**: Confidence − 결과 기술의 기본 등장 비율")
    st.divider()
    st.subheader("데이터")
    b = load_backend() and jobguts.get_backend()
    st.markdown(
        f"- 분석 대상 공고: **{sum(1 for s in b['posting_techs'] if s):,}건**\n"
        f"- 연관규칙(정규화 후): **{len(b['rules_db']['overall_after']['rules']):,}개**\n"
        f"- 기술 사전 별칭: **{len(b['aliases']):,}개**")
    st.divider()
    st.caption(DISCLAIMER)

# ================================================================ 입력
st.title("🧩 JOBGUTS — 어떤 기술을 함께 살펴볼까?")
st.caption("보유 기술과 조건을 입력하면 Solar 에이전트가 기술 사전·연관규칙·실제 공고를 "
           "차례로 조회(도구 호출)해 추가 기술을 추천합니다.")

c1, c2, c3 = st.columns([2, 1, 1])
with c1:
    techs_input = st.text_input("보유 기술 (쉼표로 구분)", placeholder="예: Java, Spring")
with c2:
    job_sel = st.selectbox("관심 직무", JOB_OPTIONS)
with c3:
    career_sel = st.selectbox("경력 구분", CAREER_OPTIONS)

job_group = None if job_sel == "전체" else job_sel
career_group = None if career_sel == "전체" else career_sel

if st.button("🔍 분석 실행", type="primary", disabled=not techs_input.strip()):
    user_techs = parse_techs(techs_input)

    # ---- 도구 1: 기술 사전 조회(모호하면 안내) ----
    lookup = jobguts.lookup_tech_dict(user_techs)
    for item in lookup["needs_user_confirmation"]:
        st.warning(f"**{item.get('question', item['input'])}** (이번 분석에서는 제외됨)")
    owned = lookup["resolved_techs"]
    if not owned:
        st.error("인식 가능한 기술이 없습니다. 예: Java, Spring, React, Python ...")
        st.stop()
    # ---- 도구 2·4 계산 + Solar 에이전트(버튼 클릭 시 1회만 실행해 세션에 저장) ----
    with st.spinner("연관규칙 조회·검증, Solar 에이전트 실행 중..."):
        rules_result = jobguts.search_association_rules(user_techs, job_group, career_group)
        verify = jobguts.verify_and_filter_results(
            [r["tech"] for r in rules_result["recommendations"]],
            user_techs, job_group, career_group)
        solar_answer, solar_log, solar_error = "", [], None
        solar, agent_err = get_solar_agent()
        if solar is None:
            solar_error = f"에이전트 초기화 실패: {agent_err}"
        else:
            try:
                out = solar.run(", ".join(user_techs), job_group, career_group)
                solar_answer, solar_log = out["answer"], out["tool_log"]
            except Exception as e:
                solar_error = f"{type(e).__name__}: {e}"
    st.session_state["run"] = {"user_techs": user_techs, "owned": owned,
                               "job": job_group, "career": career_group}
    st.session_state["analysis"] = {"rules": rules_result, "verify": verify,
                                    "solar_answer": solar_answer, "solar_log": solar_log,
                                    "solar_error": solar_error}

# ================================================================ 결과 출력
if "analysis" in st.session_state:
    run = st.session_state["run"]
    a = st.session_state["analysis"]
    owned, job_group, career_group = run["owned"], run["job"], run["career"]
    st.info(f"인식된 보유 기술: **{', '.join(owned)}**"
            + (f" · 직무: {job_group}" if job_group else "")
            + (f" · 경력: {career_group}" if career_group else ""))

    # ---- 저장된 분석 결과 표시 ----
    rules_result = a["rules"]
    recs = rules_result["recommendations"]
    if rules_result.get("condition_note"):
        st.warning(rules_result["condition_note"])
    verify = a["verify"]
    kept_set = {x["tech"]: x for x in verify["kept"]}
    recs_final = [r for r in recs if r["tech"] in kept_set]

    # ---- Solar 에이전트 결과(버튼 클릭 시 실행한 값) ----
    with st.expander("🤖 Solar 에이전트 실행 과정 (도구 호출)", expanded=True):
        if a["solar_error"]:
            st.error(f"Solar 에이전트를 사용할 수 없습니다: {a['solar_error']}")
            st.caption("Upstage 콘솔(https://console.upstage.ai/billing)에서 크레딧/키 상태를 "
                       "확인하세요. 아래 로컬 계산 결과는 그대로 표시됩니다.")
        else:
            for call in a["solar_log"]:
                st.markdown(f"- `{call['tool']}` — {call['summary']}")
    if a["solar_answer"]:
        st.subheader("🤖 Solar 에이전트 추천 답변")
        st.markdown(a["solar_answer"])
        st.caption(DISCLAIMER)

    # ---- 추천 기술 표(정렬 기준 선택 + Lift 지표) ----
    st.subheader("📊 추천 연관 기술 (도구 계산 값)")
    recs_sorted: list[dict] = []
    if recs_final:
        c_sort, _ = st.columns([2, 3])
        with c_sort:
            sort_by = st.selectbox(
                "정렬 기준",
                options=["Interest 순", "Lift 순", "Confidence 순", "Support(공고 수) 순"],
                index=0, key="sort_recs")

        def _sort_key(r: dict):
            if sort_by == "Lift 순":
                return -(r.get("lift") or 0.0)
            if sort_by == "Confidence 순":
                return -r["confidence"]
            if sort_by == "Support(공고 수) 순":
                return -r["support_count"]
            return -r["interest"]

        recs_sorted = sorted(recs_final, key=_sort_key)
        table = pd.DataFrame([{
            "기술": r["tech"], "근거 규칙": r["rule"],
            "Support(공고 수)": r["support_count"],
            "Support(비율)": f"{r['support_ratio']:.1%}",
            "Confidence": f"{r['confidence']:.2f}",
            "결과기술 기본비율": f"{r['consequent_base_rate']:.2f}",
            "Interest": f"{r['interest']:+.2f}",
            "Lift(향상도)": f"{r['lift']:.2f}x" if r.get("lift") is not None else "N/A(분모 0)",
            "근거 상태": kept_set[r["tech"]]["status"],
        } for r in recs_sorted])
        st.dataframe(table, hide_index=True, width="stretch")
        st.caption(f"규칙 범위: {rules_result['scope']} "
                   f"(장바구니 {rules_result['n_baskets_in_scope']:,}건) · "
                   f"보유 기술 제외: {', '.join(verify['removed_as_owned']) or '없음'}"
                   + (f" · 자료 부족 제외: {', '.join(x['tech'] for x in verify['insufficient'])}"
                      if verify["insufficient"] else ""))
        st.caption("※ Lift > 1.0 이면 두 기술이 우연보다 더 자주 함께 요구되는 양의 연관관계를 의미합니다 "
                   "(Lift = Confidence ÷ 결과 기술의 기본 등장 비율)")
    else:
        st.warning("선택 조건에서 추천할 규칙이 부족합니다. 직무·경력 조건을 넓혀보세요.")
        if verify.get("relaxation_note"):
            st.info(verify["relaxation_note"])

    # ---- 내 보유 기술 매칭 채용공고(개수 선택 + 새로고침) ----
    st.subheader("📋 내 보유 기술 기반 매칭 채용공고")
    mp_key = (tuple(run["user_techs"]), job_group, career_group)
    if st.session_state.get("match_pool_key") != mp_key:
        st.session_state["match_pool"] = jobguts.search_postings_by_techs(
            run["user_techs"], job_group, career_group, max_results=None)
        st.session_state["match_pool_key"] = mp_key
    mp = st.session_state["match_pool"]
    if "error" in mp:
        st.info("보유 기술로 매칭할 공고를 찾을 수 없습니다.")
    else:
        c_n, c_btn, _ = st.columns([2, 2, 3])
        with c_n:
            n_match = st.selectbox("표시할 공고 수", options=[3, 5, 10, 15, 20],
                                   index=1, format_func=lambda x: f"{x}개",
                                   key="n_match_count")
        with c_btn:
            refresh_match = st.button("🔄 다른 공고 새로고침", key="btn_refresh_match")
        pool = mp["postings"]
        sel_match, is_random = select_postings(
            "match_sel", len(pool), n_match, (mp_key, n_match), refresh_match)
        shown = [pool[i] for i in sel_match]
        mode = "무작위로" if is_random else "전체 일치 우선 순으로"
        st.caption(f"총 **{mp['matched_postings_total']:,}건**의 매칭 공고 중 "
                   f"**{len(shown)}건**을 {mode} 표시 중입니다. "
                   "(마음에 드는 공고가 없으면 새로고침 버튼을 눌러보세요)")
        if len(owned) >= 2:
            st.caption(f"모두 포함 **{mp['all_match_count']:,}건** · 일부 포함 "
                       f"{mp['partial_match_count']:,}건 — 새로고침 시 전체 매칭 풀에서 무작위 추출")
        if shown:
            owned_set = set(owned)
            for p in shown:
                req_set = set(p["required_techs"])
                union = owned_set | req_set
                jaccard = (len(owned_set & req_set) / len(union) * 100) if union else 0.0
                gap = sorted(req_set - owned_set)
                hit = p["matched_techs"]
                label = f"**{p['company']}** · {p['title']}"
                if len(owned_set) >= 2:
                    label += f" ({p['n_matched']}/{len(owned_set)} 일치 · 적합도 {jaccard:.1f}%)"
                with st.expander(label):
                    st.caption(f"`{p['posting_id']}` · {p['job_group']} · {p['career']} · "
                               f"**[기술 적합도(자카드 유사도): {jaccard:.1f}%]**")
                    st.markdown(f"✅ **보유 일치 기술** ({len(hit)}개): "
                                + (", ".join(f"**{t}**" for t in hit) if hit else "없음"))
                    if gap:
                        st.markdown(f"📌 **추가 학습 필요 기술 (Skill Gap)** ({len(gap)}개): "
                                    + ", ".join(gap))
                    else:
                        st.markdown("🎉 **모든 요구 기술 보유!**")
                    st.markdown(f"> “{p['text_snippet']}”")
        else:
            st.info("조건에 맞는 채용공고가 없습니다. 직무·경력 필터를 넓혀보세요.")

    # ---- 실제 공고 근거(개수 선택 + 새로고침) ----
    if recs_sorted:
        st.subheader("📄 실제 채용공고 원문 근거")
        combo = sorted(set(run["user_techs"]) | {recs_sorted[0]["tech"]})
        ev_key = (tuple(combo), job_group, career_group)
        if st.session_state.get("ev_pool_key") != ev_key:
            st.session_state["ev_pool"] = jobguts.get_posting_evidence(
                combo, job_group, career_group, max_results=None)
            st.session_state["ev_pool_key"] = ev_key
        ev_all = st.session_state["ev_pool"]
        c_n, c_btn, _ = st.columns([2, 2, 3])
        with c_n:
            n_ev = st.selectbox("표시할 근거 공고 수", options=[3, 5, 10, 15, 20],
                                index=1, format_func=lambda x: f"{x}개", key="n_ev_count")
        with c_btn:
            refresh_ev = st.button("🔄 다른 근거 새로고침", key="btn_refresh_ev")
        pool = ev_all["evidence"]
        sel_ev, ev_random = select_postings(
            "ev_sel", len(pool), n_ev, (ev_key, n_ev), refresh_ev)
        shown_ev = [pool[i] for i in sel_ev]
        mode = "무작위로" if ev_random else "조회 순서로"
        st.caption(f"'{', '.join(combo)}' 조합 검색 → 총 **{ev_all['matched_postings']}건**의 "
                   f"근거 공고 중 **{len(shown_ev)}건**을 {mode} 표시 중입니다. "
                   "(다른 근거를 보려면 새로고침 버튼을 눌러보세요)")
        for e in shown_ev:
            st.markdown(
                f"**{e['company']}** · {e['title']}  \n"
                f"`{e['posting_id']}` · {e['job_group']} · {e['career']}  \n"
                f"> “{e['evidence_sentence']}”")

    # ---- 기술 연결 그래프 ----
    fig = build_graph(owned, recs_sorted)
    if fig:
        st.subheader("🕸️ 기술 연결 그래프")
        st.plotly_chart(fig, width="stretch")

st.divider()
st.caption("JOBGUTS · 데이터: young-cc/korean-it-recruit-dataset (master_merged_v5) · "
           "1단계 전처리 → 2단계 정규화·Apriori → 3단계 Solar 에이전트")


