"""
JOBGUTS 2단계 — 기술명 정규화 (src/normalize.py)
================================================
입력 : data/processed/cleaned_jobs.parquet (1단계 정제 결과)
출력 :
  - data/tech_dictionary.json        : 기술 사전 (JSON)
  - data/processed/pending_techs.csv : 보류(매핑 불확실) 기술 목록

정규화 원칙
  1) 'JS', 'Javascript', '자바스크립트' 등을 'JavaScript'로 통일한다.
  2) 목록의 항목 하나를 통째로(대소문자 무시, 공백·구두점 정규화 키) 매칭하므로
     Java/JavaScript, React/React Native, Spring/Spring Boot 같은 기술은
     부분 문자열 병합이 일어나지 않아 자동으로 분리 유지된다.
  3) 애매한 표기는 본문(raw_text)에서 해당 기술이 실제로 언급되는지 확인해 검증하고,
     확인되지 않거나(원문 미확인), 빈도가 너무 낮거나(빈도 미달), 기술명이 아니면
     (직무·역량·자격증·어학 표기) data/processed/pending_techs.csv 로 보류한다.

보류 항목은 분석(장바구니)에서 제외되며, 팀 검토 후 사전에 추가하면 다시 반영된다.
"""
from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE_DIR = Path(__file__).resolve().parents[1]
CLEANED_PATH = BASE_DIR / "data" / "processed" / "cleaned_jobs.parquet"
DICT_PATH = BASE_DIR / "data" / "tech_dictionary.json"
PENDING_PATH = BASE_DIR / "data" / "processed" / "pending_techs.csv"

MIN_CANONICAL_FREQ = 5      # 이 미만 빈도의 알 수 없는 항목은 검증 없이 보류
MIN_CONFIRM_RATE = 0.5      # 본문에서 실제 언급이 확인되는 비율 기준

# ================================================================ 기술 사전
# 키는 소문자. 값은 정규화 후 기준명(canonical).
ALIASES: dict[str, str] = {
    # --- 언어 ---
    "js": "JavaScript", "javascript": "JavaScript", "자바스크립트": "JavaScript",
    "자바 스크립트": "JavaScript", "es6": "JavaScript", "ecmascript": "JavaScript",
    "javascript(es6+)": "JavaScript",
    "java": "Java", "자바": "Java",
    "typescript": "TypeScript", "타입스크립트": "TypeScript",
    "python": "Python", "파이썬": "Python",
    "kotlin": "Kotlin", "코틀린": "Kotlin",
    "php": "PHP", "go": "Go", "golang": "Go", "고언어": "Go",
    "rust": "Rust", "러스트": "Rust", "swift": "Swift", "스위프트": "Swift",
    "c#": "C#", "csharp": "C#", "c sharp": "C#",
    "c++": "C++", "cpp": "C++",
    "scala": "Scala", "jsp": "JSP", ".net": ".NET", "dotnet": ".NET", "dart": "Dart",
    # --- 프론트엔드 ---
    "react": "React", "reactjs": "React", "react.js": "React", "react js": "React",
    "리액트": "React",
    "react native": "React Native", "reactnative": "React Native",
    "리액트 네이티브": "React Native",
    "vue": "Vue.js", "vue.js": "Vue.js", "vuejs": "Vue.js", "vue js": "Vue.js", "뷰": "Vue.js",
    "svelte": "Svelte", "스벨트": "Svelte",
    "angular": "Angular", "앵귤러": "Angular", "angularjs": "AngularJS",
    "nextjs": "Next.js", "next.js": "Next.js", "next js": "Next.js", "넥스트": "Next.js",
    "redux": "Redux", "리덕스": "Redux", "zustand": "Zustand", "recoil": "Recoil",
    "jotai": "Jotai", "mobx": "MobX",
    "tailwind": "Tailwind CSS", "tailwindcss": "Tailwind CSS",
    "tailwind css": "Tailwind CSS",
    "react query": "React Query", "tanstack query": "TanStack Query",
    "storybook": "Storybook", "webpack": "Webpack", "vite": "Vite",
    "html": "HTML", "html5": "HTML", "css": "CSS", "css3": "CSS",
    "jquery": "jQuery", "제이쿼리": "jQuery",
}

ALIASES.update({
    # --- 백엔드 ---
    "spring": "Spring", "스프링": "Spring", "spring framework": "Spring",
    "spring boot": "Spring Boot", "springboot": "Spring Boot",
    "스프링부트": "Spring Boot", "스프링 부트": "Spring Boot",
    "django": "Django", "장고": "Django", "flask": "Flask",
    "fastapi": "FastAPI", "fast api": "FastAPI",
    "express": "Express", "expressjs": "Express", "express.js": "Express",
    "nestjs": "NestJS", "nest.js": "NestJS", "nest js": "NestJS",
    "node.js": "Node.js", "nodejs": "Node.js", "node js": "Node.js",
    "node": "Node.js", "노드": "Node.js", "노드제이에스": "Node.js",
    "elasticsearch": "Elasticsearch", "elastic search": "Elasticsearch",
    "jpa": "JPA", "hibernate": "Hibernate", "mybatis": "MyBatis",
    "querydsl": "QueryDSL", "gradle": "Gradle",
    "graphql": "GraphQL", "graph ql": "GraphQL", "grpc": "gRPC",
    "websocket": "WebSocket", "web socket": "WebSocket",
    "rest": "REST API", "rest api": "REST API", "restapi": "REST API",
    "restful": "REST API", "restful api": "REST API",
    # --- DB ---
    "mysql": "MySQL", "my sql": "MySQL",
    "mariadb": "MariaDB", "maria db": "MariaDB",
    "mssql": "MSSQL", "ms-sql": "MSSQL", "ms sql": "MSSQL",
    "sql server": "MSSQL", "sqlserver": "MSSQL",
    "postgresql": "PostgreSQL", "postgres": "PostgreSQL", "postgre": "PostgreSQL",
    "mongodb": "MongoDB", "mongo": "MongoDB", "몽고db": "MongoDB",
    "redis": "Redis", "레디스": "Redis", "sqlite": "SQLite", "neo4j": "Neo4j",
    "oracle": "Oracle", "oracledb": "Oracle", "oracle db": "Oracle",
    "dynamodb": "DynamoDB", "bigquery": "BigQuery", "big query": "BigQuery",
    "snowflake": "Snowflake", "vector db": "Vector DB", "vectordb": "Vector DB",
    "rdb": "RDBMS", "rdbms": "RDBMS", "nosql": "NoSQL", "dbms": "DBMS",
    # --- 클라우드/DevOps ---
    "aws": "AWS", "amazon web services": "AWS",
    "aws s3": "AWS S3", "s3": "AWS S3",
    "gcp": "GCP", "google cloud": "GCP", "google cloud platform": "GCP",
    "azure": "Azure", "ms azure": "Azure", "microsoft azure": "Azure",
    "docker": "Docker", "도커": "Docker",
    "kubernetes": "Kubernetes", "k8s": "Kubernetes", "쿠버네티스": "Kubernetes",
    "terraform": "Terraform", "jenkins": "Jenkins", "argocd": "ArgoCD",
    "ci/cd": "CI/CD", "cicd": "CI/CD", "ci cd": "CI/CD",
    "github": "GitHub", "github actions": "GitHub Actions",
    "gitlab": "GitLab", "bitbucket": "Bitbucket",
    "git": "Git", "깃": "Git",
    "grafana": "Grafana", "prometheus": "Prometheus", "datadog": "Datadog",
    "sentry": "Sentry", "nginx": "Nginx", "vercel": "Vercel", "firebase": "Firebase",
    "ecs": "ECS", "linux": "Linux", "리눅스": "Linux",
    # --- 데이터/AI ---
    "pytorch": "PyTorch", "파이토치": "PyTorch",
    "tensorflow": "TensorFlow", "텐서플로우": "TensorFlow",
    "pandas": "Pandas", "판다스": "Pandas", "numpy": "NumPy", "넘파이": "NumPy",
    "spark": "Spark", "apache spark": "Spark",
    "kafka": "Kafka", "apache kafka": "Kafka",
    "hadoop": "Hadoop", "하둡": "Hadoop",
    "airflow": "Airflow", "apache airflow": "Airflow", "mlflow": "MLflow",
    "ml": "Machine Learning", "머신러닝": "Machine Learning",
    "machine learning": "Machine Learning",
    "딥러닝": "Deep Learning", "deep learning": "Deep Learning",
    "ai": "AI", "인공지능": "AI", "인공지능(ai)": "AI",
    "llm": "LLM", "llm api": "LLM API", "rag": "RAG",
    "langchain": "LangChain", "langgraph": "LangGraph", "llamaindex": "LlamaIndex",
    "nlp": "NLP", "mlops": "MLOps", "llmops": "LLMOps",
    "vllm": "vLLM", "onnx": "ONNX", "opencv": "OpenCV", "cuda": "CUDA",
    "tensorrt": "TensorRT", "etl": "ETL", "tableau": "Tableau",
    "databricks": "Databricks", "flink": "Flink", "celery": "Celery",
    # --- 협업 도구 ---
    "jira": "Jira", "confluence": "Confluence",
    "notion": "Notion", "slack": "Slack", "figma": "Figma",
})

# 절대 병합하면 안 되는 기술 경계(문서화용. 항목 전체 매칭이므로 자동 유지된다).
PROTECTED_SEPARATIONS = [
    ["Java", "JavaScript"],
    ["React", "React Native"],
    ["Spring", "Spring Boot"],
    ["Node.js", "Next.js", "NestJS"],
    ["Git", "GitHub", "GitLab"],
    ["MySQL", "MSSQL", "MongoDB", "MariaDB", "PostgreSQL"],
    ["Angular", "AngularJS"],
    ["React Query", "TanStack Query"],
]

# 짧은 약어 등 문맥 확인이 필요한 표기: 본문에 canonical 확장 표현이 함께 보이면 매핑.
CONTEXT_VERIFIED = {
    "ts": {"canonical": "TypeScript", "pattern": r"typescript|타입스크립트"},
    "next": {"canonical": "Next.js", "pattern": r"next[.\s]?js"},
    "nest": {"canonical": "NestJS", "pattern": r"nest[.\s]?js"},
    "rn": {"canonical": "React Native", "pattern": r"react\s*native"},
}

# 기술명이 아닌 표기(직무명·역량·자격증·어학·업무 서술) -> 보류(분석 제외).
NON_TECH_CONCEPTS = {
    "서버관리", "서버 관리", "백엔드", "백엔드 개발", "백엔드개발", "백엔드개발자",
    "백앤드 개발", "프론트엔드", "프론트엔드 개발", "프론트엔드개발", "프론트엔드개발자",
    "풀스택", "풀스택 개발", "풀스택개발", "웹개발", "웹 개발", "si개발", "si 개발",
    "시스템엔지니어", "시스템 엔지니어", "데이터 분석", "데이터분석", "english",
    "정보처리기사", "인터페이스", "클라이언트", "반응형웹", "반응형 웹", "모델링",
    "시스템설계", "시스템 설계", "핀테크", "audio transcription", "voice recording",
    "audio annotation", "multilingual audio processing", "ai/ml",
    # AI Tutor(언어 데이터 검수) 계열 공고의 업무 서술 명사 — 원문에 등장하지만 기술 아님
    "annotation", "annotation tools", "audio recording", "linguistics",
    "sociolinguistics", "speech evaluation", "transcription", "phonetics",
    "technical writing", "speech processing",
}


def _variant_key(name: str) -> str:
    """대소문자·공백·점·하이픈을 무시한 비교 키 (예: 'Spring Boot'==='SpringBoot')."""
    return re.sub(r"[.\s\-_/]", "", name).lower()


def _text_pattern(name: str) -> re.Pattern:
    """본문 등장 확인용 정규식 (ASCII 경계는 1단계와 동일한 방식)."""
    t = name.strip()
    low = t.lower()
    if low == "java":
        return re.compile(r"(?<![A-Za-z0-9])Java(?!\s*Script)(?![A-Za-z0-9])", re.IGNORECASE)
    if low == "c":
        return re.compile(r"(?<![A-Za-z0-9])C(?![A-Za-z0-9+#])")
    if low == "r":
        return re.compile(r"(?<![A-Za-z0-9])R(?![A-Za-z0-9])")
    esc = re.escape(t)
    if re.match(r"^[A-Za-z0-9]", t) and re.search(r"[A-Za-z0-9]$", t):
        esc = r"(?<![A-Za-z0-9])" + esc + r"(?![A-Za-z0-9])"
    return re.compile(esc, re.IGNORECASE)


def build_mapping(df: pd.DataFrame):
    """전체 정제 데이터에서 등장한 모든 기술명에 대해 최종 매핑/보류를 결정한다."""
    # 1) 빈도와 역인덱스(기술 -> 해당 공고 행) 구축
    freq: Counter[str] = Counter()
    postings_by_tech: dict[str, list[int]] = defaultdict(list)
    for idx, techs in enumerate(df["techs"]):
        items = techs if techs is not None else []
        for t in {str(x).strip() for x in items if str(x).strip()}:
            freq[t] += 1
            postings_by_tech[t].append(idx)

    canonicals = sorted(set(ALIASES.values()))
    canonical_lower = {c.lower(): c for c in canonicals}

    # 2) 변형 키(공백·점·하이픈 제거) 충돌 검사
    variant_map: dict[str, str] = {}
    variant_conflict: set[str] = set()
    for c in canonicals:
        k = _variant_key(c)
        if k in variant_map and variant_map[k] != c:
            variant_conflict.add(k)  # 여러 canonical과 충돌 -> 자동 매칭 금지
        else:
            variant_map[k] = c

    resolved: dict[str, str] = {}
    pending: list[dict] = []
    verified_canonicals: set[str] = set()

    def confirm_rate(item: str) -> float | None:
        rows = postings_by_tech.get(item, [])
        if not rows:
            return None
        pat = _text_pattern(item)
        hit = sum(1 for i in rows if pat.search(df.iloc[i]["raw_text"] or ""))
        return hit / len(rows)

    for item, n in freq.most_common():  # 빈도 순으로 처리(안정적)
        low = item.lower()
        if low in NON_TECH_CONCEPTS:
            pending.append({"tech": item, "freq": n, "confirm_rate": "",
                            "status": "기술명 아님(직무·역량·자격증·어학·업무 서술)"})
            continue
        if low in ALIASES:
            resolved[item] = ALIASES[low]
            continue
        if low in CONTEXT_VERIFIED:
            spec = CONTEXT_VERIFIED[low]
            pat = re.compile(spec["pattern"], re.IGNORECASE)
            rows = postings_by_tech[item]
            hit = sum(1 for i in rows if pat.search(df.iloc[i]["raw_text"] or ""))
            if rows and hit / len(rows) >= MIN_CONFIRM_RATE:
                resolved[item] = spec["canonical"]
            else:
                pending.append({"tech": item, "freq": n, "confirm_rate": f"{hit / len(rows):.2f}",
                                "status": f"문맥 미확인(약어 '{item}', 확장 표현 확인 비율 미달)"})
            continue
        if low in canonical_lower:                      # 단순 대소문자 차이
            resolved[item] = canonical_lower[low]
            continue
        vk = _variant_key(item)
        if vk in variant_map and vk not in variant_conflict:
            resolved[item] = variant_map[vk]            # 'SpringBoot'류 표기 차이
            continue
        if vk in variant_conflict:
            pending.append({"tech": item, "freq": n, "confirm_rate": "",
                            "status": "매핑 모호(여러 기준명과 표기 충돌)"})
            continue
        if n < MIN_CANONICAL_FREQ:
            pending.append({"tech": item, "freq": n, "confirm_rate": "",
                            "status": f"빈도 미달({MIN_CANONICAL_FREQ}회 미만, 검증 불가)"})
            continue
        rate = confirm_rate(item)
        if rate is not None and rate >= MIN_CONFIRM_RATE:
            resolved[item] = item                        # 원문 확인된 고유 기술명 그대로 유지
            verified_canonicals.add(item)
        else:
            pending.append({"tech": item, "freq": n,
                            "confirm_rate": f"{rate:.2f}" if rate is not None else "",
                            "status": "원문 미확인(목록 전용 파생 표기로 추정)"})
    return resolved, pending, sorted(verified_canonicals), freq


def save_dictionary(resolved, pending, verified_canonicals):
    dictionary = {
        "version": "2026-11-22",
        "notes": (
            "적용 방식: 기술 목록의 항목 하나를 통째로(대소문자 무시) 매칭한다. "
            "부분 문자열 병합을 하지 않으므로 protected_separations 의 기술들은 항상 분리 유지된다. "
            "resolved_mapping 은 데이터 전체에서 빈도·원문 검증을 거쳐 확정된 전체 매핑이며, "
            "여기 없는 항목은 보류(pending_techs.csv)다."
        ),
        "aliases": ALIASES,
        "context_verified": {k: v["canonical"] for k, v in CONTEXT_VERIFIED.items()},
        "protected_separations": PROTECTED_SEPARATIONS,
        "non_tech_concepts": sorted(NON_TECH_CONCEPTS),
        "min_canonical_frequency": MIN_CANONICAL_FREQ,
        "min_confirm_rate": MIN_CONFIRM_RATE,
        "resolved_mapping": resolved,
        "data_verified_canonicals": verified_canonicals,
    }
    DICT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(DICT_PATH, "w", encoding="utf-8") as f:
        json.dump(dictionary, f, ensure_ascii=False, indent=2)
    return dictionary


def apply_mapping(techs, mapping: dict[str, str]) -> list[str]:
    """공고 1건의 기술 목록 -> 중복 제거된 정규화 기술 리스트 (보류 항목은 제외)."""
    out, seen = [], set()
    items = techs if techs is not None else []
    for t in items:
        t = str(t).strip()
        if not t:
            continue
        canon = mapping.get(t)
        if canon and canon not in seen:
            seen.add(canon)
            out.append(canon)
    return out


def main() -> int:
    print("=" * 74)
    print("JOBGUTS 2단계 — 기술명 정규화 (사전 구축 및 보류 목록 생성)")
    print("=" * 74)
    df = pd.read_parquet(CLEANED_PATH)
    print(f"[1] 정제 데이터 로드: {len(df):,}건 (사전 구축은 전체 공고 기준)")

    resolved, pending, verified, freq = build_mapping(df)
    save_dictionary(resolved, pending, verified)

    PENDING_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(PENDING_PATH, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["tech", "freq", "confirm_rate", "status"])
        w.writeheader()
        w.writerows(pending)

    n_unique_raw = len(freq)
    n_canon = len(set(resolved.values()))
    print(f"[2] 기술 사전 저장: {DICT_PATH}")
    print(f"    - 사전 별칭 항목: {len(ALIASES):,}개 / 분리 보호 경계: {len(PROTECTED_SEPARATIONS)}그룹")
    print(f"[3] 보류 목록 저장: {PENDING_PATH} ({len(pending):,}개)")
    by_status: Counter = Counter(p["status"].split("(")[0] for p in pending)
    for s, c in by_status.most_common():
        print(f"    - {s}: {c:,}개")
    print(f"[4] 요약: 고유 표기 {n_unique_raw:,}개 -> 정규화 기준명 {n_canon:,}개"
          f" (원문 검증 유지 {len(verified):,}개 포함)")
    print()
    print("    주요 변환 사례 (병합되는 표기의 총 공고 수 기준 상위 20개)")
    merge_count: Counter = Counter()
    for raw, canon in resolved.items():
        if raw != canon:
            merge_count[(raw, canon)] += freq.get(raw, 0)
    for (raw, canon), n in merge_count.most_common(20):
        print(f"      {raw!r:<28} -> {canon:<16} ({n:,}공고)")
    print("완료.")
    return 0


if __name__ == "__main__":
    sys.exit(main())



