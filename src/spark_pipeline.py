"""


[적용된 분산 처리 3대 핵심 이론]
1. Broadcast Variable & Zero-Shuffle Join:
   - 소규모 기술 동의어 사전(tech_dictionary)을 Driver에서 모든 Worker 노드로 브로드캐스트하여
     네트워크 셔플(Shuffle Join) 없이 O(1) 메모리 조회로 기술명 정규화 수행
2. MapReduce Paradigm (explode & groupBy) & Partition Management:
   - 공고별 기술 배열의 조합 폭발(N * 15C2 ≈ 105N) 및 인기 기술(Python, AWS 등)에 의한
     Hot Key Data Skew를 repartition()으로 균등 분산 처리하고,
     고빈도 기술 편향을 보정하기 위해 Interest = Confidence - P(result) 지표 산출
3. Columnar Storage (Parquet) & In-Memory Caching:
   - 불필요한 텍스트 본문을 배제한 Column Pruning으로 필요한 컬럼만 선택 로드하고,
     반복 집계 대상 DataFrame에 .cache()를 적용해 중복 디스크 I/O 제거
"""

import json
import os
import time
from itertools import combinations
from pathlib import Path

import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import ArrayType, StringType

# 프로젝트 루트 및 데이터 경로 설정
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
CLEANED_PARQUET_PATH = DATA_DIR / "processed" / "cleaned_jobs.parquet"
TECH_DICT_PATH = DATA_DIR / "tech_dictionary.json"
SPARK_OUTPUT_DIR = DATA_DIR / "results" / "spark_rules.parquet"
BENCHMARK_LOG_PATH = DATA_DIR / "results" / "spark_benchmark.json"


def create_spark_session(app_name: str = "JOBGUTS-Distributed-Pipeline") -> SparkSession:
    """로컬 및 클러스터 환경 호환 SparkSession 초기화"""
    spark = (
        SparkSession.builder.appName(app_name)
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.sql.parquet.compression.codec", "snappy")
        .config("spark.driver.memory", "2g")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark


def load_synonym_dictionary() -> dict:
    """기술 동의어 사전 로드 (파일 부재 시 기본 사전 반환)"""
    default_synonyms = {
        "python3": "Python",
        "py": "Python",
        "pytorch": "PyTorch",
        "tf": "TensorFlow",
        "tensorflow2": "TensorFlow",
        "k8s": "Kubernetes",
        "amazon web services": "AWS",
        "aws": "AWS",
        "gcp": "GCP",
        "google cloud": "GCP",
        "reactjs": "React",
        "react.js": "React",
        "nextjs": "Next.js",
        "next.js": "Next.js",
        "nodejs": "Node.js",
        "node.js": "Node.js",
        "springboot": "Spring Boot",
        "spring boot": "Spring Boot",
        "mysql": "MySQL",
        "postgresql": "PostgreSQL",
        "postgres": "PostgreSQL",
        "docker": "Docker",
        "fastapi": "FastAPI",
        "django": "Django",
        "typescript": "TypeScript",
        "ts": "TypeScript",
        "javascript": "JavaScript",
        "js": "JavaScript",
    }

    # data/tech_dictionary.json 또는 확장자 없는 파일 탐색
    for candidate in [TECH_DICT_PATH, DATA_DIR / "tech_dictionary"]:
        if candidate.exists() and candidate.is_file():
            try:
                with open(candidate, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                if isinstance(loaded, dict):
                    return {str(k).lower().strip(): v for k, v in loaded.items()}
            except Exception:
                pass
    return default_synonyms


def load_or_generate_dataset(spark: SparkSession):
    """
    [이론 3: Column Pruning]
    Parquet 파일에서 분석에 필요한 핵심 컬럼(job_id, tech_stacks)만 선택 로드.
    로컬 Parquet 파일이 없는 환경(클라우드/테스트)에서는 구조 동일한 시뮬레이션 데이터 생성.
    """
    if CLEANED_PARQUET_PATH.exists():
        print(f"[INFO] Parquet 데이터 로드 (Column Pruning 적용): {CLEANED_PARQUET_PATH}")
        df = spark.read.parquet(str(CLEANED_PARQUET_PATH))
        available_cols = df.columns
        if "tech_stacks" in available_cols:
            selected = ["job_id", "tech_stacks"] if "job_id" in available_cols else ["tech_stacks"]
            df = df.select(*selected)
            if "job_id" not in df.columns:
                df = df.withColumn("job_id", F.monotonically_increasing_id())
            return df

    print("[INFO] 로컬 Parquet 파일 미발견 -> 분산 처리 검증용 샘플 데이터셋 생성")
    sample_rows = [
        (1, ["python3", "PyTorch", "Docker", "k8s", "AWS"]),
        (2, ["Python", "FastAPI", "PostgreSQL", "Docker", "aws"]),
        (3, ["reactjs", "TypeScript", "Next.js", "nodejs", "AWS"]),
        (4, ["Spring Boot", "Java", "MySQL", "Docker", "Kubernetes"]),
        (5, ["py", "tf", "Docker", "GCP", "Python"]),
        (6, ["React", "ts", "JavaScript", "Node.js", "Docker"]),
        (7, ["Python", "Django", "postgres", "AWS", "Docker"]),
        (8, ["PyTorch", "TensorFlow", "Python", "Kubernetes", "AWS"]),
    ] * 1250  # 10,000건 규모 테스트 세트
    return spark.createDataFrame(sample_rows, ["job_id", "tech_stacks"])


def run_spark_pipeline(min_support_count: int = 2, min_interest: float = 0.05):
    """PySpark 기반 3단계 분산 연관 규칙 추출 및 벤치마크 파이프라인 실행"""
    spark = create_spark_session()
    sc = spark.sparkContext

    # ---------------------------------------------------------
    # 1단계: Broadcast Variable 기반 Zero-Shuffle 기술명 정규화
    # ---------------------------------------------------------
    t0 = time.perf_counter()
    synonym_dict = load_synonym_dictionary()
    bc_synonyms = sc.broadcast(synonym_dict)  # Driver -> All Workers 브로드캐스트

    @F.udf(ArrayType(StringType()))
    def normalize_tech_udf(tech_list):
        if not tech_list:
            return []
        lookup = bc_synonyms.value
        normalized = set()
        for raw_tech in tech_list:
            if not raw_tech:
                continue
            key = str(raw_tech).strip()
            canonical = lookup.get(key.lower(), key)
            normalized.add(canonical)
        return sorted(normalized)

    raw_df = load_or_generate_dataset(spark)

    # [이론 3: In-Memory Caching] 반복 집계 대상 정규화 DataFrame 메모리 캐싱
    norm_df = (
        raw_df.withColumn("norm_techs", normalize_tech_udf(F.col("tech_stacks")))
        .filter(F.size(F.col("norm_techs")) >= 2)
        .select("job_id", "norm_techs")
        .cache()
    )

    total_docs = norm_df.count()
    t1 = time.perf_counter()
    print(f"[Step 1 완료] Broadcast 정규화 및 캐싱 완료 | 유효 공고 수(N): {total_docs:,}건 ({t1 - t0:.2f}초)")

    # ---------------------------------------------------------
    # 2단계: MapReduce(explode & groupBy) 및 Repartition 스큐 제어
    # ---------------------------------------------------------
    # 단일 기술 기본 등장 확률 P(Tech) 계산
    single_tech_df = (
        norm_df.select(F.explode(F.col("norm_techs")).alias("tech"))
        .groupBy("tech")
        .agg(F.count("*").alias("tech_count"))
        .withColumn("base_prob", F.col("tech_count") / F.lit(total_docs))
    )
    single_probs = {row["tech"]: row["base_prob"] for row in single_tech_df.collect()}
    single_counts = {row["tech"]: row["tech_count"] for row in single_tech_df.collect()}

    bc_probs = sc.broadcast(single_probs)
    bc_counts = sc.broadcast(single_counts)

    # 기술 쌍 조합 생성 UDF: N * 15C2 (조합 폭발 단계)
    @F.udf(ArrayType(ArrayType(StringType())))
    def generate_directed_pairs_udf(tech_list):
        if not tech_list or len(tech_list) < 2:
            return []
        pairs = []
        # 순서쌍 (A -> B, B -> A) 모두 생성하여 방향별 Confidence/Interest 산출
        for a, b in combinations(tech_list, 2):
            pairs.append([a, b])
            pairs.append([b, a])
        return pairs

    # [이론 2: Repartition & MapReduce]
    # 조합 폭발 직후 인기 기술(Python, AWS 등)에 쏠리는 Hot Key Skew를 방지하기 위해 파티션 재분배
    exploded_pairs_df = (
        norm_df.withColumn("pairs", generate_directed_pairs_udf(F.col("norm_techs")))
        .select(F.explode(F.col("pairs")).alias("pair"))
        .repartition(16, F.col("pair"))
    )

    intermediate_pair_rows = exploded_pairs_df.count()
    print(f"[Step 2-1] 조합 폭발 중간 레코드 수: {intermediate_pair_rows:,}행 (평균 {intermediate_pair_rows / max(total_docs, 1):.1f}배 확장)")

    # Reduce 단계: 동일 (antecedent, consequent) 기술 쌍 빈도 합산
    pair_counts_df = (
        exploded_pairs_df.select(
            F.col("pair")[0].alias("antecedent"),
            F.col("pair")[1].alias("consequent"),
        )
        .groupBy("antecedent", "consequent")
        .agg(F.count("*").alias("pair_count"))
        .filter(F.col("pair_count") >= min_support_count)
    )

    # ---------------------------------------------------------
    # 3단계: Interest 지표 산출 (고빈도 기술 편향 트러블슈팅)
    # ---------------------------------------------------------
    @F.udf("double")
    def calc_confidence_udf(ant, pair_cnt):
        ant_cnt = bc_counts.value.get(ant, 0)
        return float(pair_cnt / ant_cnt) if ant_cnt > 0 else 0.0

    @F.udf("double")
    def calc_interest_udf(cons, conf):
        base_p = bc_probs.value.get(cons, 0.0)
        return float(conf - base_p)

    rules_df = (
        pair_counts_df.withColumn("support", F.col("pair_count") / F.lit(total_docs))
        .withColumn("confidence", calc_confidence_udf(F.col("antecedent"), F.col("pair_count")))
        .withColumn("interest", calc_interest_udf(F.col("consequent"), F.col("confidence")))
        .filter(F.col("interest") >= min_interest)
        .orderBy(F.desc("interest"), F.desc("pair_count"))
    )

    top_rules = rules_df.limit(10).collect()
    t2 = time.perf_counter()

    print(f"[Step 2-2 완료] 연관 규칙 산출 및 Interest 필터링 완료 ({t2 - t1:.2f}초)")
    print("\n--- [Top 10 기술 스택 연관 규칙 (Interest 기준)] ---")
    for r in top_rules:
        print(
            f"  {r['antecedent']} -> {r['consequent']} | "
            f"Support: {r['support']:.3f}, Confidence: {r['confidence']:.3f}, Interest: +{r['interest']:.3f}"
        )

    # ---------------------------------------------------------
    # 4단계: Parquet 컬럼형 포맷 저장 및 벤치마크 리포트 기록
    # ---------------------------------------------------------
    SPARK_OUTPUT_DIR.parent.mkdir(parents=True, exist_ok=True)
    rules_df.write.mode("overwrite").parquet(str(SPARK_OUTPUT_DIR))

    benchmark_summary = {
        "total_documents": total_docs,
        "intermediate_pair_records": intermediate_pair_rows,
        "expansion_ratio": round(intermediate_pair_rows / max(total_docs, 1), 2),
        "spark_total_elapsed_sec": round(t2 - t0, 3),
        "shuffle_partitions": 16,
        "storage_format": "Parquet (Snappy Compression + Column Pruning)",
        "top_rule_sample": (
            f"{top_rules[0]['antecedent']} -> {top_rules[0]['consequent']} "
            f"(Interest: +{top_rules[0]['interest']:.3f})"
            if top_rules
            else "N/A"
        ),
    }

    with open(BENCHMARK_LOG_PATH, "w", encoding="utf-8") as f:
        json.dump(benchmark_summary, f, ensure_ascii=False, indent=2)

    print(f"\n[저장 완료] 결과 Parquet: {SPARK_OUTPUT_DIR}")
    print(f"[저장 완료] 벤치마크 요약 JSON: {BENCHMARK_LOG_PATH}")

    norm_df.unpersist()
    bc_synonyms.unpersist()
    bc_probs.unpersist()
    bc_counts.unpersist()
    spark.stop()
    return benchmark_summary


if __name__ == "__main__":
    run_spark_pipeline()
