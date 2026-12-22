"""Phase 4 orbital pattern analysis using Apache Spark.

This module reads only the Phase 3 cleaned Parquet dataset. It preserves all
measurements, uses project-defined categories for descriptive summaries, and
writes bounded analytical tables and charts without converting the dataset to
Pandas.
"""

from __future__ import annotations

import csv
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.functions import (
    approx_percentile,
    avg,
    col,
    count,
    countDistinct,
    date_format,
    floor,
    max as spark_max,
    min as spark_min,
    percentile_approx,
    stddev,
    sum as spark_sum,
    when,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLEANED_PATH = PROJECT_ROOT / "Dataset" / "processed" / "cleaned_tle"
OUTPUT_DIR = PROJECT_ROOT / "visualizations" / "orbital_analysis"
REPORT_PATH = PROJECT_ROOT / "logs" / "orbital_analysis_report.md"
EXPECTED_RECORDS = 17_773_054

ORIGINAL_COLUMNS = [
    "norad_id",
    "epoch",
    "inclination",
    "raan",
    "eccentricity",
    "arg_perigee",
    "mean_anomaly",
    "mean_motion",
    "mean_motion_dot",
    "bstar",
    "intl_designator",
    "altitude_km",
]

FLAG_COLUMNS = [
    "is_negative_altitude",
    "is_extreme_altitude",
    "is_invalid_inclination",
    "is_invalid_raan",
    "is_invalid_eccentricity",
    "is_invalid_arg_perigee",
    "is_invalid_mean_anomaly",
    "is_invalid_mean_motion",
    "has_duplicate_norad_epoch",
]

NUMERIC_COLUMNS = [
    "altitude_km",
    "inclination",
    "eccentricity",
    "mean_motion",
]


def create_spark_session() -> SparkSession:
    """Create the conservative local Spark configuration used in Phase 3."""
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
    return (
        SparkSession.builder.appName("SpaceGuardPhase4OrbitalAnalysis")
        .master("local[2]")
        .config("spark.driver.memory", "2g")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.sql.shuffle.partitions", "32")
        .config("spark.sql.adaptive.enabled", "true")
        .getOrCreate()
    )


def write_spark_csv(name: str, dataframe: DataFrame) -> None:
    """Write a small result DataFrame as one readable CSV file."""
    temporary = OUTPUT_DIR / f".{name}.spark"
    if temporary.exists():
        shutil.rmtree(temporary)
    dataframe.coalesce(1).write.mode("overwrite").option("header", True).csv(
        str(temporary)
    )
    part = next(temporary.glob("part-*.csv"), None)
    if part is None:
        raise RuntimeError(f"Spark did not create CSV output for {name}.")
    destination = OUTPUT_DIR / name
    if destination.exists():
        destination.unlink()
    shutil.move(str(part), str(destination))
    shutil.rmtree(temporary)


def write_rows(name: str, headers: list[str], rows: list[list[Any]]) -> None:
    """Write a bounded collected summary, never raw observations."""
    with (OUTPUT_DIR / name).open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(headers)
        writer.writerows(rows)


def numeric_summary(dataframe: DataFrame, column: str) -> dict[str, Any]:
    """Calculate descriptive statistics with an approximate median."""
    row = dataframe.agg(
        count(col(column)).alias("count"),
        spark_min(column).alias("minimum"),
        spark_max(column).alias("maximum"),
        avg(column).alias("mean"),
        stddev(column).alias("stddev"),
        percentile_approx(column, 0.5, 10_000).alias("median"),
    ).first()
    if row is None:
        raise RuntimeError(f"No statistics returned for {column}.")
    return {key: row[key] for key in ["count", "minimum", "maximum", "mean", "stddev", "median"]}


def category_column(column: str, categories: list[tuple[str, float, float]]) -> Any:
    """Build a Spark expression for half-open project-defined intervals."""
    expression = None
    for label, lower, upper in reversed(categories):
        condition = (col(column) >= lower) & (col(column) < upper)
        expression = (
            when(condition, lit_string(label))
            if expression is None
            else expression.when(condition, lit_string(label))
        )
    return expression.otherwise("invalid_or_outside_range")


def lit_string(value: str) -> Any:
    """Return a literal string expression without shadowing Spark's ``lit``."""
    from pyspark.sql.functions import lit

    return lit(value)


def altitude_band() -> Any:
    """Project-defined altitude intervals in kilometres."""
    return category_column(
        "altitude_km",
        [
            ("negative (<0 km)", -math.inf, 0),
            ("low (0-200 km)", 0, 200),
            ("medium (200-2,000 km)", 200, 2_000),
            ("high (2,000-35,786 km)", 2_000, 35_786),
            ("very_high (35,786-100,000 km)", 35_786, 100_000),
            ("extreme (>=100,000 km)", 100_000, math.inf),
        ],
    )


def inclination_band() -> Any:
    """Project-defined 30-degree inclination intervals."""
    return category_column(
        "inclination",
        [
            ("0-30 degrees", 0, 30),
            ("30-60 degrees", 30, 60),
            ("60-90 degrees", 60, 90),
            ("90-120 degrees", 90, 120),
            ("120-150 degrees", 120, 150),
            ("150-180 degrees", 150, 180.000001),
        ],
    )


def eccentricity_band() -> Any:
    """Project-defined descriptive eccentricity categories."""
    return category_column(
        "eccentricity",
        [
            ("circular (0-0.01)", 0, 0.010000001),
            ("near_circular (0.01-0.1)", 0.010000001, 0.100000001),
            ("moderate (0.1-0.5)", 0.100000001, 0.500000001),
            ("high (0.5-1)", 0.500000001, 1.000000001),
        ],
    )


def distribution(dataframe: DataFrame, expression: Any, label: str) -> DataFrame:
    """Aggregate a category expression with record and object counts."""
    return (
        dataframe.withColumn(label, expression)
        .groupBy(label)
        .agg(
            count("*").alias("record_count"),
            countDistinct("norad_id").alias("unique_norad_ids"),
        )
        .orderBy(label)
    )


def create_charts(
    altitude: list[tuple[Any, ...]],
    inclination: list[tuple[Any, ...]],
    eccentricity: list[tuple[Any, ...]],
    mean_motion: list[tuple[Any, ...]],
    altitude_motion: list[tuple[Any, ...]],
    inclination_altitude: list[tuple[Any, ...]],
    monthly: list[tuple[Any, ...]],
) -> None:
    """Create charts from bounded aggregate rows and a bounded Spark sample."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def save_bar(
        rows: list[tuple[Any, ...]],
        title: str,
        xlabel: str,
        filename: str,
    ) -> None:
        labels = [str(row[0]) for row in rows]
        values = [float(row[1]) for row in rows]
        figure, axis = plt.subplots(figsize=(10, 5))
        axis.bar(labels, values)
        axis.set_title(title)
        axis.set_xlabel(xlabel)
        axis.set_ylabel("Records")
        axis.tick_params(axis="x", rotation=35)
        figure.tight_layout()
        figure.savefig(OUTPUT_DIR / filename, dpi=140)
        plt.close(figure)

    save_bar(altitude, "Altitude distribution", "Altitude (km)", "altitude_distribution.png")
    save_bar(inclination, "Inclination distribution", "Inclination (degrees)", "inclination_distribution.png")
    save_bar(eccentricity, "Eccentricity distribution", "Eccentricity", "eccentricity_distribution.png")
    save_bar(
        mean_motion,
        "Mean motion distribution",
        "Mean motion (revolutions/day; 0.5 rev/day bins)",
        "mean_motion_distribution.png",
    )
    save_bar(
        eccentricity,
        "Distribution of Project-Defined Eccentricity Categories",
        "Eccentricity",
        "eccentricity_category_distribution.png",
    )

    def scatter(rows: list[tuple[Any, ...]], x: int, y: int, title: str, xlabel: str, ylabel: str, filename: str) -> None:
        figure, axis = plt.subplots(figsize=(8, 5))
        axis.scatter([float(row[x]) for row in rows], [float(row[y]) for row in rows], s=3, alpha=0.25)
        axis.set_title(
            f"{title}\nBounded Spark sample (maximum 20,000 observations; seed=42)"
        )
        axis.set_xlabel(xlabel)
        axis.set_ylabel(ylabel)
        figure.tight_layout()
        figure.savefig(OUTPUT_DIR / filename, dpi=140)
        plt.close(figure)

    scatter(
        altitude_motion, 0, 1, "Altitude versus mean motion",
        "Altitude (km)", "Mean motion (revolutions/day)", "altitude_vs_mean_motion.png",
    )
    scatter(
        inclination_altitude, 0, 1, "Inclination versus altitude",
        "Inclination (degrees)", "Altitude (km)", "inclination_vs_altitude.png",
    )

    figure, axis = plt.subplots(figsize=(10, 5))
    months = [str(row[0]) for row in monthly]
    axis.plot(months, [float(row[1]) for row in monthly], marker="o")
    axis.set_title("Monthly average altitude")
    axis.set_xlabel("Month")
    axis.set_ylabel("Average altitude (km)")
    if "2026-01" in months:
        january_index = months.index("2026-01")
        january_value = float(monthly[january_index][1])
        axis.annotate(
            "January 2026 partial month (10 records)",
            xy=(january_index, january_value),
            xytext=(10, 20),
            textcoords="offset points",
            arrowprops={"arrowstyle": "->"},
        )
    axis.tick_params(axis="x", rotation=35)
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "monthly_altitude_trends.png", dpi=140)
    plt.close(figure)


def run_analysis() -> dict[str, Any]:
    """Run all Phase 4 analyses and write the report."""
    if not CLEANED_PATH.is_dir():
        raise FileNotFoundError(f"Cleaned dataset is missing: {CLEANED_PATH}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    spark = create_spark_session()
    dataframe = None
    try:
        dataframe = spark.read.parquet(str(CLEANED_PATH))
        if not set(ORIGINAL_COLUMNS + FLAG_COLUMNS).issubset(dataframe.columns):
            raise RuntimeError("Cleaned dataset is missing required analysis columns.")
        record_count = dataframe.count()
        if record_count != EXPECTED_RECORDS:
            raise RuntimeError(f"Expected {EXPECTED_RECORDS} records, found {record_count}.")

        quality_row = dataframe.agg(
            *[spark_sum(col(name).cast("long")).alias(name) for name in FLAG_COLUMNS]
        ).first()
        quality_counts = {name: int(quality_row[name] or 0) for name in FLAG_COLUMNS}

        summaries = {column: numeric_summary(dataframe, column) for column in NUMERIC_COLUMNS}
        statistics_rows = [
            [column, values["count"], values["minimum"], values["maximum"], values["mean"], values["median"], values["stddev"]]
            for column, values in summaries.items()
        ]
        write_rows("orbital_statistics.csv", ["parameter", "count", "minimum", "maximum", "mean", "median", "stddev"], statistics_rows)

        altitude_dist = distribution(dataframe, altitude_band(), "altitude_band")
        inclination_dist = distribution(dataframe, inclination_band(), "inclination_band")
        eccentricity_dist = distribution(dataframe, eccentricity_band(), "eccentricity_category")
        write_spark_csv("altitude_distribution.csv", altitude_dist)
        write_spark_csv("inclination_distribution.csv", inclination_dist)
        write_spark_csv("eccentricity_distribution.csv", eccentricity_dist)

        valid_motion = dataframe.filter(col("mean_motion") > 0)
        invalid_motion_count = dataframe.filter(~(col("mean_motion") > 0)).count()
        period_stats = numeric_summary(valid_motion.withColumn("orbital_period_minutes", 1440 / col("mean_motion")), "orbital_period_minutes")
        motion_rows = [
            ["mean_motion", summaries["mean_motion"]["count"], summaries["mean_motion"]["minimum"], summaries["mean_motion"]["maximum"], summaries["mean_motion"]["mean"], summaries["mean_motion"]["median"], summaries["mean_motion"]["stddev"]],
            ["orbital_period_minutes_valid_motion_only", period_stats["count"], period_stats["minimum"], period_stats["maximum"], period_stats["mean"], period_stats["median"], period_stats["stddev"]],
            ["excluded_non_positive_mean_motion_records", invalid_motion_count, None, None, None, None, None],
        ]
        write_rows("mean_motion_statistics.csv", ["measure", "count", "minimum", "maximum", "mean", "median", "stddev"], motion_rows)

        relationships = [
            ("altitude_km", "mean_motion", dataframe.filter(col("mean_motion") > 0)),
            ("inclination", "altitude_km", dataframe),
            ("eccentricity", "altitude_km", dataframe),
            ("raan", "inclination", dataframe),
        ]
        correlation_rows = []
        for left, right, filtered in relationships:
            correlation_rows.append([left, right, filtered.stat.corr(left, right), filtered.filter(col(left).isNotNull() & col(right).isNotNull()).count()])
        write_rows("orbital_correlations.csv", ["parameter_x", "parameter_y", "pearson_correlation", "records_used"], correlation_rows)

        object_stats = dataframe.groupBy("norad_id").agg(
            count("*").alias("observation_count"),
            spark_min("epoch").alias("first_observation_epoch"),
            spark_max("epoch").alias("last_observation_epoch"),
            avg("altitude_km").alias("average_altitude_km"),
            spark_min("altitude_km").alias("minimum_altitude_km"),
            spark_max("altitude_km").alias("maximum_altitude_km"),
            avg("inclination").alias("average_inclination"),
            avg("eccentricity").alias("average_eccentricity"),
            avg("mean_motion").alias("average_mean_motion"),
            (spark_max("altitude_km") - spark_min("altitude_km")).alias("altitude_variation_km"),
        ).orderBy("norad_id")
        write_spark_csv("object_level_statistics.csv", object_stats)

        monthly = dataframe.withColumn("month", date_format("epoch", "yyyy-MM")).groupBy("month").agg(
            count("*").alias("record_count"),
            countDistinct("norad_id").alias("unique_norad_ids"),
            avg("altitude_km").alias("average_altitude_km"),
            avg("inclination").alias("average_inclination"),
            avg("eccentricity").alias("average_eccentricity"),
            avg("mean_motion").alias("average_mean_motion"),
        ).orderBy("month")
        write_spark_csv("monthly_orbital_trends.csv", monthly)

        altitude_rows = [tuple(row) for row in altitude_dist.collect()]
        inclination_rows = [tuple(row) for row in inclination_dist.collect()]
        eccentricity_rows = [tuple(row) for row in eccentricity_dist.collect()]
        motion_distribution = valid_motion.withColumn("mean_motion_bin", floor(col("mean_motion") * 2) / 2).groupBy("mean_motion_bin").agg(count("*").alias("record_count")).orderBy("mean_motion_bin").limit(1000)
        motion_rows_chart = [tuple(row) for row in motion_distribution.collect()]
        altitude_motion_rows = [tuple(row) for row in dataframe.filter(col("mean_motion") > 0).select("altitude_km", "mean_motion").sample(False, 0.002, seed=42).limit(20_000).collect()]
        inclination_altitude_rows = [tuple(row) for row in dataframe.select("inclination", "altitude_km").sample(False, 0.002, seed=42).limit(20_000).collect()]
        monthly_rows = [tuple(row) for row in monthly.select("month", "average_altitude_km").collect()]
        create_charts(altitude_rows, inclination_rows, eccentricity_rows, motion_rows_chart, altitude_motion_rows, inclination_altitude_rows, monthly_rows)

        elapsed = time.perf_counter() - started
        report = {
            "record_count": record_count,
            "quality_counts": quality_counts,
            "summaries": summaries,
            "invalid_mean_motion_exclusions": invalid_motion_count,
            "elapsed_seconds": elapsed,
        }
        write_report(report)
        return report
    finally:
        if dataframe is not None:
            dataframe.unpersist()
        spark.stop()


def write_report(result: dict[str, Any]) -> None:
    """Write methodology, findings, limitations, and output documentation."""
    summaries = result["summaries"]
    report = f"""# Phase 4 Orbital Pattern Analysis Report

## Objective and methodology

Phase 4 describes orbital measurements in the Phase 3 cleaned Parquet dataset
using local PySpark DataFrame aggregations. The analysis preserved all
17,773,054 records and did not use the raw dataset. Quality-flagged records
were retained; flags identify observations for interpretation rather than
causing silent exclusions.

Approximate medians use Spark `percentile_approx`. Charts use small aggregated
tables or bounded Spark samples; the full dataset was never converted to
Pandas.

## Project-defined categories and formulas

- Altitude bands: negative (<0 km), low (0-200 km), medium (200-2,000 km),
  high (2,000-35,786 km), very high (35,786-100,000 km), and extreme
  (>=100,000 km). These are descriptive project categories, not official
  orbital-regime labels.
- Inclination intervals: 0-30, 30-60, 60-90, 90-120, 120-150, and 150-180
  degrees.
- Eccentricity categories: circular (0-0.01), near-circular (0.01-0.1),
  moderate (0.1-0.5), and high (0.5-1). These thresholds are project-defined
  descriptive categories.
- Approximate period: `1440 / mean_motion` minutes, using only positive mean
  motion. This is not orbital propagation.

## Actual numerical findings

| Parameter | Count | Minimum | Maximum | Mean | Approximate median | Std. dev. |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(f"| {name} | {values['count']} | {values['minimum']} | {values['maximum']} | {values['mean']} | {values['median']} | {values['stddev']} |" for name, values in summaries.items())}

Non-positive mean-motion records excluded from period calculation:
**{result['invalid_mean_motion_exclusions']}**.

## Quality handling

All quality flags were retained as supplied by Phase 3. No records were
removed for this analysis. Correlations use positive mean motion for the
altitude/mean-motion pair; other relationships use available numeric values.
Correlation measures association and does not establish causation.

| Quality flag | Flagged records |
|---|---:|
{chr(10).join(f"| {name} | {count} |" for name, count in result["quality_counts"].items())}

## Outputs and charts

Tabular results are in `visualizations/orbital_analysis/`:

- `orbital_statistics.csv`
- `altitude_distribution.csv`
- `inclination_distribution.csv`
- `eccentricity_distribution.csv`
- `mean_motion_statistics.csv`
- `orbital_correlations.csv`
- `monthly_orbital_trends.csv`
- `object_level_statistics.csv`

Charts include altitude, inclination, eccentricity, mean-motion, and
project-defined eccentricity-category distributions, two parameter scatter
plots, and monthly altitude trends. The mean-motion chart uses 0.5
revolutions/day bins. Scatter plots disclose their bounded Spark sample
(maximum 20,000 observations; seed=42). January 2026 is annotated directly on
the monthly chart as a partial month containing only 10 records and must not
be interpreted as a complete monthly population.

Generated chart files include:

- `altitude_distribution.png`
- `inclination_distribution.png`
- `eccentricity_distribution.png`
- `mean_motion_distribution.png`
- `eccentricity_category_distribution.png`
- `altitude_vs_mean_motion.png`
- `inclination_vs_altitude.png`
- `monthly_altitude_trends.png`

## Scientific limitations

These are descriptive observational summaries. Averages of changing
measurements do not represent precise physical orbits. Unusual values and
quality flags are not automatically errors. No satellite/debris
classification, orbital propagation, physical proximity, or collision
probability was calculated.

## Execution

- Records analyzed: **{result['record_count']}**
- Execution time: **{result['elapsed_seconds']:.2f} seconds**
- Environment: local Spark, `local[2]`, 2 GB driver memory, 32 shuffle
  partitions on an 8 GB MacBook Air.
- Expected local warnings: pandas compatibility and native Hadoop library
  warnings may appear; they do not indicate analytical failure when Spark
  completes successfully.
"""
    REPORT_PATH.write_text(report, encoding="utf-8")


def main() -> int:
    """Run Phase 4 and return a command-line status code."""
    try:
        result = run_analysis()
        print(json.dumps(result, indent=2, default=str))
        return 0
    except Exception as exc:
        print(f"Phase 4 analysis failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
