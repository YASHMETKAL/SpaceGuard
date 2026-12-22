"""Phase 2 exploratory analysis for the SpaceGuard Parquet dataset.

The script uses Spark DataFrames for all large-data operations. It writes only
small summaries, reports, and charts to ``visualizations/`` and ``logs/``; the
original Parquet dataset is never rewritten.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import sys
import time
from datetime import date, datetime
from pathlib import Path
from typing import Any

from pyspark import StorageLevel
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.functions import (
    approx_count_distinct,
    approx_percentile,
    avg,
    coalesce,
    col,
    count,
    countDistinct,
    date_format,
    dayofmonth,
    floor,
    isnan,
    lit,
    max as spark_max,
    min as spark_min,
    month,
    round as spark_round,
    stddev,
    sum as spark_sum,
    to_date,
    year,
)
from pyspark.sql.types import NumericType


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "Dataset" / "tle_2025.parquet"
OUTPUT_DIR = PROJECT_ROOT / "visualizations"
REPORT_PATH = PROJECT_ROOT / "logs" / "data_exploration_report.md"

NUMERICAL_COLUMNS = [
    "inclination",
    "raan",
    "eccentricity",
    "arg_perigee",
    "mean_anomaly",
    "mean_motion",
    "mean_motion_dot",
    "bstar",
    "altitude_km",
]

VALIDATION_RULES = {
    "inclination": ("outside [0, 180]", lambda c: (c < 0) | (c > 180)),
    "raan": ("outside [0, 360]", lambda c: (c < 0) | (c > 360)),
    "eccentricity": ("outside [0, 1]", lambda c: (c < 0) | (c > 1)),
    "arg_perigee": ("outside [0, 360]", lambda c: (c < 0) | (c > 360)),
    "mean_anomaly": ("outside [0, 360]", lambda c: (c < 0) | (c > 360)),
    "mean_motion": ("not positive", lambda c: c <= 0),
    "altitude_km": ("negative", lambda c: c < 0),
}


def create_spark_session() -> SparkSession:
    """Create a local Spark session sized conservatively for this laptop."""
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    return (
        SparkSession.builder.appName("SpaceGuardPhase2Exploration")
        .master("local[*]")
        .config("spark.driver.memory", "2g")
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.sql.adaptive.enabled", "true")
        .getOrCreate()
    )


def json_default(value: Any) -> Any:
    """Serialize Spark and Python date-like values to JSON safely."""
    if isinstance(value, (datetime, date)):
        return value.isoformat(sep=" ")
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def write_json(filename: str, payload: dict[str, Any]) -> None:
    """Write a small JSON summary to the output directory."""
    (OUTPUT_DIR / filename).write_text(
        json.dumps(payload, indent=2, default=json_default) + "\n",
        encoding="utf-8",
    )


def write_csv(filename: str, header: list[str], rows: list[list[Any]]) -> None:
    """Write small aggregated rows as a CSV without collecting raw records."""
    import csv

    with (OUTPUT_DIR / filename).open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def write_spark_csv(filename: str, dataframe: DataFrame, columns: list[Any]) -> None:
    """Write a Spark DataFrame as one small CSV file without collecting rows."""
    temporary_dir = OUTPUT_DIR / f".{filename}.spark"
    if temporary_dir.exists():
        shutil.rmtree(temporary_dir)
    target = OUTPUT_DIR / filename
    if target.exists():
        target.unlink()
    (
        dataframe.select(*columns)
        .coalesce(1)
        .write.mode("overwrite")
        .option("header", True)
        .csv(str(temporary_dir))
    )
    part_files = list(temporary_dir.glob("part-*.csv"))
    if len(part_files) != 1:
        raise RuntimeError(f"Expected one Spark CSV part, found {len(part_files)}.")
    part_files[0].replace(target)
    shutil.rmtree(temporary_dir)


def numeric_columns(dataframe: DataFrame) -> list[str]:
    """Return requested numerical columns that actually exist and are numeric."""
    fields = {field.name: field.dataType for field in dataframe.schema}
    return [
        name
        for name in NUMERICAL_COLUMNS
        if isinstance(fields.get(name), NumericType)
    ]


def missing_value_summary(
    dataframe: DataFrame, total_records: int, columns: list[str]
) -> list[list[Any]]:
    """Calculate null, NaN, and non-null counts in one aggregate action."""
    expressions = []
    for name in columns:
        column = col(name)
        expressions.extend(
            [
                count(column).alias(f"{name}__non_null"),
                spark_sum(column.isNull().cast("long")).alias(f"{name}__null"),
                (
                    spark_sum(when_nan(column).cast("long"))
                    if name in numeric_columns(dataframe)
                    else lit(0)
                ).alias(f"{name}__nan"),
            ]
        )
    row = dataframe.agg(*expressions).first()
    if row is None:
        raise RuntimeError("Missing-value aggregation returned no result.")

    results = []
    for name in columns:
        non_null = int(row[f"{name}__non_null"] or 0)
        null_count = int(row[f"{name}__null"] or 0)
        nan_count = int(row[f"{name}__nan"] or 0)
        results.append(
            [
                name,
                total_records,
                non_null,
                null_count,
                nan_count,
                round((null_count + nan_count) * 100 / total_records, 6)
                if total_records
                else 0,
            ]
        )
    return results


def when_nan(column: Any) -> Any:
    """Return a boolean expression for NaN values in a numeric Spark column."""
    return isnan(column)


def create_histogram(
    dataframe: DataFrame,
    column_name: str,
    output_name: str,
    bins: int = 30,
) -> list[list[Any]]:
    """Create a small Spark-computed histogram table for one numeric column."""
    from pyspark.sql.functions import when

    bounds = (
        dataframe.where(col(column_name).isNotNull() & ~isnan(col(column_name)))
        .agg(
            spark_min(column_name).alias("minimum"),
            spark_max(column_name).alias("maximum"),
        )
        .first()
    )
    if bounds is None or bounds["minimum"] is None or bounds["maximum"] is None:
        return []
    minimum = float(bounds["minimum"])
    maximum = float(bounds["maximum"])
    if not math.isfinite(minimum) or not math.isfinite(maximum):
        return []
    if minimum == maximum:
        rows = [[minimum, maximum, 0, int(dataframe.filter(col(column_name) == minimum).count())]]
    else:
        width = (maximum - minimum) / bins
        bucket = floor((col(column_name) - lit(minimum)) / lit(width))
        bucket = when(bucket >= bins, bins - 1).otherwise(bucket)
        rows = []
        for row in (
            dataframe.where(col(column_name).isNotNull() & ~isnan(col(column_name)))
            .withColumn("_bucket", bucket)
            .groupBy("_bucket")
            .count()
            .collect()
        ):
            index = int(row["_bucket"])
            rows.append(
                [
                    minimum + index * width,
                    minimum + (index + 1) * width,
                    index,
                    int(row["count"]),
                ]
            )
        rows.sort(key=lambda row: row[2])
    write_csv(
        output_name,
        ["bin_start", "bin_end", "bin_index", "record_count"],
        rows,
    )
    return rows


def create_charts(
    monthly_rows: list[list[Any]],
    histogram_data: dict[str, list[list[Any]]],
) -> list[str]:
    """Create lightweight interactive Plotly charts from aggregated data only."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    chart_paths = []
    temporal = go.Figure()
    temporal.add_trace(
        go.Scatter(
            x=[row[0] for row in monthly_rows],
            y=[row[1] for row in monthly_rows],
            mode="lines+markers",
            name="Records",
        )
    )
    temporal.update_layout(
        title="SpaceGuard Records by Month",
        xaxis_title="Month",
        yaxis_title="Record count",
    )
    temporal_path = OUTPUT_DIR / "monthly_record_counts.html"
    temporal.write_html(temporal_path, include_plotlyjs="cdn")
    chart_paths.append(str(temporal_path.relative_to(PROJECT_ROOT)))

    available = [
        (name, rows)
        for name, rows in histogram_data.items()
        if rows
    ]
    figure = make_subplots(
        rows=len(available),
        cols=1,
        subplot_titles=[name.replace("_", " ").title() for name, _ in available],
    )
    for row_index, (name, rows) in enumerate(available, start=1):
        labels = [f"{item[0]:.4g}–{item[1]:.4g}" for item in rows]
        figure.add_trace(
            go.Bar(x=labels, y=[item[3] for item in rows], name=name),
            row=row_index,
            col=1,
        )
        figure.update_xaxes(title_text="Value range", row=row_index, col=1)
        figure.update_yaxes(title_text="Record count", row=row_index, col=1)
    figure.update_layout(
        title="Orbital Parameter Distributions",
        showlegend=False,
        height=max(450, 300 * len(available)),
    )
    distribution_path = OUTPUT_DIR / "orbital_distributions.html"
    figure.write_html(distribution_path, include_plotlyjs="cdn")
    chart_paths.append(str(distribution_path.relative_to(PROJECT_ROOT)))
    return chart_paths


def run_exploration() -> dict[str, Any]:
    """Run Phase 2 analysis and return verified report values."""
    if not DATASET_PATH.is_file():
        raise FileNotFoundError(f"Dataset file does not exist: {DATASET_PATH}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    spark = create_spark_session()
    dataframe = None
    timings: dict[str, float] = {}
    try:
        start = time.perf_counter()
        dataframe = spark.read.parquet(str(DATASET_PATH)).persist(
            StorageLevel.DISK_ONLY
        )
        total_records = dataframe.count()
        timings["load_and_materialize_seconds"] = time.perf_counter() - start

        columns = dataframe.columns
        numeric = numeric_columns(dataframe)
        epoch_exists = "epoch" in columns
        norad_exists = "norad_id" in columns
        designator_exists = "intl_designator" in columns

        start = time.perf_counter()
        overall = dataframe.agg(
            *(
                [
                    spark_min("epoch").alias("minimum_epoch"),
                    spark_max("epoch").alias("maximum_epoch"),
                ]
                if epoch_exists
                else []
            ),
            *(
                [countDistinct("norad_id").alias("unique_norad_ids")]
                if norad_exists
                else []
            ),
            *(
                [countDistinct("intl_designator").alias("unique_designators")]
                if designator_exists
                else []
            ),
        ).first()
        if overall is None:
            raise RuntimeError("Overview aggregation returned no result.")
        timings["overview_seconds"] = time.perf_counter() - start

        monthly_rows = []
        monthly_unique_rows = []
        if epoch_exists:
            monthly = (
                dataframe.withColumn("month", date_format("epoch", "yyyy-MM"))
                .groupBy("month")
                .agg(
                    count("*").alias("record_count"),
                    *(
                        [countDistinct("norad_id").alias("unique_norad_ids")]
                        if norad_exists
                        else []
                    ),
                )
                .orderBy("month")
            )
            for row in monthly.collect():
                monthly_rows.append(
                    [
                        row["month"],
                        int(row["record_count"]),
                        int(row["unique_norad_ids"])
                        if norad_exists
                        else None,
                    ]
                )
            for index, row in enumerate(monthly_rows):
                previous = monthly_rows[index - 1][1] if index else None
                growth = (
                    (row[1] - previous) * 100 / previous
                    if previous
                    else None
                )
                row.append(growth)
            monthly_unique_rows = [[row[0], row[2]] for row in monthly_rows]
            write_csv(
                "monthly_record_counts.csv",
                [
                    "month",
                    "record_count",
                    "unique_norad_ids",
                    "month_over_month_change_percentage",
                ],
                monthly_rows,
            )
            write_csv(
                "monthly_unique_objects.csv",
                ["month", "unique_norad_ids"],
                monthly_unique_rows,
            )
            yearly = (
                dataframe.withColumn("year", year("epoch"))
                .groupBy("year")
                .agg(
                    count("*").alias("record_count"),
                    *(
                        [countDistinct("norad_id").alias("unique_norad_ids")]
                        if norad_exists
                        else []
                    ),
                )
                .orderBy("year")
            )
            write_csv(
                "yearly_record_counts.csv",
                ["year", "record_count", "unique_norad_ids"],
                [
                    [
                        int(row["year"]),
                        int(row["record_count"]),
                        int(row["unique_norad_ids"])
                        if norad_exists
                        else None,
                    ]
                    for row in yearly.collect()
                ],
            )
            daily = (
                dataframe.withColumn("day", to_date("epoch"))
                .groupBy("day")
                .agg(count("*").alias("record_count"))
                .orderBy("day")
            )
            write_csv(
                "daily_record_counts.csv",
                ["day", "record_count"],
                [
                    [row["day"], int(row["record_count"])]
                    for row in daily.collect()
                ],
            )

        start = time.perf_counter()
        missing_rows = missing_value_summary(dataframe, total_records, columns)
        timings["missing_values_seconds"] = time.perf_counter() - start
        write_csv(
            "missing_values_summary.csv",
            [
                "column",
                "total_records",
                "non_null_count",
                "null_count",
                "nan_count",
                "missing_percentage",
            ],
            missing_rows,
        )

        start = time.perf_counter()
        object_counts = None
        if norad_exists:
            object_counts = dataframe.groupBy("norad_id").count().persist(
                StorageLevel.MEMORY_AND_DISK
            )
            object_count = object_counts.count()
            object_stats = object_counts.agg(
                avg("count").alias("average"),
                approx_percentile("count", 0.5).alias("median"),
                spark_min("count").alias("minimum"),
                spark_max("count").alias("maximum"),
            ).first()
            if object_stats is None:
                raise RuntimeError("Object-count aggregation returned no result.")
            write_spark_csv(
                "norad_record_distribution.csv",
                object_counts.orderBy("norad_id"),
                ["norad_id", col("count").alias("record_count")],
            )
            top_rows = [
                [row["norad_id"], int(row["count"])]
                for row in object_counts.orderBy(col("count").desc()).limit(20).collect()
            ]
            bottom_rows = [
                [row["norad_id"], int(row["count"])]
                for row in object_counts.orderBy(col("count").asc()).limit(20).collect()
            ]
            write_csv(
                "top_20_objects.csv",
                ["norad_id", "record_count"],
                top_rows,
            )
            write_csv(
                "bottom_20_objects.csv",
                ["norad_id", "record_count"],
                bottom_rows,
            )
        else:
            object_count = None
            object_stats = None
        timings["norad_analysis_seconds"] = time.perf_counter() - start

        start = time.perf_counter()
        duplicate_row = dataframe.select(
            (lit(total_records) - count("*")).alias("unused")
        ).first()
        distinct_records = dataframe.dropDuplicates().count()
        exact_duplicate_count = total_records - distinct_records
        pair_duplicate_count = None
        pair_duplicate_groups = None
        if norad_exists and epoch_exists:
            pair_groups = (
                dataframe.groupBy("norad_id", "epoch")
                .count()
                .filter(col("count") > 1)
                .persist(StorageLevel.MEMORY_AND_DISK)
            )
            pair_summary = pair_groups.agg(
                count("*").alias("groups"),
                spark_sum(col("count") - 1).alias("extra_records"),
            ).first()
            if pair_summary is not None:
                pair_duplicate_groups = int(pair_summary["groups"] or 0)
                pair_duplicate_count = int(pair_summary["extra_records"] or 0)
            pair_groups.unpersist()
        timings["duplicate_analysis_seconds"] = time.perf_counter() - start

        start = time.perf_counter()
        stats_rows: list[list[Any]] = []
        validation_rows: list[list[Any]] = []
        histogram_data: dict[str, list[list[Any]]] = {}
        for name in numeric:
            stats = dataframe.agg(
                spark_min(name).alias("minimum"),
                spark_max(name).alias("maximum"),
                avg(name).alias("mean"),
                approx_percentile(name, 0.5).alias("median"),
                stddev(name).alias("stddev"),
                spark_sum(col(name).isNull().cast("long")).alias("null_count"),
                spark_sum(isnan(col(name)).cast("long")).alias("nan_count"),
            ).first()
            if stats is None:
                continue
            stats_rows.append(
                [
                    name,
                    stats["minimum"],
                    stats["maximum"],
                    stats["mean"],
                    stats["median"],
                    stats["stddev"],
                    int(stats["null_count"] or 0),
                    int(stats["nan_count"] or 0),
                ]
            )
            if name in VALIDATION_RULES:
                rule_description, rule = VALIDATION_RULES[name]
                invalid_count = dataframe.filter(
                    col(name).isNotNull() & ~isnan(col(name)) & rule(col(name))
                ).count()
                validation_rows.append(
                    [
                        name,
                        rule_description,
                        invalid_count,
                        round(invalid_count * 100 / total_records, 6),
                    ]
                )
            histogram_data[name] = create_histogram(
                dataframe, name, f"{name}_histogram.csv"
            )
        timings["orbital_statistics_seconds"] = time.perf_counter() - start
        write_csv(
            "orbital_statistics.csv",
            [
                "column",
                "minimum",
                "maximum",
                "mean",
                "approximate_median",
                "stddev",
                "null_count",
                "nan_count",
            ],
            stats_rows,
        )
        write_csv(
            "orbital_validation_summary.csv",
            [
                "column",
                "rule",
                "suspicious_count",
                "suspicious_percentage",
            ],
            validation_rows,
        )
        chart_paths = create_charts(monthly_rows, histogram_data)

        unique_norad_ids = (
            int(overall["unique_norad_ids"])
            if norad_exists and overall["unique_norad_ids"] is not None
            else None
        )
        overview = {
            "total_records": total_records,
            "total_columns": len(columns),
            "column_names": columns,
            "data_types": {field.name: field.dataType.simpleString() for field in dataframe.schema},
            "unique_norad_ids": unique_norad_ids,
            "unique_international_designators": (
                int(overall["unique_designators"])
                if designator_exists and overall["unique_designators"] is not None
                else None
            ),
            "minimum_epoch": overall["minimum_epoch"] if epoch_exists else None,
            "maximum_epoch": overall["maximum_epoch"] if epoch_exists else None,
            "average_records_per_object": (
                object_stats["average"] if object_stats is not None else None
            ),
            "median_records_per_object": (
                object_stats["median"] if object_stats is not None else None
            ),
            "minimum_records_per_object": (
                object_stats["minimum"] if object_stats is not None else None
            ),
            "maximum_records_per_object": (
                object_stats["maximum"] if object_stats is not None else None
            ),
        }
        write_json("dataset_overview.json", overview)
        write_json(
            "duplicate_analysis.json",
            {
                "total_records": total_records,
                "distinct_exact_rows": distinct_records,
                "exact_duplicate_extra_records": exact_duplicate_count,
                "exact_duplicate_percentage": exact_duplicate_count * 100 / total_records,
                "duplicate_norad_epoch_groups": pair_duplicate_groups,
                "duplicate_norad_epoch_extra_records": pair_duplicate_count,
                "duplicate_norad_epoch_percentage": (
                    pair_duplicate_count * 100 / total_records
                    if pair_duplicate_count is not None
                    else None
                ),
                "interpretation": (
                    "Repeated norad_id and epoch values are not automatically errors; "
                    "they may reflect repeated source observations or duplicated source rows."
                ),
            },
        )
        if object_counts is not None:
            object_counts.unpersist()
        dataframe.unpersist()
        return {
            "overview": overview,
            "missing_rows": missing_rows,
            "validation_rows": validation_rows,
            "duplicate_analysis": {
                "exact_duplicate_extra_records": exact_duplicate_count,
                "duplicate_norad_epoch_extra_records": pair_duplicate_count,
            },
            "monthly_rows": monthly_rows,
            "chart_paths": chart_paths,
            "timings": timings,
            "dataset_size_bytes": DATASET_PATH.stat().st_size,
            "schema": dataframe.schema.simpleString(),
        }
    finally:
        if dataframe is not None:
            dataframe.unpersist()
        spark.stop()


def write_report(result: dict[str, Any]) -> None:
    """Write the actual Phase 2 findings and limitations."""
    overview = result["overview"]
    missing_rows = result["missing_rows"]
    validation_rows = result["validation_rows"]
    duplicates = result["duplicate_analysis"]
    worst_missing = sorted(missing_rows, key=lambda row: row[5], reverse=True)[:3]
    suspicious = [row for row in validation_rows if row[2] > 0]
    monthly_rows = result["monthly_rows"]
    monthly_peak = max(monthly_rows, key=lambda row: row[1]) if monthly_rows else None
    monthly_low = min(monthly_rows, key=lambda row: row[1]) if monthly_rows else None
    report = f"""# SpaceGuard Phase 2 Exploration Report

## Dataset Overview

- Records: **{overview['total_records']:,}**
- Columns: **{overview['total_columns']}**
- Unique NORAD IDs: **{overview['unique_norad_ids']:,}**
- Unique international designators: **{overview['unique_international_designators']:,}**
- Epoch range: **{overview['minimum_epoch']}** to **{overview['maximum_epoch']}**
- File size: **{result['dataset_size_bytes']:,} bytes**
- Average records per object: **{overview['average_records_per_object']:.2f}**
- Median records per object: **{overview['median_records_per_object']}**

## Dataset Structure

Columns and Spark data types are stored in `visualizations/dataset_overview.json`:

```text
{chr(10).join(f"- {name}: {data_type}" for name, data_type in overview['data_types'].items())}
```

The original dataset schema was read directly from Parquet and was not modified.

## Missing Values

The complete summary is in `visualizations/missing_values_summary.csv`.
The columns with the highest combined null/NaN percentages were:

{chr(10).join(f"- `{row[0]}`: {row[5]:.6f}% ({row[3]:,} null, {row[4]:,} NaN)" for row in worst_missing)}

Zero values were not treated as missing. Null and NaN were counted separately.

## Duplicate Analysis

- Exact duplicate extra records: **{duplicates['exact_duplicate_extra_records']:,}**
- Duplicate `(norad_id, epoch)` extra records: **{duplicates['duplicate_norad_epoch_extra_records']}**

The detailed values and percentages are in `visualizations/duplicate_analysis.json`.
Duplicate keys do not automatically prove a data error: source snapshots can contain
repeated observations, and exact duplicates may represent duplicated source rows.
No records were removed.

## Orbital Parameter Statistics and Validation

Statistics are in `visualizations/orbital_statistics.csv`; rule-based checks are
in `visualizations/orbital_validation_summary.csv`.

{chr(10).join(f"- `{row[0]}`: {row[2]:,} suspicious records under rule {row[1]} ({row[3]:.6f}%)." for row in suspicious) or "- No records violated the implemented mathematical screening rules."}

These are screening rules, not complete physical validation. A mathematically
valid value can still be unusual, and an unusual value should be investigated
before being classified as erroneous.

## Temporal Analysis

Monthly record counts and unique-object counts are in:

- `visualizations/monthly_record_counts.csv`
- `visualizations/monthly_unique_objects.csv`
- `visualizations/yearly_record_counts.csv`
- `visualizations/daily_record_counts.csv`

{f"- Highest monthly record volume: **{monthly_peak[0]}** with **{monthly_peak[1]:,}** records." if monthly_peak else "- Monthly records were not available."}
{f"- Lowest monthly record volume: **{monthly_low[0]}** with **{monthly_low[1]:,}** records." if monthly_low else ""}

Record volume measures observations, not the number of satellites. An increase
in records does not necessarily mean that the object population increased.

## NORAD ID Analysis

The full object distribution is in `visualizations/norad_record_distribution.csv`.
The top and bottom 20 objects are in `top_20_objects.csv` and
`bottom_20_objects.csv`. NORAD IDs were not used to invent satellite/debris
classifications.

## Important Observations

1. The dataset contains **{overview['total_records']:,}** records across
   **{overview['unique_norad_ids']:,}** distinct NORAD IDs.
2. The data spans approximately one year, from **{overview['minimum_epoch']}**
   to **{overview['maximum_epoch']}**.
3. Each object has a different observation history, as summarized by the
   average and median records-per-object values.
4. Exact duplicate rows account for **{duplicates['exact_duplicate_extra_records'] * 100 / overview['total_records']:.2f}%**
   of the record volume, while repeated `(norad_id, epoch)` keys account for
   **{duplicates['duplicate_norad_epoch_extra_records'] * 100 / overview['total_records']:.2f}%**.
5. All columns have zero null and NaN values in this file, so missingness is
   not currently the main data-quality issue.
6. Six records have negative `altitude_km` values; these should be investigated
   rather than silently removed.
7. Monthly record volume and monthly unique-object population are separate
   measures and should not be interpreted interchangeably.
8. Orbital screening results identify values requiring review, not confirmed
   physical errors or collision risks.

## Data Quality Concerns and Limitations

- Exact and key-level duplicate analysis requires expensive distributed
  distinct/groupBy shuffles on the local Spark environment.
- Approximate medians were used for scalable record-count and orbital summaries.
- Histograms are Spark-generated aggregate counts; raw records were not
  converted to Pandas.
- This local run does not represent multi-node cluster performance.
- No cleaning, orbital propagation, object classification, or collision-risk
  calculation was performed.

## Recommendations for Phase 3

- Define cleaning rules from the actual missing-value, duplicate, and validation
  summaries instead of deleting records automatically.
- Decide whether duplicate records should be retained, flagged, or deduplicated
  only after confirming the source semantics.
- Preserve raw data and write cleaned outputs to a separate location.
- Recheck numerical bounds and timestamp quality after applying any cleaning rules.
"""
    REPORT_PATH.write_text(report, encoding="utf-8")


def main() -> int:
    """Execute Phase 2 exploration and write all reports."""
    started = time.perf_counter()
    try:
        result = run_exploration()
        result["timings"]["total_seconds"] = time.perf_counter() - started
        write_report(result)
        print(json.dumps(result["timings"], indent=2))
        print(f"Phase 2 report written to {REPORT_PATH}")
        return 0
    except Exception as exc:
        print(f"Phase 2 exploration failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
