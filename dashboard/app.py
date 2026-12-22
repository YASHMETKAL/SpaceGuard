"""Multi-page read-only SpaceGuard Streamlit dashboard."""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from dashboard.data import (
    ROOT,
    load_json,
    load_orbital_object_summary,
    load_selected_orbital_elements,
    load_small_csv,
    stream_pilot_matches,
)
from dashboard.orbits import orbital_figure
from dashboard.plots import daily_count_chart, histogram_chart, pair_frequency_chart, workload_chart


@st.cache_data(show_spinner=False)
def _json(relative_path: str) -> dict:
    return load_json(relative_path)


@st.cache_data(show_spinner=False)
def _csv(relative_path: str) -> pd.DataFrame:
    return load_small_csv(relative_path)


@st.cache_data(show_spinner=False, max_entries=8, ttl=900)
def _pilot_search(norad_a: int, norad_b: int | None, limit: int, candidate_mtime: int, pair_mtime: int):
    # mtime values participate in the cache key so a replaced artifact is re-read.
    del candidate_mtime, pair_mtime
    return stream_pilot_matches(norad_a, norad_b, limit)


def _show_artifact_error(exc: Exception) -> None:
    st.error(f"Could not load an audited project artifact: {exc}")


def _request_page(page: str) -> None:
    """Queue navigation for the next rerun, before the radio widget is built."""
    st.session_state["spaceguard_navigation_request"] = page


@st.cache_data(show_spinner=False, ttl=900)
def _object_summary() -> pd.DataFrame:
    return load_orbital_object_summary()


@st.cache_data(show_spinner=False, ttl=900)
def _selected_elements(norad_ids: tuple[int, ...]) -> pd.DataFrame:
    return load_selected_orbital_elements(list(norad_ids))


def _representative_object_ids(objects: pd.DataFrame) -> list[int]:
    """Choose two stable, broadly separated objects for the Overview scene."""
    valid = objects.dropna(subset=["norad_id", "average_mean_motion"]).sort_values(
        ["average_mean_motion", "norad_id"]
    )
    if valid.empty:
        return []
    positions = [0, len(valid) - 1] if len(valid) > 1 else [0]
    return valid.iloc[positions]["norad_id"].astype(int).tolist()


def _orbital_visualization(interactive: bool = True) -> None:
    try:
        objects = _object_summary()
        if objects.empty:
            st.warning("No compact orbital object summary is available.")
            return
        if interactive:
            search = st.text_input("Search NORAD ID", placeholder="Type an exact or partial NORAD ID")
            filtered = objects if not search.strip() else objects[objects["norad_id"].astype(str).str.contains(search.strip(), na=False)]
            options = filtered["norad_id"].astype(int).tolist()
            if not options:
                st.info("No matching NORAD IDs were found in the audited object summary.")
                return
            default_selection = options[:1]
            if st.button("Reset selection", type="secondary"):
                st.session_state["selected_orbits"] = default_selection
            elif "selected_orbits" not in st.session_state or not set(st.session_state["selected_orbits"]).issubset(options):
                st.session_state["selected_orbits"] = default_selection
            selected = st.multiselect(
                "Objects to render (up to two)",
                options=options,
                max_selections=2,
                format_func=lambda value: f"NORAD {value}",
                key="selected_orbits",
            )
        else:
            selected = _representative_object_ids(objects)
        if not selected:
            st.info("Select at least one object to render its approximate orbit.")
            return
        elements = _selected_elements(tuple(sorted(selected)))
        if elements.empty:
            st.warning("No valid orbital elements were found for the selected object.")
            return
        figure = orbital_figure(elements)
        if interactive:
            chart_column, info_column = st.columns([2.35, 1], gap="medium")
            with chart_column:
                st.plotly_chart(figure, width="stretch", config={"displaylogo": False})
            with info_column:
                st.markdown("#### Selected objects")
                st.caption("Reference epoch is the latest stored observation used for each selected NORAD ID.")
                st.dataframe(
                    elements[["norad_id", "epoch", "mean_motion", "eccentricity"]],
                    hide_index=True,
                    width="stretch",
                    column_config={
                        "norad_id": "NORAD ID",
                        "epoch": "Reference epoch",
                        "mean_motion": st.column_config.NumberColumn("Rev/day", format="%.4f"),
                        "eccentricity": st.column_config.NumberColumn("Eccentricity", format="%.5f"),
                    },
                )
        else:
            st.plotly_chart(figure, width="stretch", config={"displaylogo": False})
        detail = elements.copy()
        detail["period_minutes"] = 1440 / pd.to_numeric(detail["mean_motion"], errors="coerce")
        if interactive:
            with st.expander("Orbital parameters", expanded=True):
                st.dataframe(
                    detail[["norad_id", "epoch", "inclination", "raan", "eccentricity", "arg_perigee", "mean_anomaly", "mean_motion", "period_minutes"]],
                    hide_index=True,
                    width="stretch",
                    column_config={
                        "norad_id": "NORAD ID",
                        "epoch": "Reference epoch",
                        "inclination": st.column_config.NumberColumn("Inclination (deg)", format="%.3f"),
                        "raan": st.column_config.NumberColumn("RAAN (deg)", format="%.3f"),
                        "eccentricity": st.column_config.NumberColumn("Eccentricity", format="%.6f"),
                        "arg_perigee": st.column_config.NumberColumn("Arg. perigee (deg)", format="%.3f"),
                        "mean_anomaly": st.column_config.NumberColumn("Mean anomaly (deg)", format="%.3f"),
                        "mean_motion": st.column_config.NumberColumn("Mean motion (rev/day)", format="%.5f"),
                        "period_minutes": st.column_config.NumberColumn("Approx. period (min)", format="%.2f"),
                    },
                )
        st.caption("Geometry is an idealized two-body reconstruction from one stored element record per selected object. It is not live tracking or precision propagation.")
    except Exception as exc:
        _show_artifact_error(exc)


def _overview() -> None:
    st.title("SPACEGUARD")
    st.caption("Orbital Similarity Analysis Platform")
    st.write("A read-only aerospace research workspace for audited orbital-pattern analysis, recurrence summaries, and scalability evidence.")
    st.caption("This dashboard presents audited project outputs. Similarity screening is exploratory analysis and is not conjunction or collision-risk assessment.")
    try:
        phase8 = _json("visualizations/scalability_assessment/scalability_estimates.json")
        dataset = _json("visualizations/dataset_overview.json")
        cleaning = _json("visualizations/cleaning_summary.json")
        pilot = _json("visualizations/similarity_analysis/pilot_summary.json")
        phase9 = _json("visualizations/architecture_assessment/architecture_recommendation.json")
        phase10 = _json("visualizations/windowed_preflight/windowed_preflight_summary.json")
        ownership_aware_preflight = _json("ownership_aware_preflight/ownership_preflight_summary.json")
        orbital_stats = _csv("visualizations/orbital_analysis/orbital_statistics.csv")
    except Exception as exc:
        _show_artifact_error(exc)
        return
    scope = phase8["scope"]
    a, b, c, d, e = st.columns(5)
    a.metric("Total observations", f"{scope['valid_observations']:,}")
    b.metric("Unique NORAD IDs", f"{scope['distinct_norad_ids']:,}")
    c.metric("Analysis period", f"{ownership_aware_preflight['coverage']['start_inclusive']} – {ownership_aware_preflight['coverage']['end_exclusive']}")
    d.metric("Research outputs", "7 analytical views")
    e.metric("Coverage windows", f"{ownership_aware_preflight['coverage']['core_window_count']:,} daily")
    st.caption(f"Verified epoch timestamps span {dataset['minimum_epoch']} through {dataset['maximum_epoch']}. The final observed date is retained in the coverage window.")

    st.subheader("Project analysis overview")
    overview_cards = st.columns(4)
    overview_cards[0].metric(
        "Orbital parameter analysis",
        f"{len(orbital_stats)} parameters",
        "Descriptive cleaned-data summaries",
    )
    overview_cards[1].metric(
        "Object recurrence analysis",
        "Available",
        "Bounded pilot recurrence outputs",
    )
    overview_cards[2].metric(
        "Bounded pilot rows",
        f"{pilot['observation_pairs']['after_exact_final_predicate']:,}",
        "Exact-predicate result",
    )
    overview_cards[3].metric(
        "Quality flags retained",
        f"{sum(cleaning['cleaned'][key] for key in cleaning['cleaned'] if key.endswith('_records')):,}",
        "Descriptive flags, not silent exclusions",
    )
    chart_left, chart_right = st.columns(2)
    with chart_left:
        st.markdown("#### Analysis coverage")
        st.dataframe(
            pd.DataFrame(
                [
                    ("Observations", f"{scope['valid_observations']:,}"),
                    ("Objects", f"{scope['distinct_norad_ids']:,}"),
                    ("Orbital parameters", str(len(orbital_stats))),
                    ("Pilot object pairs", f"{pilot['unique_unordered_norad_object_pairs']:,}"),
                ],
                columns=["Verified measure", "Value"],
            ),
            hide_index=True,
            width="stretch",
        )
    with chart_right:
        st.markdown("#### Dataset quality context")
        quality_rows = [
            ("Negative altitude flags", cleaning["cleaned"]["negative_altitude_records"]),
            ("Extreme altitude flags", cleaning["cleaned"]["extreme_altitude_records"]),
            ("Repeated NORAD/epoch extras", cleaning["cleaned"]["repeated_key_extra_records"]),
            ("Invalid orbital fields", sum(value for key, value in cleaning["cleaned"].items() if key.startswith("invalid_"))),
        ]
        st.dataframe(pd.DataFrame(quality_rows, columns=["Quality indicator", "Records"]), hide_index=True, width="stretch")

    st.subheader("Research insights")
    scale_left, scale_right = st.columns(2)
    with scale_left:
        st.markdown("#### Workload assessment")
        st.metric(
            "Maximum workload bound",
            f"{ownership_aware_preflight['ownership_workload']['maximum']:,}",
            f"{ownership_aware_preflight['ownership_workload']['windows_exceeding_budget']}/{ownership_aware_preflight['coverage']['core_window_count']} windows exceed the 5M processing constraint",
        )
        st.caption("These are conservative block-workload upper bounds, not actual candidate counts.")
        st.write(
            "Ownership-aware aggregation reduces the median workload while "
            "retaining conservative block-compatible upper-bound semantics."
        )
    with scale_right:
        st.markdown("#### Architecture assessment")
        st.write(phase9["primary_recommendation"]["recommended_first_environment"])
        st.caption("This is an architecture assessment, not a deployment. No cloud or HPC resources were provisioned.")

    st.subheader("Research scope and limitations")
    st.button(
        "Explore 3D Orbital Visualization",
        type="primary",
        on_click=_request_page,
        args=("3D Orbital Visualization",),
    )
    status_rows = [
        ("Orbital parameters", "Descriptive distributions across the cleaned observations"),
        ("Similarity screening", f"{pilot['observation_pairs']['after_exact_final_predicate']:,} rows in one bounded pilot window"),
        ("Recurrence", "Object and pair-frequency summaries from the bounded pilot"),
        ("Scalability", f"{ownership_aware_preflight['ownership_workload']['windows_exceeding_budget']} windows exceed the 5M processing constraint"),
        ("Scientific interpretation", "Orbital similarity is not physical proximity or collision risk"),
    ]
    st.dataframe(pd.DataFrame(status_rows, columns=["Research area", "Verified scope"]), hide_index=True, width="stretch")
    st.info("SpaceGuard analyzes similarity in stored orbital elements and epochs. It does not calculate physical proximity, conjunctions, collision probability, or operational status.")


def _dataset_explorer() -> None:
    st.title("Dataset Explorer")
    try:
        phase8 = _json("visualizations/scalability_assessment/scalability_estimates.json")
        cleaning = _json("visualizations/cleaning_summary.json")
        stats = _csv("visualizations/orbital_analysis/orbital_statistics.csv")
        flags = _csv("visualizations/quality_flag_summary.csv")
        missing = _csv("visualizations/missing_values_summary.csv")
        daily = _csv("visualizations/windowed_preflight/daily_window_preflight.csv")
        altitude = _csv("visualizations/altitude_km_histogram.csv")
        inclination = _csv("visualizations/inclination_histogram.csv")
    except Exception as exc:
        _show_artifact_error(exc)
        return
    scope = phase8["scope"]
    left, right = st.columns(2)
    left.metric("Cleaned observation rows", f"{scope['valid_observations']:,}")
    right.metric("Unique NORAD objects", f"{scope['distinct_norad_ids']:,}")
    st.caption("The cleaned Parquet remains read-only. Charts use compact, validated summaries and histograms.")

    st.subheader("Epoch coverage and daily input volume")
    st.write(f"Observed epochs span **{stats['count'].max():,}** cleaned rows from {scope['date_coverage'][0]} through {cleaning['raw'].get('maximum_epoch', '2026-01-01')} (the final observed date is included).")
    daily_chart = daily[["window_id", "core_observation_count"]].copy()
    daily_chart["core_observation_count"] = pd.to_numeric(daily_chart["core_observation_count"])
    st.plotly_chart(daily_count_chart(daily_chart, "window_id", "core_observation_count", "Daily cleaned observations by core date", "Cleaned observation rows"), width="stretch")

    st.subheader("Cleaned-data quality indicators")
    quality = cleaning["cleaned"]
    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Negative-altitude flagged", f"{quality['negative_altitude_records']:,}")
    q2.metric("Extreme-altitude flagged", f"{quality['extreme_altitude_records']:,}")
    q3.metric("Invalid orbital fields", f"{sum(quality[k] for k in quality if k.startswith('invalid_')):,}")
    q4.metric("Repeated NORAD/epoch extras", f"{quality['repeated_key_extra_records']:,}")
    st.caption("Quality flags are descriptive and do not imply object classification. Repeated NORAD/epoch records are retained by the analytical workflow.")
    st.dataframe(flags, hide_index=True, width="stretch")
    st.markdown("**Missing-value context:** the table below describes the raw source before cleaning; it must not be read as cleaned-Parquet missingness.")
    st.dataframe(missing, hide_index=True, width="stretch")

    st.subheader("Altitude and inclination distributions")
    c1, c2 = st.columns(2)
    c1.plotly_chart(histogram_chart(altitude, "altitude_km"), width="stretch")
    c2.plotly_chart(histogram_chart(inclination, "inclination"), width="stretch")


def _orbital_analysis() -> None:
    st.title("Orbital Parameter Analysis")
    st.write("Distributions below summarize cleaned observations using precomputed histogram CSVs.")
    st.caption("These are marginal distributions, not pairwise conjunction screening or propagated trajectories.")
    mapping = [
        ("mean_motion", "mean_motion_histogram.csv"),
        ("inclination", "inclination_histogram.csv"),
        ("eccentricity", "eccentricity_histogram.csv"),
        ("raan", "raan_histogram.csv"),
        ("arg_perigee", "arg_perigee_histogram.csv"),
        ("mean_anomaly", "mean_anomaly_histogram.csv"),
        ("altitude_km", "altitude_km_histogram.csv"),
    ]
    try:
        for index in range(0, len(mapping), 2):
            columns = st.columns(2)
            for col, (parameter, filename) in zip(columns, mapping[index:index + 2]):
                frame = _csv(f"visualizations/{filename}")
                with col:
                    st.plotly_chart(histogram_chart(frame, parameter), width="stretch")
    except Exception as exc:
        _show_artifact_error(exc)
        return
    st.info("Altitude is a derived diagnostic field in the cleaned data. Its displayed range includes flagged negative and extreme values; these records are not silently removed here.")


def _orbital_visualization_page() -> None:
    st.title("3D Orbital Visualization")
    st.write("Explore selected object geometries reconstructed from the compact audited summary and filtered cleaned-Parquet reads.")
    st.warning("Approximate visualization only: this is not live tracking, precision propagation, physical proximity analysis, or collision-risk assessment.")
    _orbital_visualization()


def _recurrence_analysis() -> None:
    st.title("Recurrence Analysis")
    try:
        top = _csv("visualizations/recurrence_analysis/top_objects_by_candidate_frequency.csv")
        concentration = _csv("visualizations/recurrence_analysis/object_pair_concentration.csv")
        temporal = _csv("visualizations/similarity_analysis/temporal_candidate_summary.csv")
    except Exception as exc:
        _show_artifact_error(exc)
        return
    st.caption("Recurrence outputs summarize one bounded similarity pilot. Counts are descriptive and are not object status or risk scores.")
    st.subheader("Objects with highest incident similarity-row counts")
    st.dataframe(top.head(20), hide_index=True, width="stretch")
    st.plotly_chart(pair_frequency_chart(concentration), width="stretch")
    daily = temporal[temporal["summary_type"] == "candidate_count_by_earlier_endpoint_date"].copy()
    daily["candidate_count"] = pd.to_numeric(daily["candidate_count"])
    st.plotly_chart(daily_count_chart(daily, "date", "candidate_count", "Pilot rows by earlier-endpoint date", "Bounded-pilot observation-pair rows"), width="stretch")
    st.caption("The temporal chart is pilot-wide; the available outputs do not provide a per-object temporal series.")
    with st.expander("Interpretation and limitations"):
        st.write("Higher recurrence counts describe how often object identifiers appeared in the bounded pilot output. They do not represent object status, mission priority, physical proximity, conjunction likelihood, or collision risk.")


def _pilot_explorer() -> None:
    st.title("Similarity Analysis")
    try:
        pilot = _json("visualizations/similarity_analysis/pilot_summary.json")
        pair_path = ROOT / "visualizations/similarity_analysis/unique_object_pair_candidates.csv"
        candidate_path = ROOT / "visualizations/similarity_analysis/observation_pair_candidates.csv"
        for path in (pair_path, candidate_path):
            if not path.is_file():
                raise FileNotFoundError(f"Required bounded-pilot artifact is missing: {path}")
    except Exception as exc:
        _show_artifact_error(exc)
        return
    st.warning("This page presents one bounded similarity pilot. Similarity does not establish physical proximity or collision risk.")
    st.caption("The pilot detail output contains endpoint epochs and orbital-parameter differences; it does not include each endpoint's complete absolute orbital state.")
    a, b, c = st.columns(3)
    a.metric("Exact-predicate observation-pair rows", f"{pilot['observation_pairs']['after_exact_final_predicate']:,}")
    b.metric("Unique unordered NORAD pairs", f"{pilot['unique_unordered_norad_object_pairs']:,}")
    c.metric("Pilot interval", f"{pilot['pilot_window']['start_inclusive']} to {pilot['pilot_window']['end_exclusive']} (exclusive)")
    st.subheader("Search existing pilot rows")
    with st.form("pilot_search"):
        f1, f2, f3 = st.columns([1, 1, 1])
        norad_a = int(f1.number_input("NORAD ID", min_value=1, max_value=999999, value=48061, step=1))
        use_second = f2.checkbox("Filter to a second NORAD ID")
        norad_b = int(f3.number_input("Second NORAD ID", min_value=1, max_value=999999, value=48063, step=1, disabled=not use_second)) if use_second else None
        display_limit = st.select_slider("Maximum rows to retain/display", options=[100, 250, 500, 1000, 2000], value=500)
        submitted = st.form_submit_button("Search pilot rows")
    if submitted:
        with st.spinner("Streaming the existing pilot CSV. No Spark job or candidate generation is started…"):
            try:
                count, rows, scanned = _pilot_search(norad_a, norad_b, display_limit, candidate_path.stat().st_mtime_ns, pair_path.stat().st_mtime_ns)
            except Exception as exc:
                _show_artifact_error(exc)
                return
        st.write(f"Matching observation-pair rows: **{count:,}**. Detailed CSV scanned: **{'yes' if scanned else 'no; the unique-pair summary proved there are no matching pairs'}**.")
        if count:
            st.caption(f"Showing at most {len(rows):,} rows from the existing CSV. The entire file was streamed for the exact count; downloads contain only these displayed rows.")
            frame = pd.DataFrame(rows)
            st.dataframe(frame, hide_index=True, width="stretch")
            csv_bytes = frame.to_csv(index=False).encode("utf-8")
            st.download_button("Download displayed filtered rows", data=csv_bytes, file_name=f"spaceguard_pilot_{norad_a}.csv", mime="text/csv")
        else:
            st.info("No matching pilot observation-pair rows were found.")
    with st.expander("Similarity thresholds"):
        st.dataframe(pd.DataFrame([{"Feature": key.replace("_", " "), "Maximum difference": value} for key, value in pilot["thresholds_project_defined"].items()]), hide_index=True, width="stretch")
        st.caption("The altitude difference threshold is a secondary diagnostic only; it does not define the primary pilot set.")


def _scalability() -> None:
    st.title("Performance Analytics")
    try:
        pilot = _json("visualizations/similarity_analysis/pilot_summary.json")
        phase8 = _json("visualizations/scalability_assessment/scalability_estimates.json")
        phase9 = _json("visualizations/architecture_assessment/architecture_recommendation.json")
        phase10 = _json("visualizations/windowed_preflight/windowed_preflight_summary.json")
        ownership_aware_preflight = _json("ownership_aware_preflight/ownership_preflight_summary.json")
        daily = _csv("visualizations/windowed_preflight/daily_window_preflight.csv")
        ownership_daily = _csv("ownership_aware_preflight/daily_ownership_workload_bounds.csv")
    except Exception as exc:
        _show_artifact_error(exc)
        return
    p = pilot["observation_pairs"]
    x1, x2, x3, x4 = st.columns(4)
    x1.metric("Pilot compatible rows", f"{p['block_compatible_before_same_norad_or_exact_filter']:,}")
    x2.metric("Pilot exact-predicate rows", f"{p['after_exact_final_predicate']:,}")
    x3.metric("Pilot runtime", f"{pilot['runtime_seconds']:.1f} s")
    x4.metric("Pilot observation count", f"{pilot['valid_observation_count']:,}")
    st.caption("Pilot values describe one bounded window and must not be interpreted as full-year execution.")

    w = phase10["window_workload"]
    r = phase10["resource_observations"]
    a, b, c, d = st.columns(4)
    a.metric("Over-budget windows", f"{w['windows_exceeding_5m']}/{w['window_count']}")
    b.metric("Median window upper bound", f"{w['median_observation_pair_upper_bound']:,.0f}")
    c.metric("Maximum window upper bound", f"{w['max_observation_pair_upper_bound']:,}")
    d.metric("Aggregation runtime", f"{r['runtime_seconds'] / 60:.1f} min")
    st.info("Workload values are conservative block-compatible upper bounds, not actual candidate counts.")
    daily["observation_pair_upper_bound"] = pd.to_numeric(daily["observation_pair_upper_bound"])
    st.plotly_chart(workload_chart(daily, 5_000_000), width="stretch")
    st.subheader("Highest-workload dates")
    columns = ["window_id", "core_observation_count", "full_window_observation_count", "compatible_block_pair_combinations", "observation_pair_upper_bound", "unique_object_pair_upper_bound"]
    st.dataframe(daily.nlargest(10, "observation_pair_upper_bound")[columns], hide_index=True, width="stretch")

    owner = ownership_aware_preflight["ownership_workload"]
    st.subheader("Ownership-aware workload optimization")
    st.caption("Pairs are assigned to the earlier endpoint's core date. These remain conservative block-workload bounds, not candidate counts.")
    oa, ob, oc, od = st.columns(4)
    oa.metric("Over-budget owner dates", f"{owner['windows_exceeding_budget']}/{owner['window_count']}")
    ob.metric("Median owner bound", f"{owner['median']:,}")
    oc.metric("Maximum owner bound", f"{owner['maximum']:,}")
    od.metric("Ownership analysis runtime", f"{ownership_aware_preflight['resources']['runtime_seconds'] / 60:.1f} min")
    st.info(f"Ownership reduces the number of dates above the 5,000,000 processing constraint to {owner['windows_exceeding_budget']}; this remains a workload estimate.")
    ownership_daily["ownership_aware_observation_pair_upper_bound"] = pd.to_numeric(ownership_daily["ownership_aware_observation_pair_upper_bound"])
    st.plotly_chart(workload_chart(ownership_daily, 5_000_000, value_column="ownership_aware_observation_pair_upper_bound", title="Daily ownership-aware workload upper bounds"), width="stretch")

    st.subheader("Distributed-processing assessment")
    st.write(f"The conservative whole-dataset coarse bound is **{phase8['blocking_estimates']['existing_full_dataset_primary_bound']['observation_pair_upper_bound']:,}**, not an actual candidate count.")
    st.write(phase9["primary_recommendation"]["recommended_first_environment"])
    st.caption("Architecture configurations and costs are planning estimates. No cloud resources were provisioned. Peak process-tree RSS: {:.2f} GiB; minimum available memory: {:.2f} GiB; minimum observed free disk: {:.2f} GiB. Spark spill byte totals were unavailable.".format(r["peak_process_tree_rss_bytes"] / 1024**3, ownership_aware_preflight["resources"]["minimum_available_system_memory_bytes"] / 1024**3, ownership_aware_preflight["resources"]["minimum_free_disk_bytes"] / 1024**3))


def _methodology() -> None:
    st.title("Methodology")
    st.subheader("Data preparation")
    st.write("The project prepares a cleaned TLE-derived dataset, validates NORAD identifiers and epochs, and retains explicit quality flags. The dashboard reads audited JSON/CSV summaries and does not launch Spark scans.")
    try:
        pilot = _json("visualizations/similarity_analysis/pilot_summary.json")
        phase10 = _json("visualizations/windowed_preflight/windowed_preflight_summary.json")
        ownership_aware_preflight = _json("ownership_aware_preflight/ownership_preflight_summary.json")
    except Exception as exc:
        _show_artifact_error(exc)
        return
    st.subheader("Project-defined pilot thresholds")
    threshold_rows = [{"Feature": k.replace("_", " "), "Maximum difference": v, "Role": "Secondary diagnostic only" if k.startswith("altitude") else "Primary similarity screening"} for k, v in pilot["thresholds_project_defined"].items()]
    st.dataframe(pd.DataFrame(threshold_rows), hide_index=True, width="stretch")
    st.write("Circular angular differences use the smaller wrapped separation: `min(|a − b| mod 360°, 360° − (|a − b| mod 360°))`. Angular block neighbors wrap modulo the number of bins.")
    st.subheader("Blocking, ownership, and workload bounds")
    st.write("Compatible occupied-block combinations are counted with nested blocking and a sparse trie. The result is a conservative workload upper bound. The architecture assigns a pair to the core date of its earlier `(epoch, occurrence_id)` endpoint; equal epochs use the stable occurrence-ID tie-break. Workload preflights do not generate pairs or validate physical conjunctions.")
    st.write(f"Ownership-aware aggregation reduces the number of dates above the 5,000,000 processing constraint to **{ownership_aware_preflight['ownership_workload']['windows_exceeding_budget']}/{ownership_aware_preflight['ownership_workload']['window_count']}**. This remains an estimate of computational workload, not an exact candidate count.")
    st.subheader("Scientific limitations")
    st.markdown("Orbital similarity is not physical proximity. Orbital path intersection is not a conjunction. Workload upper bounds are not candidate counts. The bounded pilot is not a full-year execution. No live positions, collision probabilities, operational statuses, or collision-risk conclusions are presented.")
    st.warning("Orbital similarity does not establish physical proximity or simultaneous position. This project has not calculated conjunction risk or collision probability.")



PAGES = {
    "Overview": _overview,
    "3D Orbital Visualization": _orbital_visualization_page,
    "Dataset Explorer": _dataset_explorer,
    "Orbital Parameter Analysis": _orbital_analysis,
    "Recurrence Analysis": _recurrence_analysis,
    "Similarity Analysis": _pilot_explorer,
}


def main() -> None:
    st.set_page_config(page_title="SpaceGuard | Orbital Pattern Analysis", page_icon="S", layout="wide")
    st.markdown(
        """
        <style>
        .stApp { background: radial-gradient(circle at 70% 0%, #0c2340 0%, #050b18 42%, #030711 100%); }
        [data-testid="stSidebar"] { background: #050b18; border-right: 1px solid #12344c; }
        [data-testid="stMetric"] { background: rgba(8, 28, 51, .76); border: 1px solid #16415b; border-radius: 12px; padding: 12px; }
        h1, h2, h3 { letter-spacing: .04em; }
        </style>
        """,
        unsafe_allow_html=True,
    )
    navigation_request = st.session_state.pop("spaceguard_navigation_request", None)
    if navigation_request in PAGES:
        st.session_state["spaceguard_page"] = navigation_request
    with st.sidebar:
        st.title("SPACEGUARD")
        st.caption("Orbital Similarity Analysis Platform")
        page = st.radio("Navigation", list(PAGES), key="spaceguard_page", label_visibility="collapsed")
        st.divider()
        st.caption("Read-only analytical platform\nValidated research outputs")
    PAGES[page]()
