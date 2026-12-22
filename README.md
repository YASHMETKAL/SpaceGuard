# SpaceGuard

SpaceGuard is a beginner-friendly Big Data Analytics project for studying space debris movement, discovering orbital patterns, and assessing satellite collision risk using Apache Spark. The initial scaffold keeps data processing modular so that the large Parquet dataset can be explored without loading it entirely into Pandas.

## Project Objectives

- Inspect and understand the available Parquet dataset with distributed processing.
- Build a reproducible data-cleaning workflow with PySpark.
- Discover useful orbital movement patterns and trends.
- Develop collision-risk analysis in a later phase.
- Present results through reusable visualizations and a Streamlit dashboard.

## Technology Stack

- Python
- Apache Spark / PySpark
- Parquet
- Pandas, NumPy, PyArrow
- Matplotlib, Seaborn, Plotly
- Scikit-learn
- SGP4 and Skyfield
- Jupyter
- Streamlit

## Project Architecture

The project separates exploration notebooks from reusable Python modules:

1. **Dataset layer:** The original Parquet file remains in `Dataset/`.
2. **Processing layer:** Modules in `src/` will provide inspection, cleaning, orbital analysis, collision analysis, and visualization functionality.
3. **Analysis layer:** Notebooks document exploratory and analytical workflows in sequence.
4. **Presentation layer:** `app.py` will become the Streamlit dashboard entry point.
5. **Output layer:** Future models, visualizations, and logs have dedicated directories.

## Folder Structure

```text
SpaceGuard/
├── Dataset/
│   └── tle_2025.parquet
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_data_cleaning.ipynb
│   ├── 03_orbital_analysis.ipynb
│   └── 04_collision_analysis.ipynb
├── src/
│   ├── init.py
│   ├── data_inspection.py
│   ├── data_cleaning.py
│   ├── orbital_analysis.py
│   ├── collision_analysis.py
│   └── visualization.py
├── models/
│   └── .gitkeep
├── visualizations/
│   └── .gitkeep
├── logs/
│   └── .gitkeep
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

Create and activate a virtual environment, then install the project dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate with:

```powershell
.venv\Scripts\Activate.ps1
```

The dependency installation is intentionally not performed by the scaffold setup.

## Planned Implementation Phases

1. **Data exploration:** Inspect schema, row counts, partitions, nulls, and representative records with PySpark.
2. **Data cleaning:** Define data-quality rules based on the observed schema and produce cleaned Spark DataFrames or Parquet outputs.
3. **Orbital analysis:** Analyze movement and orbital patterns using validated domain fields and time-based aggregations.
4. **Collision analysis:** Design and validate collision-risk features and algorithms without assuming columns that have not been confirmed.
5. **Visualization and dashboard:** Build visual summaries and connect stable analysis outputs to Streamlit.
6. **Validation and documentation:** Test performance, document assumptions, and prepare reproducible project demonstrations.

## Current Status

Phase 3 data cleaning is complete. The raw Parquet dataset remains unchanged,
and the deduplicated, quality-flagged output is available at
`Dataset/processed/cleaned_tle/`. Orbital analysis and collision-prediction
logic remain under development.

## Dashboard

The read-only Streamlit dashboard includes an interactive 3D Earth and
approximate classical-orbit explorer. It reads compact audited summaries and
predicate-filters the cleaned Parquet only for selected NORAD IDs; it never
loads the full observation dataset into Pandas or generates candidate pairs.
The geometry uses `mu = 398600.4418 km^3/s^2`, derives semi-major axis from
mean motion, and solves Kepler's equation for an idealized elliptic orbit.
These paths are not live tracking, precision propagation, conjunction analysis,
or collision-risk evidence.

The 3D orbital view uses a local NASA Visible Earth Blue Marble texture at
`dashboard/assets/earth_texture.png`, mapped onto the same spherical Plotly
surface as the existing approximate orbit paths. The source is NASA
Goddard's Visible Earth, *Blue Marble: Land Surface, Ocean Color and Sea Ice*
(public domain, https://visibleearth.nasa.gov/images/57730/blue-marble-land-surface-ocean-color-and-sea-ice).
The texture is bundled locally, so dashboard startup does not require network
access. Earth orientation and the displayed orbital paths remain illustrative
Earth-centered geometry, not live tracking or precise Earth-fixed positioning.

The dashboard's faculty-facing pages focus on the historical orbital-similarity
analysis and the approximate 3D orbital visualization. Separately stored B1,
B2, B3, and B3.1 SGP4 experiment artifacts remain available for research
validation but are not loaded into the dashboard UI. The historical analysis
uses the cleaned 2025 Parquet data and Spark-derived analytical outputs; it
does not provide complete conjunction screening, collision probability, or
operational collision prediction.

Launch from the project root:

```bash
source .venv/bin/activate
streamlit run app.py
```

---

# Consolidated SpaceGuard Documentation

This section consolidates the project-owned research logs, methodology notes,
audit reports, collision-extension reports, and Streamlit documentation that
were previously distributed across Markdown files. The root README is now the
single project-owned Markdown reference.

## Table of Contents

- [Project problem and motivation](#project-problem-and-motivation)
- [Repository architecture](#repository-architecture)
- [Dataset and schema](#dataset-and-schema)
- [Preprocessing and data quality](#preprocessing-and-data-quality)
- [Orbital parameters and descriptive analysis](#orbital-parameters-and-descriptive-analysis)
- [Orbital similarity methodology](#orbital-similarity-methodology)
- [Blocking, sparse-trie optimization, and identity](#blocking-sparse-trie-optimization-and-identity)
- [Phase 5 pilot results](#phase-5-pilot-results)
- [Phase 6 and Phase 7 interpretation](#phase-6-and-phase-7-interpretation)
- [Phase 8 to Phase 10.1 scalability evidence](#phase-8-to-phase-101-scalability-evidence)
- [Bounded SGP4 research extension](#bounded-sgp4-research-extension)
- [Current Streamlit application](#current-streamlit-application)
- [Installation, operation, and testing](#installation-operation-and-testing)
- [Scientific limitations and viva guidance](#scientific-limitations-and-viva-guidance)
- [References and licenses](#references-and-licenses)

## Project problem and motivation

SpaceGuard studies large collections of TLE-derived orbital observations.
The project addresses three connected engineering questions:

1. How can a large Parquet dataset be inspected and cleaned reproducibly?
2. How can observations with similar orbital descriptors be found without an
   unsafe all-to-all comparison?
3. What can be demonstrated scientifically without confusing orbital
   similarity with physical conjunction or collision prediction?

The project is intentionally divided into a historical orbital-similarity
system and a separately versioned, bounded SGP4 geometric prototype. These
systems use different inputs and must not be presented as one continuous
collision-screening experiment.

## Repository architecture

The repository separates source data, reusable processing code, analytical
outputs, research notebooks, collision-extension artifacts, and the
presentation layer:

```text
SpaceGuard/
├── Dataset/
│   ├── tle_2025.parquet
│   ├── processed/cleaned_tle/
│   └── collision_prototype/
├── dashboard/
│   ├── app.py
│   ├── data.py
│   ├── orbits.py
│   ├── plots.py
│   └── assets/earth_texture.png
├── notebooks/
├── src/
│   ├── data_inspection.py
│   ├── data_exploration.py
│   ├── data_cleaning.py
│   ├── orbital_analysis.py
│   ├── similarity_*.py
│   ├── windowed_preflight.py
│   └── collision/
├── ownership_aware_preflight/
├── visualizations/
├── config/
├── tests/
├── app.py
├── requirements.txt
└── README.md
```

The root `app.py` calls `dashboard.app.main`. The dashboard is read-only: it
loads compact JSON/CSV outputs and selected Parquet rows, but it does not start
Spark, generate candidates, retrieve TLEs, or modify datasets.

## Dataset and schema

The historical source is a TLE-derived Parquet dataset. Audited facts are:

- Raw records: **20,779,646**
- Raw columns: **12**
- Raw size: approximately **1.04 GB**
- Parquet row groups: **44**
- Distinct NORAD IDs: **31,711**
- Historical coverage: through `2025-12-31 22:22:20.946432+00:00`
- UTC epoch range represented by the project: approximately 2025

The schema contains NORAD ID, epoch, mean motion, mean-motion derivative,
inclination, RAAN, eccentricity, argument of perigee, mean anomaly, altitude,
B* drag-related content, and international-designator metadata. It contains
orbital descriptors, not original TLE line 1/line 2 text and not Cartesian
position/velocity state vectors.

The cleaned analytical view is stored at:

`Dataset/processed/cleaned_tle/`

It contains **17,773,054 observations** and **31,711 distinct NORAD IDs**.
Repeated observations are retained where they are not exact full-row duplicates.

## Preprocessing and data quality

`src/data_cleaning.py` uses local PySpark and writes a separate cleaned Parquet
directory. The raw source is read-only.

The approved cleaning policy:

- Remove only exact full-row duplicate copies using Spark `dropDuplicates()`.
- Retain repeated `(norad_id, epoch)` observations.
- Add explicit quality flags rather than silently deleting suspicious values.
- Write the cleaned output separately from the raw input.

Verified cleaning results:

| Metric | Result |
|---|---:|
| Exact duplicate copies removed | 3,006,592 |
| Cleaned rows | 17,773,054 |
| Negative-altitude flags | 5 |
| Extreme-altitude flags | 331 |
| Repeated NORAD/epoch extra records | 256,304 |
| Invalid inclination/RAAN/eccentricity/argument/mean anomaly/mean motion | 0 |
| Null or NaN values in audited raw/cleaned fields | 0 |

Repeated keys are not automatically errors: the source may contain multiple
measurements at one epoch, and the project preserves them for analysis.
Negative and extreme altitude values are retained and flagged.

The original source checksum was independently preserved:

`9e9339cdbfc536cb91a1b5a26c898f193fdb683202f1cb1ceb7cee8bda81f64e`

## Orbital parameters and descriptive analysis

Phase 4 uses local PySpark aggregations on the cleaned Parquet. It retains all
17,773,054 records and uses `percentile_approx` for approximate medians.
Charts use small aggregated tables or bounded Spark samples, never the full
dataset in Pandas.

The project describes:

- Mean motion in revolutions/day.
- Approximate period as `1440 / mean_motion` minutes when mean motion is
  positive.
- Inclination in degrees.
- Eccentricity as a dimensionless measure.
- RAAN, argument of perigee, and mean anomaly in degrees.
- Derived altitude in kilometres.

Descriptive categories are project-defined, not official regime labels:

- Altitude: negative, low (0–200 km), medium (200–2,000 km), high
  (2,000–35,786 km), very high (35,786–100,000 km), extreme (at least
  100,000 km).
- Inclination: six 30-degree intervals.
- Eccentricity: circular (0–0.01), near-circular (0.01–0.1), moderate
  (0.1–0.5), and high (0.5–1).

Verified descriptive statistics:

| Parameter | Minimum | Maximum | Mean | Approximate median |
|---|---:|---:|---:|---:|
| Altitude (km) | -1,539.970 | 314,980.469 | 3,062.433 | 580.480 |
| Inclination (deg) | 0.0001 | 153.7180 | 67.2541 | 70.0004 |
| Eccentricity | 0.0000002 | 0.9967950 | 0.0288925 | 0.0007443 |
| Mean motion (rev/day) | 0.00296241 | 18.14726111 | 13.165835 | 14.722503 |

Generated orbital-analysis summaries include:

- `visualizations/orbital_analysis/orbital_statistics.csv`
- `object_level_statistics.csv`
- `altitude_distribution.csv`
- `inclination_distribution.csv`
- `eccentricity_distribution.csv`
- `mean_motion_statistics.csv`
- `orbital_correlations.csv`
- `monthly_orbital_trends.csv`

These are descriptive observations. They are not propagated physical orbits.

## Orbital similarity methodology

The historical similarity system compares observations using project-defined
thresholds:

| Feature | Threshold |
|---|---:|
| Epoch separation | ≤ 1 day |
| Mean-motion difference | ≤ 0.05 rev/day |
| Period difference | ≤ 0.40 minutes |
| Inclination difference | ≤ 2 degrees |
| Circular RAAN difference | ≤ 5 degrees |
| Eccentricity difference | ≤ 0.02 |
| Circular argument-of-perigee difference | ≤ 5 degrees |
| Circular mean-anomaly difference | ≤ 10 degrees |
| Altitude difference | ≤ 50 km, secondary diagnostic |

Circular differences use the smaller wrapped separation:

```text
min(abs(a - b) mod 360, 360 - (abs(a - b) mod 360))
```

The exact final predicates remain authoritative after blocking. Same-NORAD
pairs are excluded from inter-object similarity results, while repeated
observations and occurrence identity are retained.

These thresholds are project parameters for a descriptive screen. They are not
universal orbital-dynamics or collision-assessment limits.

## Blocking, sparse-trie optimization, and identity

Naive comparison of all observations is quadratic and infeasible at this data
scale. SpaceGuard uses staged, recall-safe-relative-to-the-approved-predicate
blocking:

1. Epoch-day blocks with same/adjacent-day lookup.
2. Mean-motion blocks with same/adjacent-bin lookup.
3. Inclination and eccentricity refinement.
4. Circular angular bins with modulo wraparound.
5. Exact feature predicates after candidate blocking.

The block width must not exceed the corresponding accepted tolerance when only
same/adjacent bins are compared. Angular blocks at 0/360 degrees are neighbors.
Independent feature selectivities must not simply be multiplied: features are
correlated and nested block occupancy matters.

The sparse-trie implementation avoids materializing a Cartesian product of all
neighbor-bin combinations. Temporal batching uses one-day halos around a core
date because the approved epoch tolerance is one day.

Occurrence identity is more precise than NORAD ID alone. The project uses
canonical source content and an ordinal within identical-content groups to form
stable occurrence IDs. Unordered pair IDs are canonical and direction
independent. Phase 10.1 assigns ownership to the earlier `(epoch,
occurrence_id)` endpoint, with occurrence ID breaking equal-epoch ties. This
supports deterministic processing and idempotent retries.

## Phase 5 pilot results

The Phase 5 pilot is a bounded similarity experiment, not full-year candidate
generation. The completed pilot covered the 2025-10-06 core date and one-day
halos: `[2025-10-05, 2025-10-08)`.

Verified results:

- Valid observations in the pilot window: **152,935**
- Block-compatible observation pairs: **3,884,596**
- Exact-predicate observation-pair rows: **1,411,318**
- Unique unordered NORAD pairs: **211,933**
- Runtime: **218.527 seconds**

The full-data preflight used epoch-day and 0.10 rev/day primary blocks:

- Valid observations: **17,773,054**
- NORAD IDs: **31,711**
- Occupied blocks: **57,447**
- Compatible block combinations: **279,652**
- Conservative observation-pair upper bound: **161,067,306,004**

That upper bound includes repeated observations and same-object combinations
and does not apply all exact predicates. It is not a candidate count.

Phase 5 reports also established that the existing similarity selector is not a
complete conjunction detector. A physically close encounter can involve
objects whose orbital descriptors do not satisfy these similarity thresholds.

## Phase 6 and Phase 7 interpretation

Phase 6 visualizations summarize candidate distributions, pair frequencies,
orbital difference distributions, and bounded pilot behavior. Phase 7 examines
object and pair recurrence.

Recurrence counts describe how often identifiers appear in similarity output.
They do not represent object status, mission priority, physical proximity,
conjunction likelihood, or collision risk.

The dashboard reads generated Phase 5–7 summaries such as:

- `visualizations/similarity_analysis/pilot_summary.json`
- `visualizations/similarity_analysis/temporal_candidate_summary.csv`
- `visualizations/recurrence_analysis/top_objects_by_candidate_frequency.csv`
- `visualizations/recurrence_analysis/object_pair_concentration.csv`

## Phase 8 to Phase 10.1 scalability evidence

Phase 8–9 assessed whether the historical full-year similarity workload could
be safely processed locally or in a distributed environment.

Important results:

- Coarse whole-data upper bound: **161,067,306,004** observation pairs.
- Phase 10 full-window budget exceedances: **57 of 366** windows.
- Phase 10.1 ownership-aware exceedances: **4 of 366** windows.
- Phase 10.1 decision: **`NO_GO_WINDOW_BUDGET_EXCEEDED`**.

The bounds are conservative workload estimates, not actual candidate counts.
Windowing bounds peak work and isolates failures, but does not reduce total
eligible pair work. A calendar split alone does not make the entire workload
tractable.

Phase 9 recommended an ephemeral managed Apache Spark environment as the first
cloud option to price and test: one `n2-standard-4` master plus four
`n2-standard-8` workers, approximately 36 vCPU and 144 GiB provisioned
capacity before overhead. An institutional HPC fallback was also considered.
No cloud or HPC resources were provisioned.

The existing local environment is an 8 GB MacBook Air context using Spark
`local[2]`, a 2 GB driver, 32 shuffle partitions, and disk-only persistence
for the successful cleaning/preflight runs. Local full-year pair processing is
not approved.

## Bounded SGP4 research extension

The SGP4 work is research documentation and stored experiment evidence, not an
active Streamlit page and not operational collision prediction.

### Feasibility gate

The initial repository audit found no original TLE line 1/line 2, Cartesian
states, covariance, position/velocity uncertainty, or hard-body radii in the
historical Parquet dataset. Therefore:

- TLE lines cannot be reconstructed from derived elements without fabricating
  inputs.
- Collision probability cannot be calculated.
- The similarity selector cannot be treated as complete conjunction screening.

Later bounded experiments used separately retrieved, provenance-preserved
CelesTrak GP TLE records. The collision extension never reconstructs TLEs from
the historical Parquet.

### B1 and B2

B1 implemented a five-object, 24-hour SGP4 geometric prototype using:

- CelesTrak TLE retrieval and validation.
- Original TLE line preservation.
- Satrec construction checks and checksums.
- Common UTC timestamps.
- SGP4 TEME position (km) and velocity (km/s).
- Relative position, relative velocity, separation, and relative speed.
- Local-minimum detection and bounded TCA refinement.
- Immutable run-specific outputs.

The five objects were `25544`, `33591`, `20580`, `43013`, and `40967`, yielding
`5 × 4 / 2 = 10` unordered pairs.

B2 added boundary-minimum handling, multiple-minimum refinement, optimizer
success checks, nearby-point diagnostics, explicit failure status, and a fixed
sampling comparison at 120, 60, and 30 seconds. The B2 decision was
**CONDITIONAL PASS**.

The B2 fixed-window comparison produced:

- 307 detected minima at each sampling interval.
- 307 refined minima at each interval.
- 0 failed refinements.
- Maximum miss-distance difference versus the 30-second reference: **20.887
  km**.
- Maximum TCA difference: **20.491 seconds**.
- Maximum relative-speed difference: **0.00304 km/s**.
- Independent direct-SGP4 saved-state errors: **0.0 km** and **0.0 km/s** at
  stored precision.

The 30-second interval is a finer comparison reference, not mathematical truth.

### B3

B3 expanded the experiment to ten validated objects, 45 unordered pairs, and a
fixed 72-hour interval:

`2026-11-01T16:14:58.679459Z` through `2026-11-04T16:14:58.679459Z`

Objects:

`20580, 25544, 27424, 28654, 33591, 39084, 40069, 40967, 41866, 43013`

The experiment used 120-, 60-, and 30-second grids. The B3 run produced 3,374
detected minima at each interval, with the historical implementation reporting
4, 3, and 1 failed refinements respectively. Peak RSS remained below
approximately 92 MB in the later validation runs.

### B3.1 refinement validation

B3.1 reanalyzed all eight historical B3 refinement failures. They all had:

- Finite objective values.
- Valid brackets.
- Optimizer success.
- SGP4 error codes `0/0`.

The root cause was an overly strict nearby-point comparison relative to the
optimizer tolerance, not propagation failure. The corrected strategy:

1. Validates the bracket.
2. Samples nine continuous-time points.
3. Chooses a local sub-bracket.
4. Runs bounded optimization in that sub-bracket.
5. Records optimizer status, evaluations, candidate, and probe distances.

B3.1 run ID: `20261101T165703Z-phase-b3.1`

Results:

| Sampling | Detected | Boundary | Refined | Failed |
|---:|---:|---:|---:|---:|
| 120 s | 3,374 | 43 | 3,374 | 0 |
| 60 s | 3,374 | 43 | 3,374 | 0 |
| 30 s | 3,374 | 42 | 3,374 | 0 |

Cross-sampling validation matched all 6,748 rows: 3,374 30-second detections
against 60 seconds and 3,374 against 120 seconds, with zero unmatched and zero
ambiguous matches. Maximum differences versus the 30-second reference were
20.887 km in miss distance, 20.491 seconds in TCA, and 0.003037 km/s in
relative speed.

Five selected 30-second global minima were independently evaluated using direct
SGP4 calls every second over ±60 seconds. The dense minima matched the saved
TCA and distance at stored precision. This is finite local evidence, not proof
of global-minimum recall.

The B3.1 decision was **CONDITIONAL PASS**. The prototype remains limited to
ten objects and 72 hours and does not provide collision probability, complete
conjunction recall, or confirmed-collision declarations.

### Collision-extension scientific rules

The collision prototype uses:

```text
r_rel(t) = r1(t) - r2(t)
v_rel(t) = v1(t) - v2(t)
d(t) = ||r_rel(t)||
v_rel_speed(t) = ||v_rel(t)||
```

Both objects are propagated at the same UTC time in TEME. No TEME-to-ECEF
transformation is used. A geometric miss distance is not a collision,
proximity does not prove collision, and collision probability is unavailable
without covariance and hard-body radius data.

### Phase D collision-probability feasibility

Phase D is **BLOCKED** for a numerical collision probability. The saved B1,
B2, B3, and B3.1 artifacts provide validated SGP4 states in TEME
kilometres/kilometres per second, UTC encounter timing, relative geometry, and
TLE provenance. They do not provide a validated 6x6 covariance for either
object, covariance units/frame/timestamp provenance, trustworthy hard-body
radii, or a selected and independently validated encounter-plane method.
BSTAR and TLE/SGP4 model error are not substitutes for covariance.

`src/collision/collision_probability.py` defines the required input contract
and rejects missing, non-finite, non-symmetric, non-positive-semidefinite, or
wrong-unit inputs. Even with synthetic complete inputs, its safe boundary
refuses to return a Pc value until real covariance/radius data and a
documented method are supplied. It is intentionally separate from geometric
close-approach calculations and is not loaded by the dashboard.

Generate a bounded machine-readable feasibility report without downloading
data or modifying historical outputs:

```bash
PYTHONPATH=. .venv/bin/python -m src.collision.phase_d_feasibility
```

The report is written to a unique
`Dataset/collision_prototype/results/*-phase-d-feasibility-*/` directory.

## Current Streamlit application

The active dashboard pages are:

1. Overview
2. 3D Orbital Visualization
3. Dataset Explorer
4. Orbital Parameter Analysis
5. Recurrence Analysis
6. Similarity Analysis

Performance Analytics and Methodology are currently omitted from the dashboard
navigation. Their analysis code and outputs remain in the project. The SGP4 close-approach page is not active in the dashboard. Its code,
reports, raw TLEs, and result CSV/Parquet artifacts remain separate.

### Page-to-code mapping

| Dashboard page | Main functionality | Python module(s) | Data source |
|---|---|---|---|
| Overview | Project scope, quality, pilot, workload, architecture | `dashboard/app.py`, `dashboard/data.py` | Phase 5, 8, 9, 10, 10.1 JSON/CSV summaries |
| 3D Orbital Visualization | Selected-object approximate orbit geometry | `dashboard/app.py`, `dashboard/data.py`, `dashboard/orbits.py` | Cleaned Parquet and object summary |
| Dataset Explorer | Coverage, daily volume, quality, altitude/inclination | `dashboard/app.py`, `dashboard/data.py`, `dashboard/plots.py` | Cleaning, quality, histogram, Phase 10 summaries |
| Orbital Parameter Analysis | Seven parameter distributions | `dashboard/app.py`, `dashboard/plots.py` | `visualizations/*_histogram.csv` |
| Recurrence Analysis | Object/pair recurrence and temporal counts | `dashboard/app.py`, `dashboard/plots.py` | Phase 5 and Phase 7 summaries |
| Similarity Analysis | Bounded NORAD/pair pilot search | `dashboard/app.py`, `dashboard/data.py` | Phase 5 unique-pair and streamed detail CSVs |

### Dashboard data flow

```mermaid
flowchart LR
    RAW["Historical TLE-derived Parquet"] --> CLEAN["Cleaned Parquet"]
    CLEAN --> LOAD["dashboard/data.py"]
    SUM["Generated JSON/CSV summaries"] --> LOAD
    PILOT["Phase 5 pilot CSVs"] --> LOAD
    ENTRY["app.py"] --> APP["dashboard/app.py"]
    LOAD --> APP
    APP --> PLOTS["dashboard/plots.py"]
    APP --> ORBITS["dashboard/orbits.py"]
    PLOTS --> UI["Streamlit pages"]
    ORBITS --> UI
```

`dashboard/data.py` validates paths, limits small CSV sizes, performs
predicate-filtered Parquet reads, and streams the large pilot detail CSV.
`dashboard/plots.py` contains histogram, daily-count, workload, and
pair-frequency chart helpers. `dashboard/orbits.py` calculates approximate
elliptic geometry and renders the local NASA Earth texture.

### 3D visualization

The Earth is a Plotly spherical `Surface` centered at the origin. The local
NASA Visible Earth Blue Marble texture is stored at
`dashboard/assets/earth_texture.png`. Orbit paths use:

- Earth radius: 6,371 km.
- Earth gravitational parameter: 398,600.4418 km³/s².
- Mean motion converted from rev/day to radians/second.
- Kepler-equation solution.
- RAAN, inclination, and argument-of-perigee rotation.

This is an approximate two-body reconstruction, not precise SGP4 propagation,
live tracking, or Earth-fixed positioning.

## Installation, operation, and testing

Create and activate the environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Launch the dashboard from the project root:

```bash
streamlit run app.py
```

Stop it with `Ctrl+C`.

Run the available test suite:

```bash
PYTHONPATH=. .venv/bin/python -m unittest discover -s tests -q
```

Compile the dashboard:

```bash
PYTHONPATH=. .venv/bin/python -m py_compile dashboard/*.py
```

The application does not retrieve CelesTrak data at startup and does not run
the full-year Spark workload.

## Scientific limitations and viva guidance

Use these distinctions explicitly during a faculty demonstration:

- Orbital similarity is not physical proximity.
- Orbit intersection is not a conjunction.
- Proximity does not prove collision.
- Collision probability is not currently calculated.
- No covariance or hard-body radius is available in the prototype.
- Approximate two-body visualization is not precise SGP4 propagation.
- The bounded SGP4 prototype is not complete operational conjunction
  screening.
- Full-year historical workload feasibility has documented budget limitations.
- Workload upper bounds are not actual generated candidate counts.
- A 30-second sampling reference is not mathematical ground truth.
- TLE/SGP4 model error is not represented as a covariance.
- No operational object status is inferred.

Recommended viva explanation:

> SpaceGuard first cleans and analyzes a large TLE-derived historical dataset
> with Spark. It then uses blocking, exact predicates, occurrence identity,
> and deterministic ownership to study orbital-descriptor similarity. The
> dashboard presents audited summaries and approximate explanatory geometry.
> A separately versioned bounded SGP4 prototype demonstrates geometric
> close-approach methodology, but neither similarity nor geometric proximity
> is a collision probability or complete conjunction-screening result.

## References and licenses

- CelesTrak GP/TLE service used by the separately stored collision prototype:
  `https://celestrak.org/NORAD/elements/gp.php`
- NASA Visible Earth, *Blue Marble: Land Surface, Ocean Color and Sea Ice*:
  `https://visibleearth.nasa.gov/images/57730/blue-marble-land-surface-ocean-color-and-sea-ice`
  The bundled texture is public domain.
- Apache Spark/PySpark: `https://spark.apache.org/`
- Plotly: `https://plotly.com/python/`
- Streamlit: `https://streamlit.io/`
- `sgp4` Python package: `https://pypi.org/project/sgp4/`

The project uses the existing package licenses and does not claim that external
scientific sources or textures are project-owned.
