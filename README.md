# Privacy Risk in Wrist Accelerometer Data

This project uses NHANES wrist accelerometer data to test whether three days of activity can be linked to three other days from the same participant. The reference records form a gallery, and the records to be matched are called probes. The evaluation checks whether the closest gallery record has the same survey ID as the probe.

The pipeline runs in local PySpark. It keeps days with at least 600 valid wake minutes, then uses the first three and last three qualifying days for each participant with at least six. Each half is summarized with 113 features covering movement by time of day, waking activity, and estimated sleep. The project compares exact matching with approximate search, tests how time order and demographic grouping affect matching, and evaluates prediction of recorded gender on held-out participants. A Spark Structured Streaming job replays the precomputed probes and checks its matches against the batch run.

## Results

| Measure | Sample run | Full run |
| --- | ---: | ---: |
| Eligible participants | 2,407 | 11,729 |
| Rank-1 accuracy | 6.40% | 2.94% |
| Rank-1 random chance | 0.0415% | 0.0085% |
| Rank-5 accuracy | 13.67% | 7.08% |
| Rank-1 accuracy after shuffling probe minutes | 0.208% | 0.051% |

In the full run, the first candidate was correct for 345 of 11,729 probes. The true match appeared in the first five candidates for 830 probes. Matching within the same age and recorded-gender group reached 7.14% rank-1 accuracy, with 0.102% chance under those smaller galleries. The random forest reached a test ROC AUC of 0.647 for recorded-gender prediction. The streaming replay produced the same first-choice match as the batch run for every probe.

The experiment used separate days from the same monitoring period. Every probe had a counterpart in the gallery. The accuracy figures describe linkage under those conditions.

The [figure index](figs/figures/FIGURE_INDEX.md) lists the plots and their source tables. See the [sample and full results](figs/figures/tables/sample_vs_full.md), [control results](figs/figures/tables/controls.md), and [exact and approximate search timings](figs/figures/tables/lsh_vs_exact.md) for more detail.

## Repository layout

The commands below assume that all numbered Python scripts, `biosig_run.py`, `install_jdk.sh`, and `run_full_pipeline.sh` are in `src/`. The figure scripts are in `src/figures_src/`. Run the commands from the repository root.

| Path | Contents |
| --- | --- |
| `src/` | Pipeline stages, shared run configuration, and shell scripts |
| `figures_src/` | Figure generation scripts |
| `figs/` | Figures and summary tables included in the repository |
| `logs/` | Pipeline run logs |


## Setup

The scripts use `/home/coder/biosig-priv` for data and Spark scratch space. Place the repository there or update the paths in the scripts for your environment. The full-run shell script also reads a numeric Linux cgroup v2 memory limit from `/sys/fs/cgroup/memory.max`.

Use Python 3.9 or later and Java 17. On Debian or Ubuntu, `bash src/install_jdk.sh` installs the Java runtime. From the repository root, create and activate an environment using `requirements.txt` (or install into your preferred virtual or Conda environment), then create the required directories:

```bash
python3 -m venv env
source env/bin/activate
pip install -r requirements.txt
mkdir -p data spark-tmp
```

> **Note:** Make sure your environment is activated before running the pipeline scripts below (or set `PY` in `src/run_full_pipeline.sh` to point to the environment's Python executable).

The ingest and sample scripts each request a `40g` Spark driver heap. The cleaning stage requests `60g` in sample and check mode and `44g` in full mode. Plan for disk space for the unpacked CSVs, intermediate Parquet files, and Spark shuffle files.

## Data

The raw data must be downloaded separately before running the pipeline. This repository includes the processing code, figures, and summary tables.

Download version 1.0.3 of the NHANES 2011-2014 minute-level physical activity dataset by Lily Koffman and John Muschelli from [PhysioNet](https://physionet.org/content/minute-level-step-count-nhanes/1.0.3/).

1. Open the dataset page and scroll to the Files section.
2. Open the `csv/` folder and download `nhanes_1440_log10PAXMTSM.csv.xz`, `nhanes_1440_PAXPREDM.csv.xz`, and `nhanes_1440_PAXFLGSM.csv.xz`.
3. Extract the three `.xz` files and place the resulting `.csv` files directly in the repository's `data/` folder.
4. Download `subject-info.csv` from the top level of the release and place it in the same `data/` folder.

Alternatively, you can use the following command to download the files using your terminal:
```bash
wget -r -N -c -np https://physionet.org/files/minute-level-step-count-nhanes/1.0.3/
```

The ingest script expects the following filenames directly under `data/`.

| File in `data/` | Contents |
| --- | --- |
| `nhanes_1440_log10PAXMTSM.csv` | Minute-level movement summaries on a log scale |
| `nhanes_1440_PAXPREDM.csv` | Predicted wake, sleep, non-wear, and unknown wear states |
| `nhanes_1440_PAXFLGSM.csv` | Minute-level quality flags |
| `subject-info.csv` | Participant IDs, ages, recorded gender, and survey metadata |

## Run the pipeline

Convert the CSV grids to Parquet once. Run the second command if you also want the 3,000-participant development sample.

```bash
python src/01_csv_to_parquet.py
python src/02_make_subsample.py
```

### Sample run

Run the main stages in order. The sample run writes to unsuffixed paths under `data/` and puts its summary exports in `data/results/`. Start with empty sample output paths. Some stages stop if their outputs already exist.

```bash
(
  set -e
  for stage in 04_cleanse 06_curate 08_enrich 09_split 10_features \
               11_match 12_controls 13_mllib 14_streaming; do
    BIOSIG_RUN=sample python "src/${stage}.py"
  done
)
```

### Full run

When moving the scripts into `src/`, update the calls inside `src/run_full_pipeline.sh` as well. The runner changes into the repository root before executing Python. Its helper calls must use `$PY src/biosig_run.py`, and the stage execution line must use the following paths.

```bash
$PY src/biosig_run.py exec "${s}" -- $PY "src/${s}.py" || { echo "FAILED at ${s} $(date -Is)"; df -h /home/coder | tail -1; exit 1; }
```

Apply the helper path to the `note` and `prune` calls too. Keep `biosig_run.py` beside the numbered scripts so their imports resolve.

This run uses the full Parquet grids from the ingest step. The runner stops at the first failed stage and writes summary CSV and JSON files to `data/results_full/`.

```bash
log="logs/full_run_$(date +%Y%m%d_%H%M%S).log"
(
  set -o pipefail
  BIOSIG_LOG="$log" bash src/run_full_pipeline.sh 2>&1 | tee "$log"
)
```

| Setting | Effect |
| --- | --- |
| `BIOSIG_RUN=check` | Runs the wrapper on sample grids and writes to paths ending in `_check`. |
| `BIOSIG_PRUNE=0` | Keeps the large intermediate Parquet outputs the wrapper normally deletes after use. |
| `START_AT=13_mllib` | Resumes from the named stage if its input files are still present. |
| `BIOSIG_FRESH=1` | Deletes existing outputs for the selected full or check stages before rerunning them. This also resets streaming state if the streaming stage runs. |
| `BIOSIG_DRIVER_MEM`, `BIOSIG_SHUFFLE_PARTITIONS` | Override the shared Spark settings for stages in `full` mode. The two ingest and sampling scripts have their own settings. |

The numbered scripts `src/03_inspect_values.py`, `src/05_check_clean.py`, and `src/07_visualize_post_prep.py` are optional inspection and plotting steps. The last two use the cleaned sample data.

## Outputs and figures

- `data/results_full/` contains the pipeline counts, match summaries, control results, MLlib metrics, and streaming summaries.
- `data/parquet_features_full/` contains the standardized gallery and probe features. `data/parquet_match_results_full/` contains the batch matches. `data/stream_demo_full/` contains the streaming checkpoint and match output.
- [`figs/figures/report/`](figs/figures/report/) contains the report plots included in the repository. [`figs/figures/tables/`](figs/figures/tables/) contains the corresponding CSV and Markdown tables.

After moving the figure scripts, update the source-file scan in `src/figures_src/make_all_figures.py` from `ROOT / "figures_src"` to `ROOT / "src" / "figures_src"`.

To rebuild the report and slide figures, keep the outputs from both the sample and full runs and the full-run logs. The generator writes to `figures/` at the repository root.

```bash
.venv/bin/python figures_src/make_all_figures.py
```

Add `--force` to rebuild the cached Spark aggregates used by the plots.
