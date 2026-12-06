"""Readers for the small result tables. Every plotted number comes from these files."""
import json
from functools import lru_cache

import numpy as np
import pandas as pd

from style import CACHE, DATA, RESULTS

AGE_BANDS = [("03-11", 3, 11), ("12-17", 12, 17), ("18-29", 18, 29),
             ("30-44", 30, 44), ("45-59", 45, 59), ("60-80", 60, 80)]   # as in 12_controls
DAY_NAMES = {1: "Sunday", 2: "Monday", 3: "Tuesday", 4: "Wednesday", 5: "Thursday",
             6: "Friday", 7: "Saturday"}                                 # NHANES PAXDAYWM coding
GENDERS = ["Female", "Male"]


def age_band(age):
    for name, lo, hi in AGE_BANDS:
        if lo <= age <= hi:
            return name
    return None


def results_csv(name):
    path = RESULTS / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


@lru_cache(None)
def stats():
    return json.loads((RESULTS / "pipeline_stats.json").read_text())


def streaming_summary():
    return json.loads((RESULTS / "streaming_summary.json").read_text())


def cache(name):
    path = CACHE / name
    if not path.exists():
        raise FileNotFoundError(f"{path} (run aggregate.py first)")
    return pd.read_parquet(path) if name.endswith(".parquet") else pd.read_csv(path)


def spark_csv_dir(path):
    """Read a Spark coalesce(1) CSV output directory (the sample-run tables)."""
    parts = sorted(path.glob("part-*.csv"))
    if len(parts) != 1:
        raise FileNotFoundError(f"expected one part file in {path}")
    return pd.read_csv(parts[0])


@lru_cache(None)
def features_raw():
    """Raw (unstandardized) feature rows of the full cohort: one row per participant-half."""
    df = pd.read_parquet(DATA / "parquet_features_raw_full")
    df["age_band"] = df["age"].map(age_band)
    return df


def diurnal_cols():
    return [f"diurnal_{i:02d}" for i in range(96)]


def bin_hours():
    """Center of each 15-minute diurnal bin, in hours after midnight."""
    return np.arange(96) / 4 + 0.125


@lru_cache(None)
def sample_results():
    """Headline numbers of the 3,000-participant sample run, read from its own outputs."""
    match = pd.read_parquet(DATA / "parquet_match_results")
    overview = spark_csv_dir(DATA / "csv_controls" / "overview").set_index("control")
    gender = spark_csv_dir(DATA / "csv_mllib" / "gender_metrics").set_index("model")
    stream = spark_csv_dir(DATA / "stream_demo" / "summaries" / "validation_csv").iloc[0]
    n = len(match)
    return {"n": n, "chance": 1 / n, "rank1": match["correct"].mean(),
            "rank5": match["rank5_correct"].mean(),
            "within_rank1": overview.loc["within_stratum", "rank1_min"],
            "within_chance": overview.loc["within_stratum", "chance"],
            "shuffled_rank1": overview.loc["shuffled_probe", "rank1_min"],
            "gender_auc_rf": gender.loc["random_forest", "auc"],
            "gender_auc_lr": gender.loc["logistic_regression", "auc"],
            "streaming_rank1": stream["streaming_rank1"], "batch_rank1": stream["batch_rank1"]}


@lru_cache(None)
def full_results():
    match = results_csv("match_summary").iloc[0]
    overview = results_csv("controls_overview").set_index("control")
    gender = results_csv("mllib_gender_metrics").set_index("model")
    stream = streaming_summary()
    n = int(match["n_probes"])
    return {"n": n, "chance": float(match["chance"]), "rank1": float(match["rank1_accuracy"]),
            "rank5": float(match["rank5_accuracy"]),
            "within_rank1": overview.loc["within_stratum", "rank1_min"],
            "within_chance": overview.loc["within_stratum", "chance"],
            "shuffled_rank1": overview.loc["shuffled_probe", "rank1_min"],
            "gender_auc_rf": gender.loc["random_forest", "auc"],
            "gender_auc_lr": gender.loc["logistic_regression", "auc"],
            "streaming_rank1": stream["streaming_rank1"], "batch_rank1": stream["batch_rank1"]}
