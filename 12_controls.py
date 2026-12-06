# Stage 8 - Controls. Compare demographic restriction, shuffled probe minutes,
# and three alternative day assignments with the original matching result.
# Uses the same 113 features and Euclidean distance as Stages 6 and 7.
# Minute controls also need parquet_split; preprocessing uses the saved parameters.

from pyspark.sql import functions as F
from pyspark.sql.window import Window
from pyspark import StorageLevel
from pathlib import Path

import biosig_run as cfg  # BIOSIG_RUN=sample (default) or full; see biosig_run.py

spark = cfg.spark_session("controls", memory=("8g", "44g"), partitions=("32", "600"))

DATA_DIR    = cfg.DATA_DIR
FEATURE_DIR = cfg.out("parquet_features")
MATCH_DIR   = cfg.out("parquet_match_results")
SPLIT_DIR   = cfg.out("parquet_split")
PARAM_DIR   = cfg.out("parquet_features_parameters")
OUT_DIR     = cfg.out("parquet_controls")
CSV_DIR     = cfg.out("csv_controls")
PROBE_PARTITIONS = cfg.pick(32, 128)

# Stop before expensive work if a previous run already created these outputs.
# A suffixed run (BIOSIG_RUN=full) with --fresh / BIOSIG_FRESH=1 deletes them first.
cfg.fresh(OUT_DIR, CSV_DIR)
for directory in [OUT_DIR, CSV_DIR]:
    if Path(directory.removeprefix("file://")).exists():
        raise FileExistsError(f"Output exists: {directory}. Choose new OUT_DIR and CSV_DIR values.")

SHUFFLE_SEED = 42
SPLIT_SEEDS = [17, 29, 43]
keys = ["SEQN", "role"]
diurnal_cols = [f"diurnal_{i:02d}" for i in range(96)]
activity_cols = (["activity_mean", "activity_std"] +
    [f"activity_p{p}" for p in [10, 25, 50, 75, 90, 95]] + ["activity_daily_total"])
sleep_cols = [f"sleep_{name}_{stat}"
    for name in ["onset", "wake", "duration", "midpoint"]
    for stat in ["mean", "std"]]
feature_cols = diurnal_cols + activity_cols + sleep_cols

# Repeated experiments need a few functions. The main experiment steps follow below.
# This is the Stage 6 extraction code, including the same sleep episode rules.
def extract_features(split):
    subjects = split.select(*keys, "gender", "age", "cycle").distinct()

    # Group A: mean movement in each 15-minute clock bin, across all three days
    # avg() ignores null movement, so masked minutes do not enter the calculation
    bins = split.withColumn("clock_bin", F.floor((F.col("minute") - 1) / 15))
    diurnal = (bins.groupBy(*keys)
        .pivot("clock_bin", list(range(96)))
        .agg(F.avg("movement")))

    diurnal_cols = [f"diurnal_{i:02d}" for i in range(96)]
    diurnal = diurnal.select(*keys,
        *[F.col(str(i)).alias(name) for i, name in enumerate(diurnal_cols)])

    # Group B: continuous activity statistics over valid wake minutes
    wake = split.filter((F.col("valid_wake") == True) &
                        (F.col("movement").isNotNull()))
    activity = (wake.groupBy(*keys).agg(
        F.avg("movement").alias("activity_mean"),
        F.stddev_samp("movement").alias("activity_std"),
        F.percentile_approx("movement", [0.10, 0.25, 0.50, 0.75, 0.90, 0.95], 10000).alias("q"),
        (F.sum("movement") / F.countDistinct("PAXDAYM")).alias("activity_daily_total")))

    # movement is already log10 MIMS, so the daily total is in those transformed units
    percentiles = [10, 25, 50, 75, 90, 95]
    activity = activity.select(*keys, "activity_mean", "activity_std",
        *[F.col("q")[i].alias(f"activity_p{p}") for i, p in enumerate(percentiles)],
        "activity_daily_total")
    activity_cols = (["activity_mean", "activity_std"] +
                     [f"activity_p{p}" for p in percentiles] + ["activity_daily_total"])

    # Group C: sleep timing from wear labels, using the longest episode per night
    # Join sleep bouts separated by at most 30 observed wake minutes. Missing minutes,
    # non-wear and role boundaries break the timeline; never join across those gaps.
    # Require observed wake before and after each episode to exclude cut-off sleep.
    # Keep the absolute day index. Never splice nonconsecutive selected days.
    timeline = split.select(*keys, "PAXDAYM", "minute", "wearstate").withColumn(
        "t", (F.col("PAXDAYM").cast("long") - 1) * 1440 + F.col("minute") - 1)
    w = Window.partitionBy(*keys).orderBy("t")
    valid = F.col("wearstate").isin(1, 2)
    timeline = timeline.withColumn("prev_t", F.lag("t").over(w)).withColumn(
        "prev_valid", F.lag(valid).over(w))
    boundary = (~F.coalesce(valid, F.lit(False))) | (
        ~F.coalesce(F.col("prev_valid"), F.lit(False))) | (
        F.col("prev_t").isNull()) | (F.col("t") != F.col("prev_t") + 1)
    timeline = timeline.withColumn("segment", F.sum(boundary.cast("int")).over(
        w.rowsBetween(Window.unboundedPreceding, Window.currentRow)))
    sw = Window.partitionBy(*keys, "segment")
    timeline = timeline.filter(valid).withColumn("segment_start", F.min("t").over(sw)).withColumn(
        "segment_end", F.max("t").over(sw))
    sleep = timeline.filter(F.col("wearstate") == 2)
    ew = Window.partitionBy(*keys, "segment").orderBy("t")
    sleep = sleep.withColumn("prev_sleep", F.lag("t").over(ew))
    sleep = sleep.withColumn("episode", F.sum(F.when(
        (F.col("prev_sleep").isNull()) | (F.col("t") - F.col("prev_sleep") > 31), 1
    ).otherwise(0)).over(ew.rowsBetween(Window.unboundedPreceding, Window.currentRow)))
    episodes = sleep.groupBy(*keys, "segment", "episode").agg(
        F.min("t").alias("start"), (F.max("t") + 1).alias("end"),
        F.count("t").cast("double").alias("duration"),
        F.first("segment_start").alias("segment_start"),
        F.first("segment_end").alias("segment_end"))
    episodes = episodes.filter((F.col("start") > F.col("segment_start")) &
                               (F.col("end") <= F.col("segment_end")))
    episodes = episodes.withColumn("night", F.floor((F.col("start") - 720) / 1440))
    rank = Window.partitionBy(*keys, "night").orderBy(F.desc("duration"), "start")
    nights = episodes.withColumn("rank", F.row_number().over(rank)).filter(F.col("rank") == 1)
    nights = nights.withColumn("onset", F.col("start") - (F.col("night") * 1440 + 720))
    nights = nights.withColumn("wake", F.col("end") - (F.col("night") * 1440 + 720))
    nights = nights.withColumn("midpoint", (F.col("onset") + F.col("wake")) / 2)
    sleep_summary = nights.groupBy(*keys).agg(F.count("night").alias("sleep_nights"), *[
        expr for name in ("onset", "wake", "duration", "midpoint")
        for expr in (F.avg(name).alias(f"sleep_{name}_mean"),
                     F.stddev_samp(name).alias(f"sleep_{name}_std"))])


    # Timing is measured from the onset night's noon to avoid a jump at midnight.
    # Wake can exceed 1440. Duration counts sleep minutes, excluding wake interruptions.
    # This is a wear-label estimate; sleep close to noon can still cross the clock boundary.
    # A half with only one observed night has null variability, not zero variability.
    sleep_cols = [f"sleep_{name}_{stat}"
        for name in ["onset", "wake", "duration", "midpoint"]
        for stat in ["mean", "std"]]
    feature_cols = diurnal_cols + activity_cols + sleep_cols

    # Both roles pass through exactly the same aggregations and joins
    raw = (subjects.join(diurnal, on=keys, how="left")
        .join(activity, on=keys, how="left")
        .join(sleep_summary, on=keys, how="left")
        .cache())

    return raw


# Refit preprocessing only when changing the gallery/probe day assignment.
# Diurnal fills use each role's mean; all other fills and scaling use gallery rows.
def fit_features(raw):
    role_means = {r["role"]: r.asDict() for r in raw.groupBy("role")
        .agg(*[F.avg(c).alias(c) for c in feature_cols]).collect()}

    filled_cols = []
    fill_values = {}
    for c in feature_cols:
        gallery_fill = role_means["gallery"][c]
        probe_fill = role_means["probe"][c] if c in diurnal_cols else gallery_fill
        if gallery_fill is None or probe_fill is None:
            raise ValueError(f"No population mean available for {c}; inspect the raw features.")
        fill_values[c] = (gallery_fill, probe_fill)
        fill = (F.when(F.col("role") == "gallery", F.lit(gallery_fill))
            .otherwise(F.lit(probe_fill)))
        filled_cols.append(F.coalesce(F.col(c), fill).alias(c))

    filled = raw.select(*keys, "gender", "age", "cycle", *filled_cols).cache()

    # Fit means and standard deviations on gallery rows only, then apply to both roles
    stats = (filled.filter(F.col("role") == "gallery").agg(*[
        expr for c in feature_cols for expr in [
            F.avg(c).alias(c + "_mean"), F.stddev_samp(c).alias(c + "_std")]
        ]).first().asDict())

    scaled_cols = []
    parameter_rows = []
    for i, c in enumerate(feature_cols):
        mean = stats[c + "_mean"]
        std = stats[c + "_std"]
        # A constant gallery feature cannot have unit variance; use scale 1 instead
        constant = std is None or std == 0
        scale = 1.0 if constant else std
        scaled_cols.append(((F.col(c) - mean) / scale).alias(c))
        gallery_fill, probe_fill = fill_values[c]
        parameter_rows.append((i, c, gallery_fill, probe_fill, mean, scale, constant))

    features = filled.select(*keys, "gender", "age", "cycle", *scaled_cols).cache()
    parameters = spark.createDataFrame(parameter_rows,
        "feature_index int, feature string, gallery_fill double, probe_fill double, "
        "gallery_mean double, scale double, constant boolean")

    features.count()
    filled.unpersist()
    return features, parameters


# Shuffling does not change the gallery. Reuse its saved fills, means and scales.
# This also freezes the original probe diurnal fill values instead of refitting them.
def apply_parameters(raw, parameter_rows):
    columns = []
    for r in parameter_rows:
        fill = (F.when(F.col("role") == "gallery", F.lit(r["gallery_fill"]))
            .otherwise(F.lit(r["probe_fill"])))
        value = (F.coalesce(F.col(r["feature"]), fill) - r["gallery_mean"]) / r["scale"]
        columns.append(value.alias(r["feature"]))
    return raw.select(*keys, "gender", "age", "cycle", *columns)


def check_features(df, expected_roles):
    counts = {r["role"]: r["count"] for r in df.groupBy("role").count().collect()}
    duplicates = df.groupBy(*keys).count().filter(F.col("count") != 1).count()
    invalid = df.select(F.greatest(*[
        (F.col(c).isNull() | F.isnan(c) | (F.abs(F.col(c)) == float("inf"))).cast("int")
        for c in feature_cols]).alias("invalid")).filter(F.col("invalid") == 1).count()
    if counts != expected_roles or duplicates or invalid:
        raise ValueError(f"Invalid feature table: roles={counts}, duplicates={duplicates}, invalid={invalid}")


def match_probes(df, stratified=False):
    # Both controls and baseline use the same distance and gallery-ID tie break.
    group_cols = ["age_band", "gender"] if stratified else []
    p = (df.filter(F.col("role") == "probe").select(
        F.col("SEQN").alias("probe_SEQN"), *group_cols,
        *[F.col(c).alias("p_" + c) for c in feature_cols])
        .repartition(PROBE_PARTITIONS, "probe_SEQN"))
    g = df.filter(F.col("role") == "gallery").select(
        F.col("SEQN").alias("gallery_SEQN"), *group_cols,
        *[F.col(c).alias("g_" + c) for c in feature_cols])
    pairs = p.join(F.broadcast(g), on=group_cols, how="inner") if stratified else p.crossJoin(F.broadcast(g))
    terms = [(F.col("p_" + c) - F.col("g_" + c)) ** 2 for c in feature_cols]
    while len(terms) > 1:
        terms = [terms[i] + terms[i + 1] if i + 1 < len(terms) else terms[i]
                 for i in range(0, len(terms), 2)]
    distances = pairs.select("probe_SEQN", "gallery_SEQN", F.sqrt(terms[0]).alias("distance"))
    # min(struct) picks the smallest distance, then the smallest ID, exactly as Stage 7.
    # Only rank-1 is needed here, so we need not sort or retain all candidate ranks.
    best = distances.groupBy("probe_SEQN").agg(
        F.min(F.struct("distance", "gallery_SEQN")).alias("best"),
        F.count("gallery_SEQN").alias("n_candidates"))
    return best.select(F.col("probe_SEQN").alias("SEQN"),
        F.col("best.gallery_SEQN").alias("matched_SEQN"), "n_candidates").withColumn(
        "correct", F.col("SEQN") == F.col("matched_SEQN"))


def score(matches):
    result = matches.agg(F.count("SEQN").alias("n"),
        F.sum(F.col("correct").cast("long")).alias("correct"),
        F.avg(1.0 / F.col("n_candidates")).alias("chance"),
        F.avg("n_candidates").alias("mean_candidates")).first()
    if result["n"] != N:
        raise ValueError(f"Expected {N} evaluated probes, found {result['n']}")
    return result["n"], result["correct"], result["correct"] / result["n"], result["chance"], result["mean_candidates"]


def sleep_missing(raw):
    # Report this because random day assignments can leave fewer complete nights.
    return raw.filter(F.col("role") == "probe").agg(
        F.avg(F.col("sleep_midpoint_std").isNull().cast("double")).alias("missing")).first()["missing"]


def write_summary(df, name):
    df.write.mode("errorifexists").parquet(f"{OUT_DIR}/{name}")
    # Spark CSV output is a directory containing one part file and a success marker.
    df.coalesce(1).write.mode("errorifexists").option("header", True).csv(f"{CSV_DIR}/{name}")


# Read the original results and check that the control cohort is unchanged
features = spark.read.parquet(FEATURE_DIR).cache()
# Cohort size comes from the Stage 6 output (2,407 for the sample).
N = features.select("SEQN").distinct().count()
print("Participants in the control cohort:", N, flush=True)
check_features(features, {"gallery": N, "probe": N})
if features.filter(F.col("SEQN").isNull()).count():
    raise ValueError("Missing participant IDs in the feature table.")
people = features.filter(F.col("role") == "probe").select("SEQN", "age", "gender")
gallery_ids = features.filter(F.col("role") == "gallery").select("SEQN")
if people.select("SEQN").join(gallery_ids, on=["SEQN"], how="left_anti").count():
    raise ValueError("Probe and gallery participant sets differ.")

baseline = spark.read.parquet(MATCH_DIR)
if baseline.count() != N or baseline.select("SEQN").distinct().count() != N:
    raise ValueError(f"Expected {N} unique baseline probe results.")
if people.select("SEQN").join(baseline.select("SEQN"), on=["SEQN"], how="left_anti").count():
    raise ValueError("Baseline results do not cover the feature-table participants.")
if baseline.filter((F.col("correct").isNull()) | (F.col("matched_SEQN").isNull()) |
    (F.col("correct") != (F.col("SEQN") == F.col("matched_SEQN")))).count():
    raise ValueError("Invalid baseline correctness labels.")

parameter_rows = spark.read.parquet(PARAM_DIR).orderBy("feature_index").collect()
if [r["feature"] for r in parameter_rows] != feature_cols:
    raise ValueError("Saved parameters do not match the Stage 6 feature order.")

split = spark.read.parquet(SPLIT_DIR)
# Drop extra participants if present, then require exactly the original six unique days.
split = split.join(people.select("SEQN"), on=["SEQN"], how="inner")
if split.groupBy("SEQN", "PAXDAYM", "minute").count().filter(F.col("count") != 1).count():
    raise ValueError("Duplicate minutes or overlapping gallery/probe days in parquet_split.")
original_days = split.select("SEQN", "PAXDAYM", "role").distinct().cache()
if original_days.groupBy("SEQN", "PAXDAYM").count().filter(F.col("count") != 1).count():
    raise ValueError("A day is assigned to both roles.")
day_counts = original_days.groupBy(*keys).count()
if (day_counts.count() != 2 * N or day_counts.filter(F.col("count") != 3).count() or
        original_days.select("SEQN").distinct().count() != N):
    raise ValueError("Expected three gallery and three probe days per participant.")

# Recompute the original features once to check that this copy of the extraction
# code and the current minute input reproduce the saved baseline experiment.
print("Checking original feature extraction and baseline matching...", flush=True)
original_raw = extract_features(split)
original_scaled = apply_parameters(original_raw, parameter_rows).cache()
check_features(original_scaled, {"gallery": N, "probe": N})
comparison = original_scaled.alias("new").join(features.alias("old"), on=keys, how="inner")
feature_error = comparison.select(F.greatest(*[
    F.abs(F.col("new." + c) - F.col("old." + c)) for c in feature_cols
]).alias("error")).agg(F.max("error")).first()[0]
# percentile_approx can change slightly when input aggregation order changes.
# Check the other features strictly and report the overall difference separately.
non_quantile_cols = [c for c in feature_cols if not c.startswith("activity_p")]
non_quantile_error = comparison.select(F.greatest(*[
    F.abs(F.col("new." + c) - F.col("old." + c)) for c in non_quantile_cols
]).alias("error")).agg(F.max("error")).first()[0]
if non_quantile_error is None or non_quantile_error > 1e-6:
    raise ValueError(f"Recomputed non-quantile features differ from Stage 6: {non_quantile_error}")
replayed = match_probes(features).cache()
changed_matches = (replayed.select("SEQN", F.col("matched_SEQN").alias("new_match"))
    .join(baseline.select("SEQN", "matched_SEQN"), on=["SEQN"])
    .filter(F.col("new_match") != F.col("matched_SEQN")).count())
if changed_matches:
    raise ValueError(f"Baseline replay disagrees for {changed_matches} probes; check input versions.")
baseline_score = score(replayed)
baseline_sleep_missing = sleep_missing(original_raw)
run_rows = [("baseline", None, *baseline_score, baseline_sleep_missing)]
replayed.unpersist()
original_scaled.unpersist()

# Control 1: fixed age bands crossed with recorded gender, chosen before matching.
# These broad life-stage bands keep candidate sets interpretable; no tuning by accuracy.
print("Control 1: matching within age-band and gender groups...", flush=True)
age_band = (F.when(F.col("age").between(3, 11), "03-11")
    .when(F.col("age").between(12, 17), "12-17")
    .when(F.col("age").between(18, 29), "18-29")
    .when(F.col("age").between(30, 44), "30-44")
    .when(F.col("age").between(45, 59), "45-59")
    .when(F.col("age").between(60, 80), "60-80"))
stratified = features.withColumn("age_band", age_band)
if stratified.filter((F.col("age_band").isNull()) | (F.col("gender").isNull()) |
    (~F.col("gender").isin("Male", "Female")) |
    (F.col("age") != F.floor("age"))).count():
    raise ValueError("Missing/unexpected age or gender; define strata for these values before proceeding.")
if features.select("SEQN", "age", "gender").distinct().count() != N:
    raise ValueError("Gallery and probe demographics differ for the same participant.")
stratum_sizes = (stratified.filter(F.col("role") == "gallery")
    .groupBy("age_band", "gender").count().withColumnRenamed("count", "gallery_size"))
within = match_probes(stratified, stratified=True).cache()
within_score = score(within)
run_rows.append(("within_stratum", None, *within_score, baseline_sleep_missing))
within_detail = (within.join(stratified.filter(F.col("role") == "probe")
    .select("SEQN", "age_band", "gender"), on=["SEQN"])
    .join(baseline.select("SEQN", F.col("correct").alias("baseline_correct")), on=["SEQN"]))
strata_summary = (within_detail.groupBy("age_band", "gender").agg(
    F.count("SEQN").alias("n_probes"),
    F.sum(F.col("correct").cast("int")).alias("n_correct"),
    F.avg(F.col("correct").cast("double")).alias("rank1_accuracy"),
    F.avg(F.col("baseline_correct").cast("double")).alias("unrestricted_rank1"))
    .join(stratum_sizes, on=["age_band", "gender"])
    .withColumn("chance", 1.0 / F.col("gallery_size"))
    .withColumn("accuracy_over_chance", F.col("rank1_accuracy") / F.col("chance")))
print("Within-stratum accuracy and chance:")
strata_summary.orderBy("age_band", "gender").show(20, truncate=False)
mean_stratum_size = stratum_sizes.agg(F.avg("gallery_size")).first()[0]
print("Mean size across occupied strata:", mean_stratum_size)
print("Mean candidate-set size experienced by a probe:", within_score[4])
write_summary(strata_summary, "strata")
within.unpersist()

# Control 2: permute whole minute records across the three probe days per person.
# Keep movement, wearstate, flag and valid_wake together, including null movement.
# Destination day/minute labels stay fixed. Gallery minutes are never shuffled.
# Hash sorting makes the permutation reproducible, independent of input partition order.
print("Control 2: shuffling probe minutes before feature extraction...", flush=True)
probe_minutes = split.filter(F.col("role") == "probe")
chronological = Window.partitionBy("SEQN").orderBy("PAXDAYM", "minute")
random_order = Window.partitionBy("SEQN").orderBy(
    F.xxhash64("SEQN", "PAXDAYM", "minute", F.lit(SHUFFLE_SEED)), "PAXDAYM", "minute")
slots = (probe_minutes.select("SEQN", "PAXDAYM", "PAXDAYWM", "minute", "role", "age", "gender", "cycle")
    .withColumn("shuffle_index", F.row_number().over(chronological)))
payload = (probe_minutes.withColumn("shuffle_index", F.row_number().over(random_order))
    .select("SEQN", "shuffle_index", "movement", "wearstate", "flag", "valid_wake",
        F.col("PAXDAYM").alias("source_day"), F.col("minute").alias("source_minute")))
shuffled_minutes = (slots.join(payload, on=["SEQN", "shuffle_index"])
    .persist(StorageLevel.DISK_ONLY))
shuffle_audit = shuffled_minutes.agg(F.count("SEQN").alias("minute_rows"),
    F.sum(((F.col("PAXDAYM") != F.col("source_day")) |
           (F.col("minute") != F.col("source_minute"))).cast("long")).alias("moved_rows")).first()
if shuffle_audit["minute_rows"] != probe_minutes.count():
    raise ValueError("Shuffling lost or duplicated minute rows.")
if shuffle_audit["moved_rows"] == 0:
    raise ValueError("Shuffling did not move any minute records.")
shuffled_raw = extract_features(shuffled_minutes)
shuffled_scaled = apply_parameters(shuffled_raw, parameter_rows).cache()
check_features(shuffled_scaled, {"probe": N})

# Verify value preservation with counts and sums for each participant.
# The one-to-one permutation itself preserves the full multiset of joint minute records.
checks = [F.count("movement").alias("n_movement"), F.sum("movement").alias("sum_movement"),
    F.sum(F.col("valid_wake").cast("long")).alias("n_wake"),
    F.sum(F.when(F.col("valid_wake") == True, F.col("movement"))).alias("sum_wake")]
before = probe_minutes.groupBy("SEQN").agg(*checks)
after = shuffled_minutes.groupBy("SEQN").agg(*checks)
audit = before.alias("before").join(after.alias("after"), on=["SEQN"])
checks_equal = F.lit(True)
for c in ["n_movement", "sum_movement", "n_wake", "sum_wake"]:
    a, b = F.col("before." + c), F.col("after." + c)
    checks_equal = checks_equal & (a.eqNullSafe(b) | F.coalesce(
        F.abs(a - b) <= 1e-8 * F.greatest(F.lit(1.0), F.abs(a)), F.lit(False)))
preservation_errors = audit.filter(~checks_equal).count()
if preservation_errors:
    raise ValueError("Shuffle failed the per-person value-preservation checks.")

# Report, rather than assume, how much the activity features changed.
# Approximate quantiles can differ slightly with aggregation order.
activity_comparison = (shuffled_raw.alias("shuffled").join(
    original_raw.filter(F.col("role") == "probe").alias("original"), on=keys))
activity_changes = activity_comparison.agg(*[
    F.max(F.abs(F.col("shuffled." + c) - F.col("original." + c))).alias(c)
    for c in activity_cols]).first().asDict()
shuffled_features = (features.filter(F.col("role") == "gallery").select(*keys, "gender", "age", "cycle", *feature_cols)
    .unionByName(shuffled_scaled))
shuffled_matches = match_probes(shuffled_features)
shuffled_score = score(shuffled_matches)
shuffled_sleep_missing = sleep_missing(shuffled_raw)
run_rows.append(("shuffled_probe", SHUFFLE_SEED, *shuffled_score, shuffled_sleep_missing))
shuffle_summary = spark.createDataFrame([(SHUFFLE_SEED, shuffle_audit["minute_rows"],
    shuffle_audit["moved_rows"], preservation_errors)],
    "seed int, minute_rows long, moved_rows long, value_preservation_errors long")
write_summary(shuffle_summary, "shuffle_audit")
write_summary(spark.createDataFrame(list(activity_changes.items()),
    "feature string, max_absolute_raw_change double"), "shuffle_activity_changes")
print("Shuffled minute rows / moved rows:", shuffle_audit["minute_rows"], shuffle_audit["moved_rows"])
print("Per-participant value-preservation errors:", preservation_errors)
print("Shuffled rank-1 accuracy: {:.4%}; chance: {:.4%}".format(shuffled_score[2], shuffled_score[3]))
shuffled_scaled.unpersist()
shuffled_raw.unpersist()
shuffled_minutes.unpersist()
original_raw.unpersist()

# Control 3: three reproducible random 3+3 splits of the SAME six retained days.
# Keep the participant cohort and day pool fixed; only change the day assignments.
# Original PAXDAYM values are kept, so gaps never become artificial adjacent nights.
# Each split refits role-specific diurnal fills and gallery-only scaling from scratch.
day_pool = original_days.select("SEQN", "PAXDAYM")
assignment_tables = []
parameter_tables = []
stability_scores = []
for seed in SPLIT_SEEDS:
    print(f"Control 3: extracting features and matching split seed {seed}...", flush=True)
    order = Window.partitionBy("SEQN").orderBy(
        F.xxhash64("SEQN", "PAXDAYM", F.lit(seed)), "PAXDAYM")
    assignment = (day_pool.withColumn("position", F.row_number().over(order))
        .withColumn("role", F.when(F.col("position") <= 3, "gallery").otherwise("probe"))
        .select("SEQN", "PAXDAYM", "role"))
    if assignment.groupBy(*keys).count().filter(F.col("count") != 3).count():
        raise ValueError(f"Split {seed} does not contain three days per role.")
    changed_days = (assignment.alias("new").join(original_days.alias("old"), on=["SEQN", "PAXDAYM"])
        .filter(F.col("new.role") != F.col("old.role")).count())
    if changed_days == 0:
        raise ValueError("Alternative split is identical to the baseline assignment.")
    assignment_tables.append(assignment.withColumn("seed", F.lit(seed)))
    alternate_minutes = (split.drop("role").join(assignment, on=["SEQN", "PAXDAYM"])
        .persist(StorageLevel.DISK_ONLY))
    alternate_raw = extract_features(alternate_minutes)
    alternate_features, alternate_parameters = fit_features(alternate_raw)
    check_features(alternate_features, {"gallery": N, "probe": N})
    split_score = score(match_probes(alternate_features))
    split_missing = sleep_missing(alternate_raw)
    run_rows.append(("alternative_split", seed, *split_score, split_missing))
    stability_scores.append(split_score[2])
    parameter_tables.append(alternate_parameters.withColumn("seed", F.lit(seed)))
    print("Changed participant-days:", changed_days)
    print("Rank-1 accuracy: {:.4%}; probe halves missing sleep variability: {:.2%}".format(
        split_score[2], split_missing))
    alternate_features.unpersist()
    alternate_raw.unpersist()
    alternate_minutes.unpersist()

assignments = assignment_tables[0]
parameters = parameter_tables[0]
for other in assignment_tables[1:]:
    assignments = assignments.unionByName(other)
for other in parameter_tables[1:]:
    parameters = parameters.unionByName(other)
write_summary(assignments, "split_assignments")
write_summary(parameters, "split_parameters")

# All accuracies and chances are stored as fractions in Parquet/CSV.
# Overall within-stratum chance is mean(1 / candidate-set size) over probes.
runs = spark.createDataFrame(run_rows,
    "experiment string, seed int, n_probes long, n_correct long, rank1_accuracy double, "
    "chance double, mean_candidates double, probe_sleep_variability_missing double")
write_summary(runs, "runs")
overview = spark.createDataFrame([
    ("baseline", baseline_score[2], baseline_score[2], baseline_score[3]),
    ("within_stratum", within_score[2], within_score[2], within_score[3]),
    ("shuffled_probe", shuffled_score[2], shuffled_score[2], shuffled_score[3]),
    ("split_stability", min(stability_scores), max(stability_scores), 1 / N)],
    "control string, rank1_min double, rank1_max double, chance double")
write_summary(overview, "overview")

print("Control results (percent):")
overview.select("control", (100 * F.col("rank1_min")).alias("rank1_min_pct"),
    (100 * F.col("rank1_max")).alias("rank1_max_pct"),
    (100 * F.col("chance")).alias("chance_pct")).show(truncate=False)
print("Individual runs; missing sleep variability is measured before imputation:")
runs.orderBy("experiment", "seed").show(truncate=False)
print("Baseline feature reproduction, largest absolute difference:", feature_error)
print("Largest difference excluding approximate quantiles:", non_quantile_error)
print("Baseline replay disagreement (should be 0):", changed_matches)
print("Baseline rank-1 minus shuffled rank-1, percentage points:",
      100 * (baseline_score[2] - shuffled_score[2]))
print("Above within-stratum chance supports signal beyond these broad age/gender groups.")
print("Shuffling preserves activity distributions, so residual accuracy need not equal chance.")
print("The split range is descriptive, not a confidence interval; complete-night coverage can change.")
print("All controls retain the original sleep features and their imputation limitation.")
print("Wrote control summaries:", OUT_DIR, "and", CSV_DIR)

# Surface the headline tables as single named CSV files for the report
cfg.export_csv(overview, "controls_overview")
# Read the written table: strata_summary itself is lazy and would rerun the stratified matching.
cfg.export_csv(spark.read.parquet(f"{OUT_DIR}/strata").orderBy("age_band", "gender"), "controls_strata")
cfg.export_csv(runs.orderBy("experiment", "seed"), "controls_runs")
cfg.record(participants=N, baseline_rank1=baseline_score[2], within_stratum_rank1=within_score[2],
    within_stratum_chance=within_score[3], shuffled_rank1=shuffled_score[2],
    split_rank1_min=min(stability_scores), split_rank1_max=max(stability_scores), chance=1 / N)

features.unpersist()
original_days.unpersist()
spark.stop()
