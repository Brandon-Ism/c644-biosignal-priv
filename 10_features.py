# Stage 6  Feature extraction. Turn each participant's gallery and probe
# days into one row of features for matching later.
# Reads parquet_split; writes 113 standardized features plus age, gender and cycle.

from pyspark.sql import functions as F
from pyspark.sql.window import Window

import biosig_run as cfg  # BIOSIG_RUN=sample (default) or full; see biosig_run.py

spark = cfg.spark_session("features", memory=("20g", "44g"), partitions=(None, 600))

SPLIT_DIR  = cfg.out("parquet_split")
OUT_DIR    = cfg.out("parquet_features")
RAW_DIR    = cfg.out("parquet_features_raw")
PARAM_DIR  = cfg.out("parquet_features_parameters")
cfg.fresh(OUT_DIR, RAW_DIR, PARAM_DIR)

split = spark.read.parquet(SPLIT_DIR)
keys = ["SEQN", "role"]

# Keep the demographics for later controls, separate from the matching features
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

# Empty diurnal bins use their own role's population mean, as specified.
# This uses the unlabeled probe cohort. Other missing features use gallery means.
# Only two aggregate rows are collected, not the participant-minute data.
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

# Check the cohort before writing. Demographics must not duplicate feature rows.
# The cohort size comes from the data (2,407 for the sample), not a fixed number.
n_people = raw.select("SEQN").distinct().count()
n_rows = raw.count()
duplicate_keys = raw.groupBy(*keys).count().filter(F.col("count") != 1).count()
role_counts = {r["role"]: r["count"] for r in raw.groupBy("role").count().collect()}
if (n_people == 0 or n_rows != 2 * n_people or duplicate_keys != 0 or
        role_counts != {"gallery": n_people, "probe": n_people}):
    raise ValueError(f"Expected one gallery and one probe row for each of {n_people:,} participants; "
                     f"found {n_rows} rows, roles={role_counts}, duplicate keys={duplicate_keys}.")

null_counts = raw.agg(*[
    F.sum(F.col(c).isNull().cast("int")).alias(c) for c in feature_cols]).first().asDict()
all_null = [c for c in feature_cols if null_counts[c] == n_rows]
if all_null:
    raise ValueError(f"All-null feature columns: {all_null}")

invalid = (features.select(F.greatest(*[
    (F.col(c).isNull() | F.isnan(c) | (F.abs(F.col(c)) == float("inf"))).cast("int")
    for c in feature_cols]).alias("invalid"))
    .filter(F.col("invalid") == 1).count())
if invalid:
    raise ValueError(f"Rows with missing or nonfinite standardized features: {invalid}")

check = (features.filter(F.col("role") == "gallery").agg(*[
    expr for c in feature_cols for expr in [
        F.avg(c).alias(c + "_mean"), F.stddev_samp(c).alias(c + "_std")]
    ]).first().asDict())
max_mean = max(abs(check[c + "_mean"]) for c in feature_cols)
max_std_error = max((abs(check[r[1] + "_std"] - 1)
    for r in parameter_rows if not r[-1]), default=0.0)
if max_mean > 1e-6 or max_std_error > 1e-6:
    raise ValueError("Gallery features failed the standardization check.")

# Keep raw features for inspection and save the exact fills and scaling parameters.
# Later stages must reuse these values, rather than fitting new ones on each query.
# Each path is a new output directory; existing results are not overwritten.
raw.write.mode("errorifexists").parquet(RAW_DIR)
parameters.write.mode("errorifexists").parquet(PARAM_DIR)
features.write.mode("errorifexists").partitionBy("role").parquet(OUT_DIR)
print("Wrote feature data and preprocessing parameters.")

# Verify the written output
out = spark.read.parquet(OUT_DIR)
print("Participants in analysis set:", n_people)
feature_rows = out.count()
print(f"Feature rows (should be {2 * n_people}):", feature_rows)
print("Feature columns (96 diurnal, 9 activity, 8 sleep):", len(feature_cols))
print("All-null feature columns:", len(all_null))
print("Missing feature values imputed:", sum(null_counts.values()))
print("Constant gallery features:", sum(r[-1] for r in parameter_rows))
print("Rows with missing or nonfinite standardized features:", invalid)
print("Largest absolute gallery mean (should be near 0):", max_mean)
print("Largest gallery std error, excluding constants (should be near 0):", max_std_error)
print("Gallery and probe features use the same code path.")
cfg.record(participants=n_people, feature_rows=feature_rows, chance=1 / n_people,
    feature_columns=len(feature_cols), missing_values_imputed=sum(null_counts.values()),
    constant_gallery_features=sum(r[-1] for r in parameter_rows))

print("Observed sleep nights per participant-half:")
(raw.groupBy(F.coalesce("sleep_nights", F.lit(0)).alias("sleep_nights"))
    .count().orderBy("sleep_nights").show())

out.select("SEQN", "role", "diurnal_00", "activity_mean", "sleep_midpoint_std").show(5)

features.unpersist()
filled.unpersist()
raw.unpersist()
spark.stop()