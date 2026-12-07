# Stage 7 - Matching. Compare each probe with every gallery participant using
# Euclidean distance on the 113 standardized features from Stage 6.
# Reads parquet_features; writes one row per probe to parquet_match_results.

from pyspark.sql import functions as F
from pyspark.sql.window import Window

import biosig_run as cfg  # BIOSIG_RUN=sample (default) or full; see biosig_run.py

spark = cfg.spark_session("match", memory=("8g", "24g"), partitions=("32", "200"))

FEATURE_DIR = cfg.out("parquet_features")
SPLIT_DIR   = cfg.out("parquet_split")
OUT_DIR     = cfg.out("parquet_match_results")
cfg.fresh(OUT_DIR)
# Probe partitions for the crossJoin. Each holds ~n_probe/PROBE_PARTITIONS probes x n_gallery pairs,
# which the per-probe ranking sorts within the task (no further shuffle).
PROBE_PARTITIONS = cfg.pick(32, 128)
MATCH_METHOD = "exact_1nn"

features = spark.read.parquet(FEATURE_DIR)

# Use the same ordered feature list as Stage 6. IDs and demographics are not features.
diurnal_cols = [f"diurnal_{i:02d}" for i in range(96)]
activity_cols = (["activity_mean", "activity_std"] +
    [f"activity_p{p}" for p in [10, 25, 50, 75, 90, 95]] + ["activity_daily_total"])
sleep_cols = [f"sleep_{name}_{stat}"
    for name in ["onset", "wake", "duration", "midpoint"]
    for stat in ["mean", "std"]]
feature_cols = diurnal_cols + activity_cols + sleep_cols

# Reject missing values rather than silently changing the distance calculation
invalid = (features.select(F.greatest(*[
    (F.col(c).isNull() | F.isnan(c) | (F.abs(F.col(c)) == float("inf"))).cast("int")
    for c in feature_cols]).alias("invalid"))
    .filter(F.col("invalid") == 1).count())
if invalid:
    raise ValueError(f"Feature rows with missing or nonfinite values: {invalid}")

bad_keys = features.filter((F.col("SEQN").isNull()) | (F.col("role").isNull()) |
    (~F.col("role").isin("gallery", "probe"))).count()
duplicates = (features.groupBy("SEQN", "role").count()
    .filter(F.col("count") != 1).count())
if bad_keys or duplicates:
    raise ValueError("Expected unique participant IDs within each gallery/probe role.")

gallery = features.filter(F.col("role") == "gallery")
probe = features.filter(F.col("role") == "probe")
n_gallery = gallery.count()
n_probe = probe.count()
if n_gallery == 0 or n_gallery != n_probe:
    raise ValueError(f"Expected equal, nonzero rows per role; found {n_gallery} gallery and {n_probe} probe.")
missing_ids = probe.select("SEQN").join(gallery.select("SEQN"), on=["SEQN"], how="left_anti").count()
if missing_ids:
    raise ValueError("Some probe participants have no true gallery entry.")



# The feature table no longer contains days. Read only split keys to audit overlap.
# Matching a probe to the same SEQN is the goal; sharing an input day would be leakage.
days = spark.read.parquet(SPLIT_DIR).select("SEQN", "PAXDAYM", "role").distinct()
shared_days = (days.filter(F.col("role") == "probe").select("SEQN", "PAXDAYM")
    .join(days.filter(F.col("role") == "gallery").select("SEQN", "PAXDAYM"),
          on=["SEQN", "PAXDAYM"], how="inner").count())
if shared_days:
    raise ValueError(f"Days shared between gallery and probe: {shared_days}")

# Give each side distinct column names before crossing them
# Broadcast the small sample gallery; the full population must be assessed separately.
g = gallery.select(F.col("SEQN").alias("gallery_SEQN"),
    F.col("role").alias("gallery_role"),
    *[F.col(c).alias("g_" + c) for c in feature_cols])
p = (probe.select(F.col("SEQN").alias("probe_SEQN"),
    *[F.col(c).alias("p_" + c) for c in feature_cols])
    .repartition(PROBE_PARTITIONS, "probe_SEQN").cache())

# Check task balance before the crossJoin. Each probe has n_gallery candidates.
partition_counts = (p.select(F.spark_partition_id().alias("partition"))
    .groupBy("partition").count())
partition_stats = partition_counts.agg(
    F.count("partition").alias("nonempty_partitions"),
    F.min("count").alias("min_probes"),
    F.avg("count").alias("mean_probes"),
    F.max("count").alias("max_probes")).first()
print("Computing probe/gallery distances:", n_probe * n_gallery, flush=True)

# Sum squared differences using Spark column expressions, with no Python UDF.
# Combine pairs of terms to keep the expression shallow across 113 columns.
terms = [(F.col("p_" + c) - F.col("g_" + c)) ** 2 for c in feature_cols]
while len(terms) > 1:
    terms = [terms[i] + terms[i + 1] if i + 1 < len(terms) else terms[i]
             for i in range(0, len(terms), 2)]

pairs = (p.crossJoin(F.broadcast(g))
    .select("probe_SEQN", "gallery_SEQN", "gallery_role",
            F.sqrt(terms[0]).alias("distance")))

# Rank every candidate. Equal distances are broken by gallery ID, never by correctness.
nearest = Window.partitionBy("probe_SEQN").orderBy("distance", "gallery_SEQN")
ranked = pairs.withColumn("candidate_rank", F.row_number().over(nearest))

# rank is the position of the TRUE person's gallery entry, not the winner's rank
# (the winner is always first). This also lets us compute rank-5 accuracy.
results = (ranked.groupBy("probe_SEQN").agg(
    F.max(F.when(F.col("candidate_rank") == 1, F.col("gallery_SEQN"))).alias("matched_SEQN"),
    F.max(F.when(F.col("candidate_rank") == 1, F.col("gallery_role"))).alias("matched_role"),
    F.max(F.when(F.col("gallery_SEQN") == F.col("probe_SEQN"), F.col("candidate_rank"))).alias("rank"),
    F.max(F.when(F.col("candidate_rank") == 1, F.col("distance"))).alias("d1"),
    F.max(F.when(F.col("candidate_rank") == 2, F.col("distance"))).alias("d2"),
    F.count("gallery_SEQN").alias("n_candidates"))
    .withColumnRenamed("probe_SEQN", "SEQN")
    .withColumn("correct", F.col("matched_SEQN") == F.col("SEQN"))
    .withColumn("rank5_correct", F.col("rank") <= 5)
    # If both nearest distances are zero, 0/0 is undefined; report it separately.
    .withColumn("confidence_ratio", F.when(F.col("d2") > 0, F.col("d1") / F.col("d2")))
    .withColumn("nearest_tie", F.col("d1") == F.col("d2"))
    .cache())


 
n_results = results.count()
bad_results = results.filter(
    (F.col("matched_role").isNull()) | (F.col("matched_role") != "gallery") |
    (F.col("n_candidates") != n_gallery) | (F.col("rank").isNull()) |
    (~F.col("rank").between(1, n_gallery)) | (F.col("d1").isNull()) |
    (F.col("d2").isNull()) | (F.col("d1") < 0) | (F.col("d1") > F.col("d2")) |
    F.isnan("d1") | F.isnan("d2") | (F.col("d2") == float("inf")) |
    (F.col("correct") != (F.col("rank") == 1))).count()
if n_results != n_probe or bad_results:
    raise ValueError("Matching validation failed: missing probes, candidates, roles or invalid distances.")

metrics = results.agg(
    F.avg(F.col("correct").cast("double")).alias("rank1"),
    F.avg(F.col("rank5_correct").cast("double")).alias("rank5"),
    F.sum(F.col("correct").cast("int")).alias("n_correct"),
    F.sum(F.col("rank5_correct").cast("int")).alias("n_rank5"),
    F.sum(F.col("nearest_tie").cast("int")).alias("n_ties"),
    F.sum(F.col("confidence_ratio").isNull().cast("int")).alias("n_undefined")).first()

# Save the requested fields plus the ratio, top-5 result and tie information
(results.select("SEQN", "matched_SEQN", "correct", "rank", "d1", "d2",
    "confidence_ratio", "rank5_correct", "nearest_tie", "matched_role")
    .write.mode("errorifexists").parquet(OUT_DIR))
print("Wrote match results.")

print(f"Probes evaluated (should be {n_probe}):", n_results)
print("Gallery participants:", n_gallery)
print("Features used:", len(feature_cols))
print("Rank-1 accuracy: {:.4%} ({}/{}) | chance: {:.4%}".format(
    metrics["rank1"], metrics["n_correct"], n_results, 1 / n_gallery))
print("Rank-5 accuracy: {:.4%} ({}/{}) | chance: {:.4%}".format(
    metrics["rank5"], metrics["n_rank5"], n_results, 5 / n_gallery))
print("Days shared between gallery and probe (should be 0):", shared_days)
print("All matched entries came from role=gallery:", bad_results == 0)
print("Candidates per probe:", n_gallery)
print("Nonempty crossJoin input partitions:", partition_stats["nonempty_partitions"])
print("Probes per input partition, min / mean / max:", partition_stats["min_probes"],
      partition_stats["mean_probes"], partition_stats["max_probes"])
print("Largest / mean partition size:", partition_stats["max_probes"] / partition_stats["mean_probes"])
print("Probes tied at the nearest distance:", metrics["n_ties"])
print("Undefined ratios because d1 = d2 = 0:", metrics["n_undefined"])
print("Confidence ratio is d1/d2: lower means a larger separation, not a calibrated probability.")
print("This baseline includes the sleep features with the imputation used in Stage 6.")

print("Confidence ratios by correct vs incorrect top match:")
(results.groupBy("correct").agg(
    F.count("SEQN").alias("probes"),
    F.count("confidence_ratio").alias("defined_ratios"),
    F.min("confidence_ratio").alias("min"),
    F.avg("confidence_ratio").alias("mean"),
    F.stddev_samp("confidence_ratio").alias("std"),
    F.percentile_approx("confidence_ratio", [0.10, 0.25, 0.50, 0.75, 0.90], 10000)
        .alias("p10_p25_p50_p75_p90"),
    F.max("confidence_ratio").alias("max"))
    .orderBy("correct").show(truncate=False))

results.select("SEQN", "matched_SEQN", "correct", "rank", "d1", "d2",
    "confidence_ratio").orderBy("SEQN").show(5, truncate=False)

# Report-ready exports: one headline row plus one row per probe
summary = spark.createDataFrame([(float(metrics["rank1"]), float(metrics["rank5"]), 1 / n_gallery,
    5 / n_gallery, n_results, n_gallery, int(metrics["n_correct"]), int(metrics["n_rank5"]),
    int(metrics["n_ties"]), MATCH_METHOD)],
    "rank1_accuracy double, rank5_accuracy double, chance double, rank5_chance double, "
    "n_probes long, n_gallery long, n_correct long, n_rank5_correct long, n_nearest_ties long, method string")
cfg.export_csv(summary, "match_summary")
cfg.export_csv(results.select("SEQN", "matched_SEQN", "correct", "rank", "d1", "d2",
    "confidence_ratio").orderBy("SEQN"), "per_probe_matches")
cfg.record(method=MATCH_METHOD, n_probes=n_results, n_gallery=n_gallery,
    candidate_pairs=n_probe * n_gallery, rank1_accuracy=metrics["rank1"],
    rank5_accuracy=metrics["rank5"], n_correct=metrics["n_correct"], chance=1 / n_gallery,
    probe_partitions=PROBE_PARTITIONS)

results.unpersist()
p.unpersist()
spark.stop()
   