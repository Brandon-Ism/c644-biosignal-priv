# Stage Structured Streaming. Simulate an adversary receiving de-identified
# activity summaries and matching each arrival against a fixed gallery.
# This replays precomputed three-day feature vectors, not live minute extraction.
# SEQN is retained only for scoring; it is never part of the distance calculation.

# The script prepares JSON files, drip-feeds them, drains the stream, then validates.

import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import uuid

from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, IntegerType, StringType, DoubleType
from pyspark.sql.window import Window

import biosig_run as cfg  # BIOSIG_RUN=sample (default) or full; see biosig_run.py

spark = cfg.spark_session("streaming", memory=("20g", "24g"), partitions=("8", "16"))

FEATURE_DIR = cfg.out("parquet_features")
MATCH_DIR = cfg.out("parquet_match_results")
RUN_DIR = cfg.local(cfg.out("stream_demo"))
# --fresh / BIOSIG_FRESH=1 on a suffixed run discards the old stream state and checkpoint.
# Without it, rerunning resumes from the checkpoint as before.
cfg.fresh(RUN_DIR.as_uri())
PENDING_DIR = RUN_DIR / "pending"
LANDING_DIR = RUN_DIR / "landing"
OUT_DIR = RUN_DIR / "match_results"
CHECKPOINT_DIR = RUN_DIR / "checkpoint"
TEMP_DIR = RUN_DIR / "commit_tmp"
SUMMARY_DIR = RUN_DIR / "summaries"
# The full cohort (~5x the sample) uses larger micro-batches to keep the batch count manageable.
FILES_PER_TRIGGER = cfg.pick(25, 100)
FILES_PER_DROP = cfg.pick(25, 100)
DROP_INTERVAL_SECONDS = 2
TRIGGER_INTERVAL = "2 seconds"

# A local lock prevents two drivers from feeding or committing the same run.
RUN_DIR.mkdir(parents=True, exist_ok=True)
run_lock = (RUN_DIR / "run.lock").open("a")
try:
    fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    raise RuntimeError("Another process is already using this stream_demo directory.")

diurnal_cols = [f"diurnal_{i:02d}" for i in range(96)]
activity_cols = (["activity_mean", "activity_std"] +
    [f"activity_p{p}" for p in [10, 25, 50, 75, 90, 95]] + ["activity_daily_total"])
sleep_cols = [f"sleep_{name}_{stat}"
    for name in ["onset", "wake", "duration", "midpoint"]
    for stat in ["mean", "std"]]
feature_cols = diurnal_cols + activity_cols + sleep_cols

features = spark.read.parquet(FEATURE_DIR).select("SEQN", "role", *feature_cols).cache()
counts = {r["role"]: r["count"] for r in features.groupBy("role").count().collect()}
# Cohort size comes from the Stage 6 output (2,407 for the sample).
N = features.select("SEQN").distinct().count()
duplicates = features.groupBy("SEQN", "role").count().filter(F.col("count") != 1).count()
invalid = features.select(F.greatest(*[
    (F.col(c).isNull() | F.isnan(c) | (F.abs(F.col(c)) == float("inf"))).cast("int")
    for c in feature_cols]).alias("invalid")).filter(F.col("invalid") == 1).count()
if N == 0 or counts != {"gallery": N, "probe": N} or duplicates or invalid:
    raise ValueError(f"Expected {N} finite feature rows per role, without duplicate keys.")
if features.filter(F.col("SEQN").isNull()).count():
    raise ValueError("Missing participant IDs.")
probe = features.filter(F.col("role") == "probe")
gallery = (features.filter(F.col("role") == "gallery").select(
    F.col("SEQN").alias("gallery_SEQN"),
    *[F.col(c).alias("g_" + c) for c in feature_cols]).cache())
gallery.count()
if probe.select("SEQN").join(gallery.select(F.col("gallery_SEQN").alias("SEQN")),
    on=["SEQN"], how="left_anti").count():
    raise ValueError("Probe and gallery participant sets differ.")

baseline = spark.read.parquet(MATCH_DIR).select("SEQN", "matched_SEQN", "correct", "d1", "d2").cache()
if baseline.count() != N or baseline.select("SEQN").distinct().count() != N:
    raise ValueError(f"Expected {N} unique Stage 7 results.")
if probe.select("SEQN").join(baseline.select("SEQN"), on=["SEQN"], how="left_anti").count():
    raise ValueError("Stage 7 and streaming participant sets differ.")

# Record the input identity so a restart cannot mix changed features with old results.
# These are small, validated feature/result tables. Iterate one row at a time;
# no participant-minute table is collected on the driver.
digest = hashlib.sha256()
for table, order in [(features, ["SEQN", "role"]), (baseline, ["SEQN"])]:
    for row_json in table.orderBy(*order).toJSON().toLocalIterator():
        digest.update(row_json.encode("utf-8") + b"\n")
manifest = {"input_sha256": digest.hexdigest(), "participants": N,
    "feature_columns": feature_cols, "matching_version": "euclidean_113_id_tiebreak_v1"}
manifest_path = RUN_DIR / "manifest.json"
if manifest_path.exists():
    if json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("Inputs changed. Use a new RUN_DIR instead of reusing this checkpoint.")
else:
    if any(path.exists() and any(path.iterdir()) for path in
           [PENDING_DIR, LANDING_DIR, OUT_DIR, CHECKPOINT_DIR]):
        raise ValueError("Existing stream state has no manifest. Use a new RUN_DIR.")
    temporary = RUN_DIR / "manifest.tmp"
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    os.replace(temporary, manifest_path)

if OUT_DIR.exists() and any(OUT_DIR.glob("batch_*")) and not (CHECKPOINT_DIR / "metadata").exists():
    raise ValueError("Results exist but checkpoint metadata is missing. Keep the run directories together.")
for directory in [PENDING_DIR, LANDING_DIR, OUT_DIR, TEMP_DIR, SUMMARY_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# One JSON file per probe, prepared outside the watched landing directory.
# Completed source files stay in landing permanently, including after a restart.
expected_names = set()
for row in probe.orderBy("SEQN").toLocalIterator():
    filename = f"probe_{row['SEQN']}.json"
    expected_names.add(filename)
    content = json.dumps(row.asDict(), allow_nan=False, separators=(",", ":")) + "\n"
    pending_path, landed_path = PENDING_DIR / filename, LANDING_DIR / filename
    if pending_path.exists() and landed_path.exists():
        raise ValueError(f"Probe file appears in both pending and landing: {filename}")
    existing = landed_path if landed_path.exists() else pending_path
    if existing.exists():
        if existing.read_text() != content:
            raise ValueError(f"Existing source file changed: {filename}")
    else:
        if (CHECKPOINT_DIR / "metadata").exists():
            raise ValueError(f"Source file missing from an existing checkpointed run: {filename}")
        temporary = PENDING_DIR / (filename + ".tmp")
        temporary.write_text(content)
        os.replace(temporary, pending_path)
for directory in [PENDING_DIR, LANDING_DIR]:
    if {p.name for p in directory.glob("*.json")} - expected_names:
        raise ValueError(f"Unexpected JSON source files in {directory}")

# Supply the schema explicitly; streaming JSON schema inference is not used.
source_schema = StructType([
    StructField("SEQN", IntegerType(), False), StructField("role", StringType(), False),
    *[StructField(c, DoubleType(), False) for c in feature_cols]])


def match_batch(batch, batch_id):
    final_path = OUT_DIR / f"batch_{batch_id:08d}"
    # foreachBatch can replay a batch after a failure. Its ID identifies one commit.
    # A completed directory was published atomically, so retrying it is a no-op.
    if final_path.exists():
        if not (final_path / "_SUCCESS").exists():
            raise RuntimeError(f"Incomplete published batch: {final_path}")
        print(f"Batch {batch_id}: output already committed; retry skipped.", flush=True)
        return

    batch = batch.cache()
    results = None
    temporary_path = TEMP_DIR / f"batch_{batch_id:08d}_{uuid.uuid4().hex}"
    try:
        n_rows = batch.count()
        if n_rows == 0:
            return
        if batch.filter((F.col("role").isNull()) | (F.col("role") != "probe") |
                        (F.col("SEQN").isNull())).count():
            raise ValueError("The stream accepts probe records with participant IDs only.")
        if batch.select("SEQN").distinct().count() != n_rows:
            raise ValueError("Duplicate probe IDs within a micro-batch.")
        bad_values = batch.select(F.greatest(*[
            (F.col(c).isNull() | F.isnan(c) | (F.abs(F.col(c)) == float("inf"))).cast("int")
            for c in feature_cols]).alias("invalid")).filter(F.col("invalid") == 1).count()
        if bad_values:
            raise ValueError("Incoming probe features are missing or nonfinite.")

        p = batch.select(F.col("SEQN").alias("probe_SEQN"),
            *[F.col(c).alias("p_" + c) for c in feature_cols])
        terms = [(F.col("p_" + c) - F.col("g_" + c)) ** 2 for c in feature_cols]
        while len(terms) > 1:
            terms = [terms[i] + terms[i + 1] if i + 1 < len(terms) else terms[i]
                     for i in range(0, len(terms), 2)]
        distances = p.crossJoin(F.broadcast(gallery)).select(
            "probe_SEQN", "gallery_SEQN", F.sqrt(terms[0]).alias("distance"))
        nearest = Window.partitionBy("probe_SEQN").orderBy("distance", "gallery_SEQN")
        top_two = (distances.withColumn("candidate_rank", F.row_number().over(nearest))
            .filter(F.col("candidate_rank") <= 2))
        results = (top_two.groupBy("probe_SEQN").agg(
            F.max(F.when(F.col("candidate_rank") == 1, F.col("gallery_SEQN"))).alias("matched_SEQN"),
            F.max(F.when(F.col("candidate_rank") == 1, F.col("distance"))).alias("d1"),
            F.max(F.when(F.col("candidate_rank") == 2, F.col("distance"))).alias("d2"))
            .withColumnRenamed("probe_SEQN", "SEQN")
            .withColumn("correct", F.col("SEQN") == F.col("matched_SEQN"))
            .withColumn("processing_time", F.current_timestamp())
            .withColumn("batch_id", F.lit(batch_id).cast("long"))
            .cache())
        if results.count() != n_rows:
            raise ValueError("A micro-batch did not produce one match per incoming probe.")

        # Write to a unique temporary directory on the SAME local filesystem.
        # Rename only after Spark finishes. A crash exposes either the complete
        # batch or no batch; a retry cannot append another copy of a committed ID.
        results.coalesce(1).write.mode("errorifexists").parquet(temporary_path.as_uri())
        if not (temporary_path / "_SUCCESS").exists():
            raise RuntimeError("Spark did not finish writing the micro-batch.")
        os.rename(temporary_path, final_path)
        print(f"Batch {batch_id}: committed {n_rows} probe matches.", flush=True)
    finally:
        if results is not None:
            results.unpersist()
        batch.unpersist()
        # Only remove this attempt's own unpublished temporary files.
        if temporary_path.exists():
            shutil.rmtree(temporary_path)


incoming = (spark.readStream.schema(source_schema)
    .option("maxFilesPerTrigger", FILES_PER_TRIGGER)
    .option("pathGlobFilter", "*.json")
    .option("mode", "FAILFAST")
    .json(LANDING_DIR.as_uri()))
print("Starting file-source Structured Streaming.", flush=True)
print("Checkpoint:", CHECKPOINT_DIR, flush=True)
print("At most", FILES_PER_TRIGGER, "probe files per micro-batch.", flush=True)
query = (incoming.writeStream.outputMode("append")
    .foreachBatch(match_batch)
    .option("checkpointLocation", CHECKPOINT_DIR.as_uri())
    .trigger(processingTime=TRIGGER_INTERVAL)
    .queryName("probe_matching")
    .start())

drained = False
try:
    pending_files = sorted(PENDING_DIR.glob("*.json"))
    for offset in range(0, len(pending_files), FILES_PER_DROP):
        if not query.isActive:
            raise RuntimeError(f"Streaming query stopped: {query.exception()}")
        for path in pending_files[offset:offset + FILES_PER_DROP]:
            # Atomic move: Spark sees a complete file, never a partly written one.
            os.rename(path, LANDING_DIR / path.name)
        time.sleep(DROP_INTERVAL_SECONDS)
    print("All probe files have arrived; waiting for remaining micro-batches...", flush=True)
    query.processAllAvailable()
    if query.exception() is not None:
        raise RuntimeError(str(query.exception()))
    drained = True
except KeyboardInterrupt:
    print("Interrupted. Rerun the same command to resume from the checkpoint.", flush=True)
finally:
    query.stop()

if drained:
    # Validate the committed sink, including batches completed in earlier runs.
    output = spark.read.option("recursiveFileLookup", True).parquet(OUT_DIR.as_uri()).cache()
    n_rows = output.count()
    n_probes = output.select("SEQN").distinct().count()
    if n_rows != N or n_probes != N:
        raise ValueError(f"Expected {N} unique output probes; found {n_rows} rows, {n_probes} IDs.")
    comparison = output.alias("stream").join(baseline.alias("batch"), on=["SEQN"], how="left")
    mismatches = comparison.filter((F.col("batch.matched_SEQN").isNull()) |
        (~F.col("stream.matched_SEQN").eqNullSafe(F.col("batch.matched_SEQN"))) |
        (~F.col("stream.correct").eqNullSafe(F.col("batch.correct")))).count()
    errors = comparison.agg(
        F.max(F.abs(F.col("stream.d1") - F.col("batch.d1"))).alias("d1_error"),
        F.max(F.abs(F.col("stream.d2") - F.col("batch.d2"))).alias("d2_error")).first()
    invalid = output.filter((F.col("d1").isNull()) | (F.col("d2").isNull()) |
        F.isnan("d1") | F.isnan("d2") | (F.col("d1") < 0) |
        (F.col("d1") > F.col("d2")) | (F.col("d2") == float("inf"))).count()
    if mismatches or invalid or errors["d1_error"] > 1e-8 or errors["d2_error"] > 1e-8:
        raise ValueError("Streaming matches or distances differ from the Stage 7 baseline.")
    accuracy = output.agg(F.avg(F.col("correct").cast("double"))).first()[0]
    batch_accuracy = baseline.agg(F.avg(F.col("correct").cast("double"))).first()[0]
    per_batch = (output.groupBy("batch_id").agg(F.count("SEQN").alias("probes"),
        F.min("processing_time").alias("processing_time"))
        .orderBy("batch_id"))
    n_batches = per_batch.count()
    if n_batches < 2 or per_batch.filter(F.col("probes") > FILES_PER_TRIGGER).count():
        raise ValueError("Expected multiple bounded micro-batches.")

    # These are rebuildable summaries. Committed match batches are never overwritten.
    per_batch.coalesce(1).write.mode("overwrite").option("header", True).csv(
        (SUMMARY_DIR / "per_batch_csv").as_uri())
    summary = spark.createDataFrame([(n_rows, n_probes, n_batches, accuracy, batch_accuracy,
        mismatches, str(CHECKPOINT_DIR))],
        "output_rows long, unique_probes long, micro_batches long, streaming_rank1 double, "
        "batch_rank1 double, match_disagreements long, checkpoint_path string")
    summary.write.mode("overwrite").parquet((SUMMARY_DIR / "validation").as_uri())
    summary.coalesce(1).write.mode("overwrite").option("header", True).csv(
        (SUMMARY_DIR / "validation_csv").as_uri())
    print(f"Probes processed (should be {N}):", n_probes)
    print("Duplicate output rows (should be 0):", n_rows - n_probes)
    print("Streaming rank-1 accuracy: {:.4%}".format(accuracy))
    print("Batch rank-1 accuracy: {:.4%}".format(batch_accuracy))
    print("Streaming/batch match disagreements (should be 0):", mismatches)
    print("Largest d1/d2 differences:", errors["d1_error"], errors["d2_error"])
    print("Nonempty micro-batches:", n_batches)
    print("Per-batch output counts and processing timestamps:")
    per_batch.show(n_batches, truncate=False)
    print("Checkpoint metadata exists:", (CHECKPOINT_DIR / "metadata").exists())
    print("Checkpoint:", CHECKPOINT_DIR)
    print("Output:", OUT_DIR)
    print("Restart with the same command. Batch IDs prevent duplicate commits.")
    print("Keep landing files, checkpoint, output and manifest together; do not reset one alone.")
    print("This simulates arrivals of precomputed summaries, not live feature extraction.")

    # Report-ready exports
    cfg.export_csv(per_batch, "streaming_per_batch")
    cfg.export_json({"probes_processed": n_probes, "output_rows": n_rows,
        "streaming_rank1": accuracy, "batch_rank1": batch_accuracy,
        "rank1_equal": accuracy == batch_accuracy, "disagreements": mismatches,
        "nonempty_batches": n_batches, "files_per_trigger": FILES_PER_TRIGGER,
        "max_d1_error": errors["d1_error"], "max_d2_error": errors["d2_error"]}, "streaming_summary")
    cfg.record(probes_processed=n_probes, streaming_rank1=accuracy, batch_rank1=batch_accuracy,
        disagreements=mismatches, nonempty_batches=n_batches)
    output.unpersist()

gallery.unpersist()
features.unpersist()
baseline.unpersist()
spark.stop()
fcntl.flock(run_lock, fcntl.LOCK_UN)
run_lock.close()
