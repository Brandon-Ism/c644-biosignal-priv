# Stage  MLlib. Compare approximate nearest neighbors with exact matching,
# then predict recorded gender using logistic regression and random forest.
# Uses parquet_features for matching and parquet_features_raw for classification.
# Raw features let us fit imputation and scaling on training participants only.

from pathlib import Path
from time import perf_counter

from pyspark.sql import functions as F
from pyspark.sql.window import Window
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, BucketedRandomProjectionLSH, Imputer, StandardScaler
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator, BinaryClassificationEvaluator
from pyspark.ml.functions import vector_to_array

import biosig_run as cfg  # BIOSIG_RUN=sample (default) or full; see biosig_run.py

spark = cfg.spark_session("mllib", memory=("8g", "24g"), partitions=("32", "200"))

DATA_DIR  = cfg.DATA_DIR
FEATURE_DIR = cfg.out("parquet_features")
RAW_DIR   = cfg.out("parquet_features_raw")
MATCH_DIR = cfg.out("parquet_match_results")
OUT_DIR   = cfg.out("parquet_mllib")
CSV_DIR   = cfg.out("csv_mllib")
MODEL_DIR = cfg.out("mllib_models")
SEED = 42
PROBE_PARTITIONS = cfg.pick(32, 128)
cfg.fresh(OUT_DIR, CSV_DIR, MODEL_DIR)

for directory in [OUT_DIR, CSV_DIR, MODEL_DIR]:
    if Path(directory.removeprefix("file://")).exists():
        raise FileExistsError(f"Output exists: {directory}. Choose new output directory names.")

diurnal_cols = [f"diurnal_{i:02d}" for i in range(96)]
activity_cols = (["activity_mean", "activity_std"] +
    [f"activity_p{p}" for p in [10, 25, 50, 75, 90, 95]] + ["activity_daily_total"])
sleep_cols = [f"sleep_{name}_{stat}"
    for name in ["onset", "wake", "duration", "midpoint"]
    for stat in ["mean", "std"]]
feature_cols = diurnal_cols + activity_cols + sleep_cols


def write_summary(df, name):
    df.write.mode("errorifexists").parquet(f"{OUT_DIR}/{name}")
    df.coalesce(1).write.mode("errorifexists").option("header", True).csv(f"{CSV_DIR}/{name}")


def classification_metrics(predictions):
    # Weighted metrics include both classes, weighted by their test-set support.
    evaluator = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction")
    values = [evaluator.evaluate(predictions, {evaluator.metricName: name})
        for name in ["accuracy", "weightedPrecision", "weightedRecall", "f1"]]
    auc = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="score",
        metricName="areaUnderROC", numBins=0).evaluate(predictions)
    return (*values, auc)


# Part 1: approximate nearest neighbors on the original standardized features
features = spark.read.parquet(FEATURE_DIR)
role_counts = {r["role"]: r["count"] for r in features.groupBy("role").count().collect()}
# Cohort size comes from the Stage 6 output (2,407 for the sample).
N = features.select("SEQN").distinct().count()
duplicates = features.groupBy("SEQN", "role").count().filter(F.col("count") != 1).count()
invalid = features.select(F.greatest(*[
    (F.col(c).isNull() | F.isnan(c) | (F.abs(F.col(c)) == float("inf"))).cast("int")
    for c in feature_cols]).alias("invalid")).filter(F.col("invalid") == 1).count()
if N == 0 or role_counts != {"gallery": N, "probe": N} or duplicates or invalid:
    raise ValueError(f"Expected {N} valid feature rows per role, with no duplicates or missing values.")
if features.filter(F.col("SEQN").isNull()).count():
    raise ValueError("Missing participant IDs.")

assembler = VectorAssembler(inputCols=feature_cols, outputCol="features", handleInvalid="error")
assembled = assembler.transform(features).cache()
assembled.count()
gallery = assembled.filter(F.col("role") == "gallery")
probe = assembled.filter(F.col("role") == "probe")
n_gallery, n_probe = N, N
if probe.select("SEQN").join(gallery.select("SEQN"), on=["SEQN"], how="left_anti").count():
    raise ValueError("Probe and gallery participant IDs differ.")

# Cache vector inputs before timing so neither method includes reading Parquet.
gallery_vectors = gallery.select("SEQN", "features").cache()
probe_vectors = probe.select("SEQN", "features").cache()
gallery_vectors.count()
probe_vectors.count()

# LSH hash collisions are the only candidate filter: there is no distance cutoff
# that could exclude all candidates for distant probes.

print("Part 1: timing exact nearest-neighbor matching...", flush=True)
start = perf_counter()
p = probe.select(F.col("SEQN").alias("probe_SEQN"),
    *[F.col(c).alias("p_" + c) for c in feature_cols])
g = gallery.select(F.col("SEQN").alias("gallery_SEQN"),
    *[F.col(c).alias("g_" + c) for c in feature_cols])
terms = [(F.col("p_" + c) - F.col("g_" + c)) ** 2 for c in feature_cols]
while len(terms) > 1:
    terms = [terms[i] + terms[i + 1] if i + 1 < len(terms) else terms[i]
             for i in range(0, len(terms), 2)]
exact_pairs = p.repartition(PROBE_PARTITIONS, "probe_SEQN").crossJoin(F.broadcast(g)).select(
    "probe_SEQN", "gallery_SEQN", F.sqrt(terms[0]).alias("distance"))
# Only rank-1 is timed, using the same distance and ID tie break as Stage 7.
exact = (exact_pairs.groupBy("probe_SEQN").agg(
    F.min(F.struct("distance", "gallery_SEQN")).alias("best"))
    .select(F.col("probe_SEQN").alias("SEQN"),
        F.col("best.gallery_SEQN").alias("matched_SEQN"), F.col("best.distance").alias("d1"))
    .withColumn("correct", F.col("SEQN") == F.col("matched_SEQN"))
    .cache())
if exact.count() != n_probe:
    raise ValueError("Exact matching did not return one result per probe.")
exact_seconds = perf_counter() - start

stage7 = spark.read.parquet(MATCH_DIR)
if stage7.count() != n_probe or stage7.select("SEQN").distinct().count() != n_probe:
    raise ValueError(f"Stage 7 results must contain {n_probe} unique probes.")
comparison = exact.select("SEQN", F.col("matched_SEQN").alias("replayed_match")).join(
    stage7.select("SEQN", "matched_SEQN"), on=["SEQN"], how="left")
disagreements = comparison.filter((F.col("matched_SEQN").isNull()) |
    (F.col("replayed_match") != F.col("matched_SEQN"))).count()
if disagreements:
    raise ValueError("Exact replay differs from Stage 7; check that the input versions match.")
exact_correct = exact.filter(F.col("correct")).count()
match_rows = [("exact_1nn", None, None, n_probe, n_probe, exact_correct,
    exact_correct / n_probe, 1.0, 1.0, n_probe * n_gallery, float(n_gallery),
    0.0, exact_seconds, exact_seconds, 1.0)]
exact.write.mode("errorifexists").parquet(f"{OUT_DIR}/exact_matches")

# Two settings fixed in advance, not selected using probe correctness.
# More/larger buckets may recover more neighbors but can increase work substantially.
lsh_settings = [(0.5, 3), (1.0, 5)]
for bucket_length, hash_tables in lsh_settings:
    name = f"lsh_b{str(bucket_length).replace('.', '_')}_t{hash_tables}"
    print(f"Fitting and querying {name}...", flush=True)
    start = perf_counter()
    estimator = BucketedRandomProjectionLSH(inputCol="features", outputCol="hashes",
        bucketLength=bucket_length, numHashTables=hash_tables, seed=SEED)
    model = estimator.fit(gallery_vectors)

    # After hashing, keep only (ID, hash table, bucket). approxSimilarityJoin carries both
    # full feature vectors through its join and de-duplication; at full scale (~11.7k x 11.7k
    # pairs) that spilled more scratch than the disk holds. The candidate rule is unchanged:
    # a probe/gallery pair is a candidate if it shares a bucket in at least one hash table.
    def buckets(vectors, id_name):
        return (model.transform(vectors)
            .select(F.col("SEQN").alias(id_name), F.posexplode("hashes").alias("hash_table", "hash"))
            .select(id_name, "hash_table", vector_to_array("hash")[0].alias("bucket")))

    gallery_hashes = buckets(gallery_vectors, "gallery_SEQN").cache()
    probe_hashes = (buckets(probe_vectors, "probe_SEQN")
        .repartition(PROBE_PARTITIONS, "probe_SEQN").cache())
    gallery_hashes.count()
    probe_hashes.count()
    index_seconds = perf_counter() - start

    query_start = perf_counter()
    # Broadcasting the small gallery tables keeps pairs partitioned by probe, so the
    # de-duplication and per-probe minimum need no shuffle. Distances use the same
    # expression as the exact search above (and Stage 7).
    candidates = (probe_hashes.join(F.broadcast(gallery_hashes), on=["hash_table", "bucket"])
        .select("probe_SEQN", "gallery_SEQN").distinct()
        .join(F.broadcast(p), on=["probe_SEQN"])
        .join(F.broadcast(g), on=["gallery_SEQN"])
        .select("probe_SEQN", "gallery_SEQN", F.sqrt(terms[0]).alias("distance"))
        .cache())
    n_candidates = candidates.count()
    best = (candidates.groupBy("probe_SEQN").agg(
        F.min(F.struct("distance", "gallery_SEQN")).alias("best"),
        F.count("gallery_SEQN").alias("n_candidates"))
        .select(F.col("probe_SEQN").alias("SEQN"),
            F.col("best.gallery_SEQN").alias("matched_SEQN"),
            F.col("best.distance").alias("d1"), "n_candidates"))
    # Keep uncovered probes in the denominator. No hidden exact-search fallback.
    results = (probe_vectors.select("SEQN").join(best, on=["SEQN"], how="left")
        .fillna({"n_candidates": 0})
        .withColumn("covered", F.col("matched_SEQN").isNotNull())
        .withColumn("correct", F.coalesce(F.col("SEQN") == F.col("matched_SEQN"), F.lit(False)))
        .cache())
    if results.count() != n_probe:
        raise ValueError("LSH results must retain every probe, including uncovered probes.")
    query_seconds = perf_counter() - query_start
    total_seconds = perf_counter() - start

    evaluated = results.join(exact.select("SEQN", F.col("matched_SEQN").alias("exact_match")), on=["SEQN"])
    stats = evaluated.agg(F.sum(F.col("covered").cast("int")).alias("covered"),
        F.sum(F.col("correct").cast("int")).alias("correct"),
        F.sum(F.coalesce(F.col("matched_SEQN") == F.col("exact_match"), F.lit(False)).cast("int"))
            .alias("agreement")).first()
    match_rows.append((name, bucket_length, hash_tables, n_probe, stats["covered"], stats["correct"],
        stats["correct"] / n_probe, stats["covered"] / n_probe, stats["agreement"] / n_probe,
        n_candidates, n_candidates / n_probe, index_seconds, query_seconds, total_seconds,
        exact_seconds / total_seconds))
    results.write.mode("errorifexists").parquet(f"{OUT_DIR}/{name}_matches")
    model.write().save(f"{MODEL_DIR}/{name}")
    print("Rank-1: {:.4%}; candidate coverage: {:.2%}; total seconds: {:.2f}".format(
        stats["correct"] / n_probe, stats["covered"] / n_probe, total_seconds))
    candidates.unpersist()
    results.unpersist()
    gallery_hashes.unpersist()
    probe_hashes.unpersist()

match_metrics = spark.createDataFrame(match_rows,
    "model string, bucket_length double, hash_tables int, n_probes long, covered_probes long, "
    "n_correct long, rank1_accuracy double, coverage double, exact_neighbor_agreement double, "
    "candidate_pairs long, mean_candidates double, index_seconds double, query_seconds double, "
    "total_seconds double, speedup_vs_exact double")
write_summary(match_metrics, "matching_metrics")
print("Matching metrics (accuracy, coverage and agreement are fractions):")
match_metrics.select("model", "rank1_accuracy", "coverage", "exact_neighbor_agreement",
    "mean_candidates", "total_seconds", "speedup_vs_exact").show(truncate=False)
print("Chance rank-1 accuracy:", 1 / n_gallery)
print("Exact replay disagreement with Stage 7 (should be 0):", disagreements)
print("Times include result materialization and exclude source reads and output writes.")
print("LSH total includes fitting, hashing both sides and querying. These are single-run local timings.")
print("LSH is not guaranteed to be faster on this sample; candidate counts are unique retained pairs.")

exact.unpersist()
gallery_vectors.unpersist()
probe_vectors.unpersist()
assembled.unpersist()

# Part 2: predict the recorded gender label using one gallery-half row per person.
# Do not use the globally imputed/scaled table for this supervised split: it includes
# held-out participants in preprocessing. Stage 6 raw features preserve the nulls.
print("Part 2: preparing participant-disjoint gender classification...", flush=True)
raw = spark.read.parquet(RAW_DIR).filter(F.col("role") == "gallery")
if raw.count() != N or raw.select("SEQN").distinct().count() != N:
    raise ValueError(f"Expected one raw gallery feature row for each of {N} participants.")
if raw.filter((F.col("SEQN").isNull()) | (F.col("gender").isNull()) |
    (~F.col("gender").isin("Female", "Male"))).count():
    raise ValueError("Missing IDs or unexpected gender labels in raw features.")
if raw.select("SEQN", "gender").join(
    features.filter(F.col("role") == "gallery").select("SEQN", "gender"),
    on=["SEQN", "gender"], how="left_anti").count():
    raise ValueError("Raw and standardized tables have different participants or gender labels.")
nonfinite = raw.select(F.greatest(*[
    F.coalesce(F.isnan(c) | (F.abs(F.col(c)) == float("inf")), F.lit(False)).cast("int")
    for c in feature_cols]).alias("invalid")).filter(F.col("invalid") == 1).count()
if nonfinite:
    raise ValueError("Raw features contain NaN or infinity; expected null for missing values.")

# Female=0, Male=1. Gender is the target only; age, cycle and SEQN are excluded.
labeled = raw.select("SEQN", "gender", *feature_cols).withColumn("label",
    F.when(F.col("gender") == "Male", 1.0).otherwise(0.0))
# Stratify the 80/20 split by label and hash participant IDs for reproducibility.
# This balances representation without using any feature values or model results.
order = Window.partitionBy("label").orderBy(F.xxhash64("SEQN", F.lit(SEED)), "SEQN")
per_label = Window.partitionBy("label")
assigned = (labeled.withColumn("position", F.row_number().over(order))
    .withColumn("class_size", F.count("SEQN").over(per_label))
    .withColumn("split", F.when(F.col("position") <= F.floor(0.8 * F.col("class_size")), "train")
        .otherwise("test"))
    .drop("position", "class_size").cache())
train = assigned.filter(F.col("split") == "train")
test = assigned.filter(F.col("split") == "test")
n_train, n_test = train.count(), test.count()
overlap = train.select("SEQN").join(test.select("SEQN"), on=["SEQN"], how="inner").count()
if overlap or n_train + n_test != N:
    raise ValueError("Invalid participant split or overlapping train/test IDs.")
if train.select("label").distinct().count() != 2 or test.select("label").distinct().count() != 2:
    raise ValueError("Both gender classes must be present in train and test for ROC AUC.")
train_counts = train.agg(*[F.count(c).alias(c) for c in feature_cols]).first().asDict()
all_null = [c for c in feature_cols if train_counts[c] == 0]
if all_null:
    raise ValueError(f"Training features have no observed values: {all_null}")

# Fit imputation and scaling once, exclusively on training participants.
imputed_cols = ["imputed_" + c for c in feature_cols]
preprocessing = Pipeline(stages=[
    Imputer(strategy="mean", inputCols=feature_cols, outputCols=imputed_cols),
    VectorAssembler(inputCols=imputed_cols, outputCol="unscaled_features", handleInvalid="error"),
    StandardScaler(inputCol="unscaled_features", outputCol="features", withMean=True, withStd=True)])
preprocess_start = perf_counter()
preprocess_model = preprocessing.fit(train)
train_vectors = preprocess_model.transform(train).select("SEQN", "label", "features").cache()
test_vectors = preprocess_model.transform(test).select("SEQN", "label", "features").cache()
train_vectors.count()
test_vectors.count()
preprocess_seconds = perf_counter() - preprocess_start
preprocess_model.write().save(f"{MODEL_DIR}/gender_preprocessing")
write_summary(assigned.select("SEQN", "gender", "label", "split"), "gender_split")

# The constant baseline predicts the majority class in TRAIN, not the test majority.
majority = train.groupBy("label").count().orderBy(F.desc("count"), "label").first()
positive_rate = train.agg(F.avg("label")).first()[0]
majority_predictions = (test_vectors.select("SEQN", "label")
    .withColumn("prediction", F.lit(float(majority["label"])))
    .withColumn("score", F.lit(float(positive_rate))).cache())
majority_predictions.count()
metric_rows = [("training_majority", n_train, n_test, *classification_metrics(majority_predictions), 0.0, 0.0)]
prediction_tables = [majority_predictions.withColumn("model", F.lit("training_majority"))]
cached_predictions = [majority_predictions]

# Fixed parameters; the held-out test set is not used to tune or select a model.
classifiers = [
    ("logistic_regression", LogisticRegression(featuresCol="features", labelCol="label",
        maxIter=100, regParam=0.1, elasticNetParam=0.0, standardization=False)),
    ("random_forest", RandomForestClassifier(featuresCol="features", labelCol="label",
        numTrees=100, maxDepth=8, featureSubsetStrategy="sqrt", seed=SEED))]

for name, classifier in classifiers:
    print(f"Training {name}...", flush=True)
    start = perf_counter()
    model = classifier.fit(train_vectors)
    fit_seconds = perf_counter() - start
    predict_start = perf_counter()
    predictions = (model.transform(test_vectors)
        .select("SEQN", "label", "prediction", vector_to_array("probability")[1].alias("score"))
        .cache())
    if predictions.count() != n_test:
        raise ValueError("The classifier did not return one prediction per held-out participant.")
    predict_seconds = perf_counter() - predict_start
    metric_rows.append((name, n_train, n_test, *classification_metrics(predictions), fit_seconds, predict_seconds))
    prediction_tables.append(predictions.withColumn("model", F.lit(name)))
    cached_predictions.append(predictions)
    model.write().save(f"{MODEL_DIR}/{name}")

classification_table = spark.createDataFrame(metric_rows,
    "model string, train_participants long, test_participants long, accuracy double, "
    "precision_weighted double, recall_weighted double, f1_weighted double, auc double, "
    "fit_seconds double, predict_seconds double")
all_predictions = prediction_tables[0]
for other in prediction_tables[1:]:
    all_predictions = all_predictions.unionByName(other)
confusion = (all_predictions.groupBy("model", "label", "prediction").count()
    .withColumnRenamed("count", "n_participants"))
write_summary(classification_table, "gender_metrics")
write_summary(all_predictions, "gender_predictions")
write_summary(confusion, "gender_confusion")

print("Gender prediction metrics on held-out participants:")
classification_table.select("model", "accuracy", "precision_weighted", "recall_weighted",
    "f1_weighted", "auc").show(truncate=False)
print("Gender labels: Female=0, Male=1; ROC AUC uses the score for label 1.")
print("Precision, recall and F1 are weighted by test-class support; weighted recall equals accuracy here.")
print("Training participants:", n_train)
print("Test participants:", n_test)
print("Participant overlap (should be 0):", overlap)
print("Training-majority label:", "Male" if majority["label"] == 1.0 else "Female")
print("Training-majority class rate:", majority["count"] / n_train)
print("The baseline table reports that fixed majority predictor's accuracy on the test set.")
print("Preprocessing fitted on training participants only; seconds:", preprocess_seconds)
print("Features used:", len(feature_cols), "(no SEQN, age, cycle or gender among predictors)")
print("One gallery-half vector per participant; probe halves are not used for classification.")
print("All models retain the sleep features and their missing-data limitation.")
assigned.groupBy("split", "gender").count().orderBy("split", "gender").show()
print("Confusion matrices (only observed cells shown):")
confusion.orderBy("model", "label", "prediction").show(20, truncate=False)
print("Wrote metrics and predictions:", OUT_DIR, "and", CSV_DIR)
print("Wrote fitted MLlib models:", MODEL_DIR)

# Surface the headline tables as single named CSV files for the report.
# Read back the written tables so lazy plans are not recomputed.
cfg.export_csv(spark.read.parquet(f"{OUT_DIR}/gender_metrics"), "mllib_gender_metrics")
cfg.export_csv(spark.read.parquet(f"{OUT_DIR}/matching_metrics"), "mllib_matching_metrics")
cfg.export_csv(spark.read.parquet(f"{OUT_DIR}/gender_confusion").orderBy("model", "label", "prediction"),
    "mllib_gender_confusion")
gender = {r[0]: r for r in metric_rows}
cfg.record(participants=N, n_train=n_train, n_test=n_test, exact_seconds=exact_seconds,
    gender_metrics={name: dict(zip(["accuracy", "precision_weighted", "recall_weighted",
        "f1_weighted", "auc"], row[3:8])) for name, row in gender.items()},
    matching_metrics={r[0]: {"rank1_accuracy": r[6], "coverage": r[7],
        "exact_neighbor_agreement": r[8], "total_seconds": r[13]} for r in match_rows})

for table in cached_predictions:
    table.unpersist()
train_vectors.unpersist()
test_vectors.unpersist()
assigned.unpersist()
spark.stop()
