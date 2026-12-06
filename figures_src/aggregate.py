"""Reduce full-run Parquet to small tables for plotting (the only Spark step).

parquet_clean_full and parquet_split_full were deleted during the full run to save disk,
so minute-level summaries are rebuilt from the full grids (data/parquet) with exactly the
04_cleanse rules: movement is masked when flag is true or wearstate is 3 or 4; a minute is
valid wake when masked movement is present and wearstate is 1; a day is kept with >= 600
valid wake minutes. The final cohort is the participants in parquet_features_raw_full.

Outputs (figures/cache/): day_summary, participant_hour, weekday_hour, traces (Parquet)
and rf_importances.csv. Rerun with --force to rebuild.
"""
import sys

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from style import CACHE, DATA

OUTPUTS = ["day_summary.parquet", "participant_hour.parquet", "weekday_hour.parquet",
           "traces.parquet", "rf_importances.csv"]


def main():
    if not ("--force" in sys.argv) and all((CACHE / o).exists() for o in OUTPUTS):
        print("aggregate: cache present, skipping (use --force to rebuild)")
        return
    CACHE.mkdir(parents=True, exist_ok=True)
    spark = (SparkSession.builder.appName("figure_aggregates").master("local[*]")
        .config("spark.driver.memory", "24g")
        .config("spark.local.dir", "/home/coder/biosig-priv/spark-tmp/figures")
        .config("spark.sql.shuffle.partitions", "400")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    D = f"file://{DATA}"

    # Same wide join and single reshape as 04_cleanse
    min_cols = [f"min_{i:04d}" for i in range(1, 1441)]
    day_cols = ["SEQN", "PAXDAYM", "PAXDAYWM"]
    wide = None
    for grid, prefix in [("movement", "m"), ("wearstate", "w"), ("flags", "f")]:
        df = spark.read.parquet(f"{D}/parquet/{grid}").select(
            *day_cols, *[F.col(c).alias(f"{prefix}_{i}") for i, c in enumerate(min_cols, start=1)])
        wide = df if wide is None else wide.join(df, on=day_cols, how="inner")
    triples = ", ".join(f"{i}, m_{i}, w_{i}, f_{i}" for i in range(1, 1441))
    long = wide.select(*day_cols, F.expr(f"stack(1440, {triples}) as (minute, movement, wearstate, flag)"))
    masked = (F.col("flag") == True) | (F.col("wearstate").isin(3, 4))
    long = long.withColumn("movement", F.when(masked, None).otherwise(F.col("movement")))
    long = long.withColumn("valid_wake", (F.col("movement").isNotNull()) & (F.col("wearstate") == 1))

    # 1. One row per ingested participant-day: valid wake count and minute composition.
    # Composition categories are mutually exclusive: a flagged minute counts as flagged
    # whatever its wear state; the rest are split by wear state (null = missing).
    flagged = F.col("flag") == True
    count_if = lambda cond: F.sum(F.when(cond, 1).otherwise(0)).cast("int")
    days = long.groupBy(*day_cols).agg(
        count_if(F.col("valid_wake")).alias("n_valid_wake"),
        count_if(flagged).alias("n_flagged"),
        count_if((~F.coalesce(flagged, F.lit(False))) & (F.col("wearstate") == 1)).alias("n_wake"),
        count_if((~F.coalesce(flagged, F.lit(False))) & (F.col("wearstate") == 2)).alias("n_sleep"),
        count_if((~F.coalesce(flagged, F.lit(False))) & (F.col("wearstate") == 3)).alias("n_nonwear"),
        count_if((~F.coalesce(flagged, F.lit(False))) & (F.col("wearstate") == 4)).alias("n_unknown"),
        count_if((~F.coalesce(flagged, F.lit(False))) & (F.col("wearstate").isNull())).alias("n_missing"),
    ).withColumn("kept", F.col("n_valid_wake") >= 600).cache()
    days_pd = days.toPandas()   # ~130k aggregated day rows
    days_pd.to_parquet(CACHE / "day_summary.parquet", index=False)
    print("aggregate: day_summary", len(days_pd))

    # 2. Hour-of-day movement for the final cohort over its kept days
    cohort = spark.read.parquet(f"{D}/parquet_features_raw_full").select("SEQN").distinct()
    kept_days = days.filter(F.col("kept")).select("SEQN", "PAXDAYM").join(cohort, on=["SEQN"], how="inner")
    hourly = (long.join(F.broadcast(kept_days), on=["SEQN", "PAXDAYM"], how="inner")
        .withColumn("hour", F.floor((F.col("minute") - 1) / 60).cast("int"))
        .groupBy("SEQN", "PAXDAYWM", "hour")
        .agg(F.sum("movement").alias("sum_movement"), F.count("movement").alias("n_minutes"))
        .cache())
    participant_hour = (hourly.groupBy("SEQN", "hour")
        .agg((F.sum("sum_movement") / F.sum("n_minutes")).alias("mean_movement")).toPandas())
    participant_hour.to_parquet(CACHE / "participant_hour.parquet", index=False)
    weekday_hour = (hourly.groupBy("PAXDAYWM", "hour")
        .agg((F.sum("sum_movement") / F.sum("n_minutes")).alias("mean_movement"),
             F.sum("n_minutes").alias("n_minutes")).toPandas())
    weekday_hour.to_parquet(CACHE / "weekday_hour.parquet", index=False)
    print("aggregate: participant_hour", len(participant_hour), "weekday_hour", len(weekday_hour))

    # 3. Minute traces: four cohort participants (reproducible hash order), first kept day each
    picks = (kept_days.withColumn("h", F.xxhash64("SEQN", F.lit(7)))
        .groupBy("SEQN").agg(F.min("PAXDAYM").alias("PAXDAYM"), F.first("h").alias("h"))
        .orderBy("h").limit(4))
    traces = (long.join(F.broadcast(picks.select("SEQN", "PAXDAYM")), on=["SEQN", "PAXDAYM"], how="inner")
        .select("SEQN", "PAXDAYM", "PAXDAYWM", "minute", "movement", "wearstate").toPandas())
    traces.to_parquet(CACHE / "traces.parquet", index=False)
    print("aggregate: traces", len(traces))

    # 4. Random forest feature importances mapped to the Stage 6 feature order
    from pyspark.ml.classification import RandomForestClassificationModel
    model = RandomForestClassificationModel.load(f"{D}/mllib_models_full/random_forest")
    names = [r["feature"] for r in spark.read.parquet(f"{D}/parquet_features_parameters_full")
             .orderBy("feature_index").collect()]
    importances = model.featureImportances.toArray()
    if len(importances) != len(names):
        raise ValueError(f"{len(importances)} importances for {len(names)} features")
    import pandas as pd
    pd.DataFrame({"feature": names, "importance": importances}).to_csv(CACHE / "rf_importances.csv", index=False)
    print("aggregate: rf_importances", len(names))

    hourly.unpersist()
    days.unpersist()
    spark.stop()


if __name__ == "__main__":
    main()
