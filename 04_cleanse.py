# Stage 2 - Cleanse data
# We reshape the three grids into a "long" format, join them minute by minute, mask untrustworthy minutes
# and drop participant days with insufficient wear data

# BIOSIG_RUN selects the grids: sample (default, 3,000-participant subsample) or full (see biosig_run.py)

from pyspark.sql import functions as F

import biosig_run as cfg

spark = cfg.spark_session("cleanse", memory=("60g", "44g"), partitions=(None, 600))

GRIDS_DIR = cfg.GRIDS_DIR
OUT_DIR = cfg.out("parquet_clean")
cfg.fresh(OUT_DIR)

min_cols = [f"min_{i:04d}" for i in range(1, 1441)]
day_cols = ["SEQN", "PAXDAYM", "PAXDAYWM"]
grids = [("movement", "movement", "m"), ("wearstate", "wearstate", "w"), ("flags", "flag", "f")]

# Join the three grids while they are still wide: one row per participant-day.
# This gives the same rows as joining the long tables on (day keys, minute), because every
# grid row carries all 1,440 minutes, but shuffles ~130k wide rows instead of ~187M long rows per grid.
wide = None
for grid_name, _, prefix in grids:
    df = spark.read.parquet(f"{GRIDS_DIR}/{grid_name}")
    df = df.select(*day_cols, *[F.col(c).alias(f"{prefix}_{i}") for i, c in enumerate(min_cols, start=1)])
    wide = df if wide is None else wide.join(df, on=day_cols, how="inner")

# Reshape to long once: one row per (SEQN, day, minute) carrying movement + wearstate + flag
triples = ", ".join(f"{i}, m_{i}, w_{i}, f_{i}" for i in range(1, len(min_cols) + 1))
stack_expr = f"stack({len(min_cols)}, {triples}) as (minute, movement, wearstate, flag)"
joined = wide.select(*day_cols, F.expr(stack_expr))

###

# First cleanse: mask untrustworthy minutes
# we null the movement value if the minute failed to collect correctly (a true flag) or isn't real activity (wearstate 3 means non-wear; 4 is unknown).
# sleep (2) is left alone
clean = joined.withColumn("movement",
                           F.when( (F.col("flag") == True) | (F.col("wearstate").isin(3, 4)),
                           None).otherwise(F.col("movement"))
)

# Second cleanse: flag minutes that count as valid wake activity
# valid wake minutes have real movement data & wearstate = 1 (wake)
clean = clean.withColumn("valid_wake",
                         (F.col("movement").isNotNull())  &  (F.col("wearstate") == 1))

# Third cleanse: drop participant days with <600 valid wake minutes
# Data arrive grouped by day, so the partial aggregation shrinks this to ~one row per day before shuffling.
valid_per_day = (clean.groupBy("SEQN", "PAXDAYM").
                 agg(F.sum(F.col("valid_wake").cast("int")).alias("n_valid"))).cache()

good_days = valid_per_day.filter(F.col("n_valid") >= 600).select("SEQN", "PAXDAYM")
day_keys = ["SEQN", "PAXDAYM"]
# good_days is one small row per kept day; broadcast it so the minute rows are never shuffled.
clean = clean.join(F.broadcast(good_days), on=day_keys, how="inner")
clean = clean.select("SEQN", "PAXDAYM", "PAXDAYWM", "minute", "movement", "wearstate", "flag", "valid_wake")
###

days_ingested = valid_per_day.count()
days_kept = good_days.count()
print("Participant-days kept: ", days_kept)

clean.write.mode("overwrite").parquet(OUT_DIR)
print("Wrote clean data.")

# Count from the written files rather than recomputing the reshape
written = spark.read.parquet(OUT_DIR)
clean_rows = written.count()
print("Clean minute-rows: ", clean_rows)

grid_rows = {name: spark.read.parquet(f"{GRIDS_DIR}/{name}").count() for name, _, _ in grids}
participants_ingested = valid_per_day.select("SEQN").distinct().count()
participants_clean = good_days.select("SEQN").distinct().count()
print("Participant-days ingested (in all three grids):", days_ingested)
print("Participant-days dropped (<600 valid wake minutes): {} ({:.2%})".format(
    days_ingested - days_kept, (days_ingested - days_kept) / days_ingested))
cfg.record(grid_rows=grid_rows, participant_days_ingested=days_ingested,
    participants_ingested=participants_ingested, participant_days_kept=days_kept,
    participant_days_dropped=days_ingested - days_kept,
    pct_days_dropped=100 * (days_ingested - days_kept) / days_ingested,
    participants_after_cleanse=participants_clean, clean_minute_rows=clean_rows)

valid_per_day.unpersist()
spark.stop()
