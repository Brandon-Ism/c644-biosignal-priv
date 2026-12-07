# Stage 4 Enrich 
# Attach age and gender to every minute-row via a broadcast
# join, so the demographic control has what it needs later
# Reads the curated data; writes parquet_enriched, still partitioned by cycle.

from pyspark.sql import functions as F
from pyspark.sql.functions import broadcast

import biosig_run as cfg  # BIOSIG_RUN=sample (default) or full; see biosig_run.py

spark = cfg.spark_session("enrich", memory=("8g", "16g"), partitions=(None, 600))

DATA_DIR    = cfg.DATA_DIR
CURATED_DIR = cfg.out("parquet_curated")
OUT_DIR     = cfg.out("parquet_enriched")
cfg.fresh(OUT_DIR)

# The small dimension table: one row per participant, just age + gender
subjects = (spark.read
    .option("header", True)
    .option("inferSchema", True)
    .csv(f"{DATA_DIR}/subject-info.csv")
    .select(
        "SEQN",
        F.col("gender").alias("gender"),
        F.col("age_in_years_at_screening").alias("age"),
    ))

# The large curated minute table
curated = spark.read.parquet(CURATED_DIR)

# Broadcast join: ship the tiny subject table to every executor 
# left join keeps every minute-row even if a subject were somehow missing
enriched = curated.join(broadcast(subjects), on="SEQN", how="left")

# confirm the broadcast actually happened
print("Physical plan (look for BroadcastHashJoin)")
enriched.explain(mode="formatted")

#Write, keeping the cycle partitioning from Stage 3 
(enriched.write
    .mode("overwrite")
    .partitionBy("cycle")
    .parquet(OUT_DIR))
print("Wrote enriched data.")

# Confirm nothing was lost or duplicated, and the new columns look right
out = spark.read.parquet(OUT_DIR)
enriched_rows = out.count()
print("Row count:", enriched_rows)
cfg.record(enriched_minute_rows=enriched_rows,
    missing_gender_rows=out.filter(F.col("gender").isNull()).count())
print("Distinct genders:", [r["gender"] for r in out.select("gender").distinct().collect()])
out.select(F.min("age").alias("min_age"), F.max("age").alias("max_age")).show()

spark.stop()