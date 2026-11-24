# Stage 4 Enrich 
# Attach age and gender to every minute-row via a broadcast
# join, so the demographic control has what it needs later
# Reads the curated data; writes parquet_enriched, still partitioned by cycle.

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.functions import broadcast

spark = (SparkSession.builder
    .appName("enrich")
    .master("local[*]")
    .config("spark.driver.memory", "8g")
    .config("spark.local.dir", "/home/coder/biosig-priv/spark-tmp")
    .getOrCreate())
spark.sparkContext.setLogLevel("WARN")

DATA_DIR    = "file:///home/coder/biosig-priv/data"
CURATED_DIR = "file:///home/coder/biosig-priv/data/parquet_curated"
OUT_DIR     = "file:///home/coder/biosig-priv/data/parquet_enriched"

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
print("Row count:", out.count())
print("Distinct genders:", [r["gender"] for r in out.select("gender").distinct().collect()])
out.select(F.min("age").alias("min_age"), F.max("age").alias("max_age")).show()

spark.stop()