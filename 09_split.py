# Stage 5 - Gallery/probe split. For each participant with >= 6 valid days,
# take the first 3 days as the "gallery" (attacker's known reference) and the
# last 3 as the "probe" (anonymous trace to match back). Halves never overlap.
# Reads parquet_enriched; writes parquet_split with a new "role" column.

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window

spark = (SparkSession.builder
    .appName("split")
    .master("local[*]")
    .config("spark.driver.memory", "8g")
    .config("spark.local.dir", "/home/coder/biosig-priv/spark-tmp")
    .getOrCreate())
spark.sparkContext.setLogLevel("WARN")

ENRICHED_DIR = "file:///home/coder/biosig-priv/data/parquet_enriched"
OUT_DIR      = "file:///home/coder/biosig-priv/data/parquet_split"

enriched = spark.read.parquet(ENRICHED_DIR)

# Work at the day level first: one row per (participant, valid day)
days = enriched.select("SEQN", "PAXDAYM").distinct()

# Window 1: number each person's days in order (1, 2, 3, ...)
# row_number() over a partition ranks rows WITHIN each group without collapsing it
day_order = Window.partitionBy("SEQN").orderBy("PAXDAYM")
days = days.withColumn("rn", F.row_number().over(day_order))

# Window 2: count how many valid days each person has (same number on every
# one of their rows), so we can identify the "last 3"
per_person = Window.partitionBy("SEQN")
days = days.withColumn("n_days", F.count("PAXDAYM").over(per_person))

# Keep only people with enough days for a clean 3 + 3 split
days = days.filter(F.col("n_days") >= 6)

# Assign each day a role; middle days (if any) get null and are dropped
days = days.withColumn("role",
    F.when(F.col("rn") <= 3, "gallery")
     .when(F.col("rn") > F.col("n_days") - 3, "probe")
     .otherwise(None))

assign = days.filter(F.col("role").isNotNull()).select("SEQN", "PAXDAYM", "role")

# Tag the minute data with its role; keep only the chosen 6 days per person
split = enriched.join(assign, on=["SEQN", "PAXDAYM"], how="inner")

split.write.mode("overwrite").partitionBy("role").parquet(OUT_DIR)
print("Wrote split data.")

# Verify the split is clean
out = spark.read.parquet(OUT_DIR)

n_people = out.select("SEQN").distinct().count()
print("Participants in analysis set:", n_people)

print("Days per (participant, role) - every value should be 3:")
(out.select("SEQN", "role", "PAXDAYM").distinct()
    .groupBy("SEQN", "role").count()
    .groupBy("role", "count").count() # distribution of per-person day counts
    .orderBy("role", "count").show())

# No day should ever be both gallery and probe for the same person
leak = (out.select("SEQN", "PAXDAYM", "role").distinct()
    .groupBy("SEQN", "PAXDAYM").agg(F.countDistinct("role").alias("n_roles"))
    .filter(F.col("n_roles") > 1).count())
print("Days assigned to both roles (should be 0):", leak)

spark.stop()