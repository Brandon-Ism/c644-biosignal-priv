# Validate the cleaning: pull one participant's cleaned data and confirm the masking rules did what we intended
# read-only check, not part of the pipeline

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = (SparkSession.builder
    .appName("check-clean")
    .master("local[*]")
    .config("spark.driver.memory", "8g")
    .config("spark.local.dir", "/home/coder/biosig-priv/spark-tmp")
    .getOrCreate())
spark.sparkContext.setLogLevel("WARN")

clean = spark.read.parquet("file:///home/coder/biosig-priv/data/parquet_clean")

# pick one participant-day to look at 
one = clean.orderBy("SEQN", "PAXDAYM", "minute").limit(1)
seqn = one.collect()[0]["SEQN"]
day  = one.collect()[0]["PAXDAYM"]
print(f"Inspecting SEQN={seqn}, day={day}\n")

day_rows = clean.filter((F.col("SEQN") == seqn) & (F.col("PAXDAYM") == day))

###


# Check 1: did masking fire? 
# every non-wear/unknown/flagged minute should have null movement
print("=== Movement null-ness by wearstate (should see nulls for state 3,4) ===")
(day_rows.groupBy("wearstate")
    .agg(
        F.count("*").alias("minutes"),
        F.sum(F.col("movement").isNull().cast("int")).alias("movement_null"),
    )
    .orderBy("wearstate")
    .show())

# Check 2: were any flagged minutes left unmasked? 
# should be zero
bad = day_rows.filter((F.col("flag") == True) & (F.col("movement").isNotNull())).count()
print("Flagged minutes still holding a movement value (should be 0):", bad)

# Check 3: does the valid-wake count make sense? 
# should be >= 600 (day passed the filter)
vw = day_rows.filter(F.col("valid_wake") == True).count()
print("Valid wake minutes this day (should be >= 600):", vw)

# Check 4: eyeball few actual rows across different states
print("\n=== Sample rows (wake minutes with movement) ===")
day_rows.filter(F.col("valid_wake") == True).select(
    "minute", "movement", "wearstate", "flag").show(5, truncate=False)

print("=== Sample rows (non-wear, should be null movement) ===")
day_rows.filter(F.col("wearstate") == 3).select(
    "minute", "movement", "wearstate", "flag").show(5, truncate=False)

###

spark.stop()
