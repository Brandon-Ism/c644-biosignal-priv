# Stage 2 - Cleanse data
# We reshape the three grids into a "long" format, join them minuted by minute , mask untrustworthy minutes
# and drop participant days with insufiicient wear data

# currently runs on the 3,000 participant subsample 

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = (SparkSession.builder
    .appName("cleanse")
    .master("local[*]")
    .config("spark.driver.memory", "60g")
    .config("spark.local.dir", "/home/coder/biosig-priv/spark-tmp")
    .getOrCreate())
spark.sparkContext.setLogLevel("WARN")

SAMPLE_DIR = "file:///home/coder/biosig-priv/data/parquet_sample"
OUT_DIR = "file:///home/coder/biosig-priv/data/parquet_clean"

min_cols = [f"min_{i:04d}" for i in range(1, 1441)]

def to_long(grid_name, value_name):
    """Reshapes one wide data grid to a long data grid: one row per (SEQN, day, minute)"""
    df = spark.read.parquet(f"{SAMPLE_DIR}/{grid_name}")

    # in stack, 1440 rows each (minute_index, value)
    # pass pairs through
    pairs =  ", ".join(f"{i}, {c}" for i,c in enumerate(min_cols, start=1))
    stack_expr = f"stack({len(min_cols)}, {pairs}) as (minute, {value_name})"
    return df.select("SEQN", "PAXDAYM", "PAXDAYWM", F.expr(stack_expr))


# reshape all three grids
movement = to_long("movement", "movement")
wearstate = to_long("wearstate", "wearstate")
flags = to_long("flags", "flag")

# join grids: each minute row will carry movement + wearstate + flag 
keys = ["SEQN", "PAXDAYM", "PAXDAYWM", "minute"]
joined = (movement.join(wearstate, on=keys, how="inner").join(flags, on=keys, how="inner"))

###

# First cleanse: mask untrustworthy minutes
# we null the movement value if the minute failed to collecte correctly (a true flag) or isn't real activity (wearstate 3 means non-wear; 4 is unknown). 
# sleep (2) is left alone
clean = joined.withColumn("movement", 
                           F.when( (F.col("flag") == True | (F.col("wearstate").isin(3,4)) ), 
                           None).otherwise(F.col("movement"))
)

# Second cleanse: flag minutes that count as valid wake activity
# valid wake minutes have real movememnt data & wearstate = 1 (wake)
clean = clean.withColumn("valid_wake", 
                         (F.col("movement").isNotNull())  &  (F.col("wearstate") == 1))

# Third cleanse: drop participant days with <600 valid wake minutes
valid_per_day = (clean.groupBy("SEQN", "PAXDAYM").
                 agg(F.sum(F.col("valid_wake").cast("int")).alias("n_valid")))

good_days = valid_per_day.filter(F.col("n_valid") >= 600).select("SEQN", "PAXDAYM")
day_keys = ["SEQN", "PAXDAYM"]
clean = clean.join(good_days, on=day_keys, how="inner")
###

print("Participant-days kept: ", good_days.count())
print("Clean minute-rows: ", clean.count())

clean.write.mode("overwrite").parquet(OUT_DIR)
print("Wrote clean data.")

spark.stop()