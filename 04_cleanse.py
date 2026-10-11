# Stage 2 - Cleanse data
# We reshape the three grids into a "long" format, join them minuted by minute , mask untrustworthy minutes
# and drop participant days with insufiicient wear data

# currently runs on the 3,000 participant subsample 

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = (SparkSession.builder
    .appName("cleanse")
    .master("local[*]")
    .config("spark.driver.memory", "40g")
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
    pairs =  ", ".join(f"{i}, {c}" for i in enumerate(min_cols, start=1))
    stack_expr = f"stack({len(min_cols)}, {pairs}) as (minute, {value_name})"
    return df.select("SEQN", "PAXDAYM", "PAXDAYWM", F.expr(stack_expr))


# reshape all three grids
movement = to_long("movement", "movement")
wearstate = to_long("wearstate", "wearstate")
flags = to_long("flags", "flag")

# join grids: each minute row will carry movement + wearstate + flag 
keys = {"SEQN", "PAXDAYM", "PADAYWM", "minute"}
joined = (movement.join(wearstate, on=keys, how="inner").join(flags, on=keys, how="inner"))

###

# First cleanse: mask untrustworthy minutes
# we null the movement value if the minute failed to collecte correctly (a true flag) or isn't real activity (wearstate 3 means non-wear; 4 is unknown). 
# sleep (2) is left alone
clean = joined.withColumn("movement", 
                           F.when( (F.col("flag")) == True | (F.col("wearstate").isin(3,4)) ), 
                           None).otherwise(F.col("movement"))

# Second cleanse: flag minutes that count as valid wake activity
# valid wake minutes have real movememnt data & wearstate = 1 (wake)
