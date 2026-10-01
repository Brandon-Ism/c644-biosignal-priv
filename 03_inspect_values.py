# inspect the actual values in the wearstate and flags grids before writing cleaning logic 
# confirms wearstate uses codes 1-4 and flags is true/false cofirming the documentation

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = (SparkSession.builder
    .appName("inspect-values")
    .master("local[*]")
    .config("spark.driver.memory", "40g")
    .config("spark.local.dir", "/home/coder/biosig-priv/spark-tmp")
    .getOrCreate())
spark.sparkContext.setLogLevel("WARN")

SAMPLE_DIR = "file:///home/coder/biosig-priv/data/parquet_sample"

# 1,440 minute column names, same zero-padded pattern as before
min_cols = [f"min_{i:04d}" for i in range(1, 1441)]

def value_counts(grid_name):
    df = spark.read.parquet(f"{SAMPLE_DIR}/{grid_name}")

    # reshape wide -> long: collapse the 1,440 minute columns into one "val" column
    # stack(N, c1, c2, ...) emits N rows per input row, one per listed column
    stack_expr = "stack({}, {}) as (val)".format(
        len(min_cols),
        ", ".join(min_cols)
    )
    long = df.select(F.expr(stack_expr))

    # count how often each distinct value appears, including nulls
    print(f"\n=== {grid_name} ===")
    long.groupBy("val").count().orderBy("val").show(50, truncate=False)

value_counts("wearstate")
value_counts("flags")

spark.stop()
