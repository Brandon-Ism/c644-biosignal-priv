# Stage 3 - Curate
# attach each participant's NHANES cycle and write the cleaneddata partitioned by cycle
# reads subject-info.csv for the cycle field

from pyspark.sql import functions as F

import biosig_run as cfg  # BIOSIG_RUN=sample (default) or full; see biosig_run.py

spark = cfg.spark_session("curate", memory=("40g", "16g"), partitions=(None, 600))

DATA_DIR  = cfg.DATA_DIR
CLEAN_DIR = cfg.out("parquet_clean")
OUT_DIR   = cfg.out("parquet_curated")
cfg.fresh(OUT_DIR)

###

# keep only what is needed for curated
subjects = (spark.read
    .option("header", True)
    .option("inferSchema", True) # small file; inference is fine here
    .csv(f"{DATA_DIR}/subject-info.csv")
    .select(
        "SEQN",
        F.col("data_release_cycle").alias("cycle") # 7 = 2011-2012, 8 = 2013-2014
    ))

# read cleaned minute data
clean = spark.read.parquet(CLEAN_DIR)

# attach cycle to each minute row
curated = clean.join(subjects, on="SEQN", how="inner")

# write partitioned by cycle
# creates subdirectories cycle=7/ and cycle=8/
(curated.write
    .mode("overwrite")
    .partitionBy("cycle")
    .parquet(OUT_DIR))

print("Wrote curated data, partitioned by cycle.")

###

# confirm the partitioning and row balance 
check = spark.read.parquet(OUT_DIR)
print("Rows per cycle:")
per_cycle = check.groupBy("cycle").count().orderBy("cycle")
per_cycle.show()
cfg.record(curated_minute_rows={str(r["cycle"]): r["count"] for r in per_cycle.collect()},
    participants_curated=check.select("SEQN").distinct().count())

spark.stop()