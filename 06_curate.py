# Stage 3 - Curate
# attach each participant's NHANES cycle and write the cleaneddata partitioned by cycle
# reads subject-info.csv for the cycle field

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = (SparkSession.builder
    .appName("curate")
    .master("local[*]")
    .config("spark.driver.memory", "40g")
    .config("spark.local.dir", "/home/coder/biosig-priv/spark-tmp")
    .getOrCreate())
spark.sparkContext.setLogLevel("WARN")

DATA_DIR  = "file:///home/coder/biosig-priv/data"
CLEAN_DIR = "file:///home/coder/biosig-priv/data/parquet_clean"
OUT_DIR   = "file:///home/coder/biosig-priv/data/parquet_curated"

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
check.groupBy("cycle").count().orderBy("cycle").show()

spark.stop()