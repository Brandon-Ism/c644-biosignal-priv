# Make 3,000 participants subsample to run/debug pipeline efficiently

from pyspark.sql import SparkSession

spark = (SparkSession.builder
    .appName("make_subsample")
    .master("local[*]") # use all cores
    .config("spark.driver.memory", "40g") # ram allocation
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

###
PARQUET_DIR = "file:///home/coder/biosig-priv/data/parquet"
SAMPLE_DIR = "file:///home/coder/biosig-priv/data/parquet_sample" 

N_PARTICIPANTS = 3000
SEED = 42

# select participants
all_ids = spark.read.parquet(f"{PARQUET_DIR}/movement").select("SEQN").distinct() # collapse all ~130k person day rows into one row/participant
print("Total participants: ", all_ids.count())
