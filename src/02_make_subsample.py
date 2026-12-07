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
# using only the SEQN column from movement grid
all_ids = spark.read.parquet(f"{PARQUET_DIR}/movement").select("SEQN").distinct() # collapse all ~130k person day rows into one row/participant
print("Total participants: ", all_ids.count())

# keep random fraction of participants, selecting more then N, but trimming to keep at N so we don't risk not selecting enough 
frac = (N_PARTICIPANTS * 1.1) / all_ids.count()
sample_ids = all_ids.sample(withReplacement=False, fraction=frac, seed=SEED).limit(N_PARTICIPANTS)
sample_ids.cache()
print("Sampled participants: ", sample_ids.count())

# filter each grid
for name in ["movement", "wearstate", "flags"]:
    full = spark.read.parquet(f"{PARQUET_DIR}/{name}")

    # inner join on SEQN keeps only rows whose participant is in sample_ids
    subset = full.join(sample_ids, on="SEQN", how="inner")
    subset.write.mode("overwrite").parquet(f"{SAMPLE_DIR}/{name}")
    print(f"[{name}] rows in sample:", subset.count())


spark.stop()