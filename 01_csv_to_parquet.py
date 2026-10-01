from pyspark.sql import SparkSession
from pyspark.sql.types import BooleanType, StructType, StructField, IntegerType, DoubleType


# start Spark (https://spark.apache.org/docs/latest/api/python/reference/pyspark.sql/spark_session.html)
spark = (SparkSession.builder
    .appName("csv_to_parquet")
    .master("local[*]") # use all cores
    .config("spark.driver.memory", "40g") # ram allocation
    .getOrCreate()
    )

spark.sparkContext.setLogLevel("WARN")

###
DATA_DIR = "file:///home/coder/biosig-priv/data"
OUT_DIR = "file:///home/coder/biosig-priv/data/parquet"

files = [
    { 
        "name": "movement",
        "csv": "nhanes_1440_log10PAXMTSM.csv",
        "min_type": DoubleType(),
    },
    {
        "name": "wearstate",
        "csv": "nhanes_1440_PAXPREDM.csv",
        "min_type": IntegerType(),
    },
    {
        "name": "flags",
        "csv": "nhanes_1440_PAXFLGSM.csv",
        "min_type": BooleanType(),
    },
]

for file in files: 

    # define data structure explicitly (https://spark.apache.org/docs/latest/api/python/reference/pyspark.sql/api/pyspark.sql.types.StructField.html)
    fields = [ 
        StructField("SEQN", IntegerType(), False), # participant id
        StructField("PAXDAYM", IntegerType(), False), # day num within week
        StructField("PAXDAYWM", IntegerType(), False), # day of week
        ] + [StructField(f"min_{i:04d}", file["min_type"], True) for i in range (1, 1441)] # one column per min, can be null if collection/preprocessing error

    schema = StructType(fields)

    # reading CSV (https://spark.apache.org/docs/latest/api/python/reference/pyspark.sql/api/pyspark.sql.SparkSession.read.html)
    df = (spark.read 
        .option("header", True)
        .option("nullValue", "NA")
        .schema(schema)
        .csv(f"{DATA_DIR}/{file['csv']}")
        )

    print(f"[{file['name']}] Columns:", len(df.columns))
    print(f"[{file['name']}] Rows:", df.count())

    # write as parquet (https://spark.apache.org/docs/latest/api/python/reference/pyspark.sql/api/pyspark.sql.DataFrameWriter.parquet.html)
    df.write.mode("overwrite").parquet(f"{OUT_DIR}/{file['name']}")

###

spark.stop()