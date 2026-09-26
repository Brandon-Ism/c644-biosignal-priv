from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, IntegerType, DoubleType


# start Spark (https://spark.apache.org/docs/latest/api/python/reference/pyspark.sql/spark_session.html)
spark = (SparkSession.builder
    .appName("csv_to_parquet")
    .master("local[*]") # use all cores
    .config("spark.driver.memory", "40g") # ram allocation
    .config("spark.local.dir", "spark-tmp") # to store tmp
    .getOrCreate()
    )

spark.sparkContext.setLogLevel("WARN")


# define data structure explicitly (https://spark.apache.org/docs/latest/api/python/reference/pyspark.sql/api/pyspark.sql.types.StructField.html)
fields = [ 
    StructField("SEQN", IntegerType(), False), # participant id
    StructField("PAXDAYM", IntegerType(), False), # day num within week
    StructField("PAXDAYWM", IntegerType(), False), # day of week
    ] + [StructField(f"min_{i:04d}", DoubleType(), True) for i in range (1, 1441)] # one column per min, can be null if collection/preprocessing error

schema = StructType(fields)

# reading CSV (https://spark.apache.org/docs/latest/api/python/reference/pyspark.sql/api/pyspark.sql.SparkSession.read.html)
df = (spark.read 
    .option("header", True)
    .schema(schema)
    .csv("file:///home/coder/biosig-priv/data/nhanes_1440_log10PAXMTSM.csv")
    )

print("Columns:", len(df.columns))
print("Rows:", df.count())

# write as parquet (https://spark.apache.org/docs/latest/api/python/reference/pyspark.sql/api/pyspark.sql.DataFrameWriter.parquet.html)
df.write.mode("overwrite").parquet("file:///home/coder/biosig-priv/parquet/movement")

spark.stop()