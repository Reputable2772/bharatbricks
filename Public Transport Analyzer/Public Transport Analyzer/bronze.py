# Databricks notebook source
from pyspark.sql import SparkSession
from pyspark.sql.functions import *
from pyspark.sql.types import *

spark = SparkSession.builder.getOrCreate()

GTFS_PATH = "/Volumes/public_transport_analyzer/gtfs/gtfs/"
CATALOG   = "public_transport_analyzer"

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.bronze")
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.silver")
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.gold")

stops      = spark.read.option("header", True).csv(GTFS_PATH + "stops.txt")
routes     = spark.read.option("header", True).csv(GTFS_PATH + "routes.txt")
trips      = spark.read.option("header", True).csv(GTFS_PATH + "trips.txt")
stop_times = spark.read.option("header", True).csv(GTFS_PATH + "stop_times.txt")
calendar   = spark.read.option("header", True).csv(GTFS_PATH + "calendar.txt")
agency     = spark.read.option("header", True).csv(GTFS_PATH + "agency.txt")

stops.write.format("delta").mode("overwrite").option("overwriteSchema","true").saveAsTable(f"{CATALOG}.bronze.stops")
routes.write.format("delta").mode("overwrite").option("overwriteSchema","true").saveAsTable(f"{CATALOG}.bronze.routes")
trips.write.format("delta").mode("overwrite").option("overwriteSchema","true").saveAsTable(f"{CATALOG}.bronze.trips")
stop_times.write.format("delta").mode("overwrite").option("overwriteSchema","true").saveAsTable(f"{CATALOG}.bronze.stop_times")
calendar.write.format("delta").mode("overwrite").option("overwriteSchema","true").saveAsTable(f"{CATALOG}.bronze.calendar")
agency.write.format("delta").mode("overwrite").option("overwriteSchema","true").saveAsTable(f"{CATALOG}.bronze.agency")

print(f"✅ Bronze tables written to {CATALOG}.bronze")
print(f"   stops={stops.count()}, routes={routes.count()}, trips={trips.count()}")
print(f"   stop_times={stop_times.count()}, calendar={calendar.count()}")