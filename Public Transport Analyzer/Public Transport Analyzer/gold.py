# Databricks notebook source
from pyspark.sql.functions import *

CATALOG = "public_transport_analyzer"

# Read the newly cleaned Silver table
silver_df = spark.table(f"{CATALOG}.silver.enriched_stop_times")

# Aggregate to Gold: Route Health Summary
gold = silver_df.groupBy("route_id", "route_name").agg(
    count("trip_id").alias("total_trips"),
    avg("stop_sequence").alias("avg_stops"),
    avg("is_peak_hour").alias("peak_hour_ratio"),
    avg("delay_risk_label").alias("avg_delay_risk"),
    avg("hour").alias("avg_operating_hour")
).withColumn(
    "health_status",
    when(col("avg_delay_risk") > 0.6, "🔴 High Risk")
    .when(col("avg_delay_risk") > 0.3, "🟡 Moderate Risk")
    .otherwise("🟢 Low Risk")
).orderBy(col("avg_delay_risk").desc())

# Write Gold table
spark.sql(f"DROP TABLE IF EXISTS {CATALOG}.gold.route_health")
gold.write.format("delta").mode("overwrite").option("overwriteSchema", "true") \
    .saveAsTable(f"{CATALOG}.gold.route_health")

print(f"✅ Gold route health table written to {CATALOG}.gold.route_health")
gold.select("route_name", "total_trips", "avg_delay_risk", "health_status").show(10, truncate=False)