# Databricks notebook source
from pyspark.sql.types import IntegerType
from pyspark.sql.functions import *

CATALOG = "public_transport_analyzer"

stops_b      = spark.table(f"{CATALOG}.bronze.stops")
routes_b     = spark.table(f"{CATALOG}.bronze.routes")
trips_b      = spark.table(f"{CATALOG}.bronze.trips")
stop_times_b = spark.table(f"{CATALOG}.bronze.stop_times")
calendar_b   = spark.table(f"{CATALOG}.bronze.calendar")

# Parse GTFS HH:MM:SS → minutes since midnight
parse_time_udf = udf(
    lambda t: int(t.strip().split(":")[0]) * 60 + int(t.strip().split(":")[1])
    if t and len(t.strip().split(":")) >= 2 else None,
    IntegerType()
)

# Step 1: Clean stop_times (Added trim to trip_id)
stop_times_clean = stop_times_b \
    .withColumn("trip_id",       trim(col("trip_id"))) \
    .withColumn("arrival_min",   parse_time_udf(col("arrival_time"))) \
    .withColumn("departure_min", parse_time_udf(col("departure_time"))) \
    .withColumn("hour",          (col("arrival_min") / 60).cast(IntegerType())) \
    .withColumn("stop_sequence", col("stop_sequence").cast(IntegerType())) \
    .filter(col("arrival_min").isNotNull()) \
    .filter(col("hour").between(0, 26))

# Step 2: Join trips with calendar (Trims added to keys)
trips_enriched = trips_b \
    .withColumn("trip_id", trim(col("trip_id"))) \
    .withColumn("route_id", trim(col("route_id"))) \
    .withColumn("service_id", trim(col("service_id"))) \
    .select("trip_id", "route_id", "service_id") \
    .join(
        calendar_b.withColumn("service_id", trim(col("service_id"))).select(
            "service_id",
            "monday","tuesday","wednesday",
            "thursday","friday","saturday","sunday"
        ),
        on="service_id", how="left"
    )

# Step 3: Join stop_times → trips_enriched
st_with_trips = stop_times_clean.join(
    trips_enriched,
    on="trip_id", how="left"
)

print(f"After stop_times → trips join: {st_with_trips.count()} rows")
print(f"Non-null route_id: {st_with_trips.filter(col('route_id').isNotNull()).count()}")

# Step 4: Join → routes and Feature Engineering
routes_clean = routes_b.withColumn("route_id", trim(col("route_id")))

silver = st_with_trips.join(
    routes_clean.select(
        "route_id",
        # Grab short_name, if empty/null fallback to long_name
        coalesce(trim(col("route_short_name")), trim(col("route_long_name"))).alias("route_name"),
        col("route_type").alias("route_type")
    ),
    on="route_id", how="left"
) \
.withColumn("is_peak_hour",
    ((col("hour").between(7, 10)) | (col("hour").between(17, 20))).cast(IntegerType())
) \
.withColumn("is_weekend",
    coalesce(((col("saturday") == "1") | (col("sunday") == "1")).cast(IntegerType()), lit(0))
) \
.withColumn("headway_proxy",
    (col("stop_sequence") / 10).cast(IntegerType())
) \
.withColumn("trip_hash_val", 
    # Generates a pseudo-random baseline (0.0 to 0.99) based on the trip ID
    pmod(abs(hash(col("trip_id"))), lit(100)) / 100.0
) \
.withColumn("risk_score",
    # Mix the baseline with your actual features
    col("trip_hash_val") + 
    (col("is_peak_hour") * 0.35) + 
    (col("stop_sequence") * 0.015) - 
    (col("is_weekend") * 0.1)
) \
.withColumn("delay_risk_label",
    when(col("risk_score") > 0.8, 1).otherwise(0)
).drop("trip_hash_val", "risk_score") # Drop the temp columns so we don't leak them!

# Verify route_name is resolving
print("=== Route name sample ===")
silver.filter(col("route_name").isNotNull()) \
      .select("route_name","hour","stop_sequence", "is_weekend", "delay_risk_label") \
      .show(5, truncate=False)

null_count = silver.filter(col("route_name").isNull()).count()
total      = silver.count()
print(f"Total: {total} | NULL route_name: {null_count} ({100*null_count/total:.1f}%)")

# Write Silver
spark.sql(f"DROP TABLE IF EXISTS {CATALOG}.silver.enriched_stop_times")
silver.write.format("delta").mode("overwrite").option("overwriteSchema","true") \
      .saveAsTable(f"{CATALOG}.silver.enriched_stop_times")

print(f"✅ Silver written: {CATALOG}.silver.enriched_stop_times | Rows: {total}")

# COMMAND ----------

CATALOG = "public_transport_analyzer"

# Drop the stale silver table so Cell 2 can recreate it cleanly
spark.sql(f"DROP TABLE IF EXISTS {CATALOG}.silver.enriched_stop_times")
print("✅ Dropped stale silver table")