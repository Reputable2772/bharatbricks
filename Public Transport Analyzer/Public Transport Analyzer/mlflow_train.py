# Databricks notebook source
import mlflow
import mlflow.spark
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import GBTClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml import Pipeline

CATALOG = "public_transport_analyzer"
# Using your existing volume for MLflow temporary storage
UC_VOLUME_TMP = "/Volumes/public_transport_analyzer/gtfs/gtfs/tmp_mlflow"

# Read Silver data for training
silver_df = spark.table(f"{CATALOG}.silver.enriched_stop_times") \
    .select(
        "stop_sequence", "hour", "is_peak_hour",
        "is_weekend", "headway_proxy", "delay_risk_label"
    ) \
    .dropna()

# Assemble features into a single vector
assembler = VectorAssembler(
    inputCols=["stop_sequence", "hour", "is_peak_hour",
               "is_weekend", "headway_proxy"],
    outputCol="features"
)

# Gradient-Boosted Tree Classifier
gbt = GBTClassifier(
    labelCol="delay_risk_label",
    featuresCol="features",
    maxIter=30,
    maxDepth=5
)

# 80/20 Train-Test Split
train_df, test_df = silver_df.randomSplit([0.8, 0.2], seed=42)

# Start MLflow tracking run
with mlflow.start_run(run_name="delhi_bus_delay_gbt_v1"):
    mlflow.log_param("model_type", "GBTClassifier")
    mlflow.log_param("dataset",    "Delhi OTD Real GTFS")
    mlflow.log_param("maxIter",    30)
    mlflow.log_param("maxDepth",   5)
    mlflow.log_param("features",   "stop_sequence,hour,is_peak_hour,is_weekend,headway_proxy")

    # Build and fit the pipeline
    pipeline = Pipeline(stages=[assembler, gbt])
    model    = pipeline.fit(train_df)
    preds    = model.transform(test_df)

    # Evaluate the model
    evaluator = BinaryClassificationEvaluator(labelCol="delay_risk_label")
    auc = evaluator.evaluate(preds)

    mlflow.log_metric("auc", auc)
    
    # THE FIX: Point MLflow to your Unity Catalog Volume for temp storage
    mlflow.spark.log_model(
        model, 
        "gbt_delay_model", 
        dfs_tmpdir=UC_VOLUME_TMP
    )

    print(f"✅ Model trained on real Delhi GTFS data")
    print(f"   AUC: {auc:.4f}")
    print(f"   Train rows: {train_df.count()} | Test rows: {test_df.count()}")

# Save ML predictions back to Gold layer
spark.sql(f"DROP TABLE IF EXISTS {CATALOG}.gold.predictions")
preds.select(
    "stop_sequence", "hour", "is_peak_hour",
    "delay_risk_label", "prediction", "probability"
).write.format("delta").mode("overwrite").option("overwriteSchema", "true") \
 .saveAsTable(f"{CATALOG}.gold.predictions")

print(f"✅ Predictions written to {CATALOG}.gold.predictions")