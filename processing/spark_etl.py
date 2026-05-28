"""
PySpark ETL pipeline.

ETL = Extract, Transform, Load — the core of data engineering.
  Extract:   Read raw CSVs
  Transform: Clean, enrich, aggregate
  Load:      Write processed Parquet files

WHY Parquet? It's a columnar file format:
  - 10x smaller than CSV (column compression)
  - 100x faster for analytics queries (reads only needed columns)
  - Industry standard for data lakes (S3, HDFS, Azure Blob)

WHY Spark over pandas?
  pandas:  runs on ONE machine, limited by RAM (typ. 16-64 GB)
  Spark:   runs on a CLUSTER, scales to terabytes across hundreds of nodes
  Same code works locally AND in production on AWS EMR / Azure HDInsight.
"""

from pathlib import Path

try:
    from pyspark.sql import SparkSession
    from pyspark.sql import functions as F
    from pyspark.sql.types import (
        StructType, StructField, StringType, IntegerType, FloatType, DateType
    )
    SPARK_AVAILABLE = True
except ImportError:
    SPARK_AVAILABLE = False

import pandas as pd

RAW_DIR       = Path(__file__).parent.parent / "data" / "raw"
PROCESSED_DIR = Path(__file__).parent.parent / "data" / "processed"
PROCESSED_DIR.mkdir(exist_ok=True)


def get_spark() -> "SparkSession":
    return (
        SparkSession.builder
        .appName("RetailIQ ETL")
        .master("local[*]")              # use all available CPU cores
        .config("spark.sql.shuffle.partitions", "8")   # tune for small local datasets
        .config("spark.driver.memory", "2g")
        .getOrCreate()
    )


def run_spark_etl() -> None:
    """Full PySpark ETL: raw CSVs → processed Parquet + aggregations."""
    spark = get_spark()
    spark.sparkContext.setLogLevel("WARN")

    print("[Spark] Reading raw data...")
    orders    = spark.read.csv(str(RAW_DIR / "orders.csv"),    header=True, inferSchema=True)
    customers = spark.read.csv(str(RAW_DIR / "customers.csv"), header=True, inferSchema=True)
    products  = spark.read.csv(str(RAW_DIR / "products.csv"),  header=True, inferSchema=True)

    print(f"  Orders:    {orders.count():,} rows, {len(orders.columns)} columns")
    print(f"  Customers: {customers.count():,} rows")
    print(f"  Products:  {products.count():,} rows")

    # ── TRANSFORM 1: Enrich orders with customer + product info ──────────────
    enriched = (
        orders
        .join(customers.select("customer_id", "segment", "country", "age"), "customer_id")
        .join(products.select("product_id", "category", "price", "cost"),   "product_id")
        .withColumn("order_date", F.to_date("order_date"))
        .withColumn("year",       F.year("order_date"))
        .withColumn("month",      F.month("order_date"))
        .withColumn("profit",     F.col("total_amount") - (F.col("cost") * F.col("quantity")))
    )

    # ── TRANSFORM 2: Filter out cancelled/returned orders for revenue calc ───
    completed = enriched.filter(F.col("status") == "Completed")

    # ── TRANSFORM 3: Monthly revenue aggregation ─────────────────────────────
    monthly_revenue = (
        completed
        .groupBy("year", "month")
        .agg(
            F.sum("total_amount").alias("revenue"),
            F.sum("profit").alias("profit"),
            F.count("order_id").alias("order_count"),
            F.countDistinct("customer_id").alias("unique_customers"),
            F.avg("total_amount").alias("avg_order_value"),
        )
        .orderBy("year", "month")
    )

    # ── TRANSFORM 4: Category performance ────────────────────────────────────
    category_perf = (
        completed
        .groupBy("category")
        .agg(
            F.sum("total_amount").alias("revenue"),
            F.sum("profit").alias("profit"),
            F.count("order_id").alias("order_count"),
            F.avg("discount").alias("avg_discount"),
        )
        .orderBy(F.desc("revenue"))
    )

    # ── TRANSFORM 5: Customer RFM features (for ML segmentation) ─────────────
    # RFM = Recency, Frequency, Monetary Value — the gold standard for
    # customer analytics. Every e-commerce company uses this.
    max_date = completed.agg(F.max("order_date")).collect()[0][0]
    rfm = (
        completed
        .groupBy("customer_id", "segment")
        .agg(
            F.datediff(F.lit(max_date), F.max("order_date")).alias("recency"),
            F.count("order_id").alias("frequency"),
            F.sum("total_amount").alias("monetary"),
            F.avg("total_amount").alias("avg_order_value"),
            F.countDistinct("category").alias("category_diversity"),
        )
    )

    # ── LOAD: Write as Parquet ────────────────────────────────────────────────
    print("\n[Spark] Writing processed Parquet files...")
    enriched.write.mode("overwrite").parquet(str(PROCESSED_DIR / "orders_enriched"))
    monthly_revenue.write.mode("overwrite").parquet(str(PROCESSED_DIR / "monthly_revenue"))
    category_perf.write.mode("overwrite").parquet(str(PROCESSED_DIR / "category_performance"))
    rfm.write.mode("overwrite").parquet(str(PROCESSED_DIR / "customer_rfm"))

    # Also save CSV versions for easy inspection / ML
    monthly_revenue.toPandas().to_csv(PROCESSED_DIR / "monthly_revenue.csv", index=False)
    category_perf.toPandas().to_csv(PROCESSED_DIR / "category_performance.csv", index=False)
    rfm.toPandas().to_csv(PROCESSED_DIR / "customer_rfm.csv", index=False)

    print("  Wrote: orders_enriched (Parquet)")
    print("  Wrote: monthly_revenue (Parquet + CSV)")
    print("  Wrote: category_performance (Parquet + CSV)")
    print("  Wrote: customer_rfm (Parquet + CSV)")

    print("\n[Spark] Sample — Monthly Revenue:")
    monthly_revenue.show(6)

    print("[Spark] Top Categories by Revenue:")
    category_perf.show(5)

    spark.stop()
    print("\nETL complete.")


def run_pandas_etl() -> None:
    """
    Pandas fallback ETL — identical transformations, runs without Java/Spark.
    Use this if PySpark isn't installed or you hit Java dependency issues.
    """
    print("[Pandas ETL] Running fallback (no Spark required)...")
    orders    = pd.read_csv(RAW_DIR / "orders.csv")
    customers = pd.read_csv(RAW_DIR / "customers.csv")
    products  = pd.read_csv(RAW_DIR / "products.csv")

    enriched = (
        orders
        .merge(customers[["customer_id", "segment", "country", "age"]], on="customer_id")
        .merge(products[["product_id", "category", "price", "cost"]], on="product_id")
    )
    enriched["order_date"] = pd.to_datetime(enriched["order_date"])
    enriched["year"]       = enriched["order_date"].dt.year
    enriched["month"]      = enriched["order_date"].dt.month
    enriched["profit"]     = enriched["total_amount"] - enriched["cost"] * enriched["quantity"]

    completed = enriched[enriched["status"] == "Completed"]

    monthly = (
        completed.groupby(["year", "month"])
        .agg(revenue=("total_amount", "sum"), order_count=("order_id", "count"),
             unique_customers=("customer_id", "nunique"), avg_order_value=("total_amount", "mean"))
        .reset_index()
    )
    monthly.to_csv(PROCESSED_DIR / "monthly_revenue.csv", index=False)

    category = (
        completed.groupby("category")
        .agg(revenue=("total_amount", "sum"), order_count=("order_id", "count"),
             avg_discount=("discount", "mean"))
        .reset_index().sort_values("revenue", ascending=False)
    )
    category.to_csv(PROCESSED_DIR / "category_performance.csv", index=False)

    max_date = completed["order_date"].max()
    rfm = (
        completed.groupby(["customer_id", "segment"])
        .agg(
            recency=("order_date", lambda x: (max_date - x.max()).days),
            frequency=("order_id", "count"),
            monetary=("total_amount", "sum"),
            avg_order_value=("total_amount", "mean"),
            category_diversity=("category", "nunique"),
        )
        .reset_index()
    )
    rfm.to_csv(PROCESSED_DIR / "customer_rfm.csv", index=False)

    print("  Wrote: monthly_revenue.csv")
    print("  Wrote: category_performance.csv")
    print("  Wrote: customer_rfm.csv")
    print("[Pandas ETL] Done.")


if __name__ == "__main__":
    if SPARK_AVAILABLE:
        try:
            run_spark_etl()
        except Exception as e:
            print(f"[Spark] Failed: {e}\nFalling back to pandas ETL...")
            run_pandas_etl()
    else:
        print("[Spark] PySpark not installed. Running pandas ETL.")
        run_pandas_etl()
