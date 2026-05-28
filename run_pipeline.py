"""
RetailIQ Master Pipeline Runner.

Runs the full end-to-end data pipeline in sequence:
  1. Generate synthetic data (60K orders, 5K customers, 500 products)
  2. Initialize SQL database (star schema)
  3. Load SQL storage (ETL into SQLite)
  4. Load NoSQL catalog (product documents into TinyDB)
  5. Run Kafka producer (publish orders to message queue)
  6. Run Kafka consumer (read from queue into DB)
  7. Run ETL (Spark or pandas)
  8. Train ML models (segmentation, forecast, churn)

After this completes:
  - Open Streamlit:  streamlit run dashboard/app.py
  - Open FastAPI:    uvicorn api.main:app --reload
"""

import time
from pathlib import Path


def step(n: int, name: str):
    print(f"\n{'='*60}")
    print(f" STEP {n}: {name}")
    print(f"{'='*60}")


def main():
    start = time.time()

    # ── Step 1: Generate data ─────────────────────────────────────────────────
    step(1, "Generate synthetic data")
    from data.generate_data import main as generate
    generate()

    # ── Step 2: Initialize SQL schema ────────────────────────────────────────
    step(2, "Initialize SQL database (star schema)")
    from storage.sql_store import init_database
    init_database()

    # ── Step 3: Load SQL storage ─────────────────────────────────────────────
    step(3, "Load data into SQLite")
    from storage.sql_store import load_csv_to_sql
    raw = Path("data/raw")
    load_csv_to_sql(raw / "customers.csv", raw / "products.csv", raw / "orders.csv")

    # ── Step 4: Load NoSQL catalog ───────────────────────────────────────────
    step(4, "Load product catalog into NoSQL store (TinyDB)")
    from storage.nosql_store import load_catalog, get_catalog_stats
    load_catalog()
    print("  Stats:", get_catalog_stats())

    # ── Step 5: Kafka producer ───────────────────────────────────────────────
    step(5, "Kafka producer: publish orders to message queue")
    from ingestion.kafka_producer import produce
    produce(batch_size=60000)

    # ── Step 6: Kafka consumer ───────────────────────────────────────────────
    step(6, "Kafka consumer: read from queue and write to SQL")
    from ingestion.kafka_consumer import consume
    consume(max_messages=60000)

    # ── Step 7: ETL ──────────────────────────────────────────────────────────
    step(7, "ETL pipeline (Spark or pandas fallback)")
    try:
        from processing.spark_etl import run_spark_etl
        run_spark_etl()
    except Exception as e:
        print(f"  Spark ETL failed ({e}), using pandas fallback...")
        from processing.spark_etl import run_pandas_etl
        run_pandas_etl()

    # ── Step 8: Train ML models ──────────────────────────────────────────────
    step(8, "Train ML models")

    print("\n  [8a] Customer segmentation (K-Means)...")
    from ml.segmentation import train_segmentation
    seg_result = train_segmentation()
    print(f"  Silhouette: {seg_result['silhouette']:.4f} | Best K: {seg_result['best_k']}")

    print("\n  [8b] Sales forecast (Random Forest)...")
    from ml.sales_forecast import train_forecast_model
    fc_result = train_forecast_model()
    print(f"  R²={fc_result['metrics']['r2']:.4f} | MAE=${fc_result['metrics']['mae']:,.0f}")

    print("\n  [8c] Churn prediction (XGBoost)...")
    from ml.churn_model import train_churn_model
    churn_result = train_churn_model()
    print(f"  ROC-AUC: {churn_result['roc_auc']:.4f}")

    # ── Done ──────────────────────────────────────────────────────────────────
    elapsed = time.time() - start
    print(f"\n{'='*60}")
    print(f" PIPELINE COMPLETE in {elapsed:.1f}s")
    print(f"{'='*60}")
    print("\nWhat's next:")
    print("  Dashboard:  streamlit run dashboard/app.py")
    print("  API server: uvicorn api.main:app --reload --port 8000")
    print("  API docs:   http://localhost:8000/docs")


if __name__ == "__main__":
    main()
