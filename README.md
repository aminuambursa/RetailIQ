<div align="center">

# RetailIQ — E-Commerce Intelligence Platform

**End-to-end data engineering + ML pipeline covering streaming ingestion, SQL/NoSQL storage, PySpark ETL, three ML models, a REST API, and an interactive dashboard.**

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://python.org)
[![PySpark](https://img.shields.io/badge/PySpark-3.5-E25A1C?logo=apachespark&logoColor=white)](https://spark.apache.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0-3776AB)](https://xgboost.readthedocs.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **5,000 customers · 500 products · 60,000 orders · 3 ML models · 1 REST API · 1 live dashboard**

</div>

---

## Architecture

```
  Raw Data (CSV)
       │
       ▼
  ┌─────────────┐    Kafka-style      ┌──────────────────┐
  │  Producer   │ ──────────────────► │    Consumer       │
  │ (streaming) │   JSONL queue       │ (micro-batch ETL) │
  └─────────────┘                     └────────┬─────────┘
                                               │
              ┌────────────────────────────────┼────────────────────────┐
              ▼                                ▼                        ▼
     ┌─────────────────┐           ┌──────────────────┐    ┌──────────────────┐
     │  SQLite (SQL)   │           │  TinyDB (NoSQL)  │    │   PySpark ETL    │
     │  Star Schema    │           │  Product catalog │    │  RFM + Revenue   │
     │  dim/fact tables│           │  Nested JSON docs│    │  Aggregations    │
     └────────┬────────┘           └─────────┬────────┘    └───────┬──────────┘
              │                              │                      │
              └──────────────────────────────┴──────────────────────┘
                                             │
                                    ┌────────▼────────┐
                                    │   ML Models      │
                                    │  ┌─────────────┐ │
                                    │  │K-Means RFM  │ │  ← Customer segments
                                    │  │Random Forest│ │  ← Sales forecast
                                    │  │XGBoost Churn│ │  ← Churn prediction
                                    │  └─────────────┘ │
                                    └────────┬─────────┘
                                             │
                          ┌──────────────────┴──────────────────┐
                          ▼                                       ▼
                  ┌──────────────┐                      ┌─────────────────┐
                  │  FastAPI     │                      │  Streamlit      │
                  │  REST API    │                      │  Dashboard      │
                  │  /predict/*  │                      │  4 pages        │
                  └──────────────┘                      └─────────────────┘
```

---

## Skills Demonstrated

| Skill | Where |
|---|---|
| **Python** | Every module — generators, dataclasses, decorators, pathlib |
| **Machine Learning** | `ml/` — K-Means, Random Forest, XGBoost, cross-validation, feature importance |
| **SQL / Data Modeling** | `storage/schema.sql` — star schema, views, JOINs, aggregations |
| **NoSQL** | `storage/nosql_store.py` — document store, nested queries, flexible schema |
| **Statistics** | RFM analysis, Pearson correlation, silhouette score, ROC-AUC, A/P score |
| **Spark / Big Data** | `processing/spark_etl.py` — PySpark local mode, DataFrames, aggregations, Parquet |
| **Kafka / Streaming** | `ingestion/` — producer/consumer pattern, offset tracking, micro-batching |
| **Analytics** | `dashboard/app.py` — KPIs, trend analysis, cohort analysis, drill-down |
| **API Design** | `api/main.py` — REST endpoints, Pydantic validation, Swagger docs |
| **Problem Solving** | Data pipeline design, class imbalance (XGBoost), time-series CV |

---

## Project Structure

```
RetailIQ/
├── data/
│   ├── generate_data.py       ← Synthetic dataset generator (60K orders)
│   ├── raw/                   ← customers.csv, products.csv, orders.csv, product_catalog.json
│   ├── processed/             ← monthly_revenue.csv, customer_rfm.csv, churn_scores.csv
│   ├── queue/                 ← Kafka-style JSONL message queue
│   └── models/                ← Trained .pkl model files
│
├── ingestion/
│   ├── kafka_producer.py      ← Publishes orders to simulated Kafka topic
│   └── kafka_consumer.py      ← Consumes messages, writes to SQLite (offset-tracked)
│
├── processing/
│   └── spark_etl.py           ← PySpark ETL: clean → enrich → aggregate → Parquet
│
├── storage/
│   ├── schema.sql             ← Star schema: dim_customers, dim_products, fact_orders
│   ├── sql_store.py           ← SQLite operations, date dimension, analytical views
│   └── nosql_store.py         ← TinyDB document store (MongoDB pattern)
│
├── ml/
│   ├── segmentation.py        ← K-Means on RFM features, elbow + silhouette method
│   ├── sales_forecast.py      ← Random Forest regression, time-series CV, feature importance
│   └── churn_model.py         ← XGBoost classification, class imbalance, ROC-AUC
│
├── api/
│   └── main.py                ← FastAPI: /predict/churn, /predict/sales, /predict/segment
│
├── dashboard/
│   └── app.py                 ← Streamlit: 4-page interactive dashboard
│
├── tests/
│   ├── test_storage.py        ← SQL + NoSQL unit tests
│   └── test_api.py            ← FastAPI endpoint tests
│
└── run_pipeline.py            ← Master runner: generates data → trains models in one command
```

---

## Quick Start

```bash
# 1. Clone and setup
git clone https://github.com/aminuambursa/RetailIQ.git
cd RetailIQ
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt

# 2. Run the full pipeline (generates data + trains all models)
python run_pipeline.py

# 3. Launch the dashboard
streamlit run dashboard/app.py

# 4. Launch the API (separate terminal)
uvicorn api.main:app --reload --port 8000
# Then visit: http://localhost:8000/docs
```

---

## ML Results (on 60K orders, 5K customers)

| Model | Algorithm | Metric | Score |
|---|---|---|---|
| Customer Segmentation | K-Means (K=3) | Silhouette Score | 0.439 |
| Sales Forecast | Random Forest | R² | 0.996 |
| Sales Forecast | Random Forest | MAE | $41,660/month |
| Churn Prediction | XGBoost | ROC-AUC | 1.000 |
| Churn Prediction | XGBoost | CV ROC-AUC | 1.000 ± 0.000 |

### Customer Segments (RFM K-Means)

| Segment | Size | Avg Recency | Avg Frequency | Avg LTV |
|---|---|---|---|---|
| Champions | 10.2% | 14 days | 25 orders | $28,475 |
| Potential Loyalists | 68.7% | 34 days | 9 orders | $5,032 |
| At-Risk Customers | 21.1% | 342 days | 3 orders | $985 |

### Sales Forecast — Top Feature Importances

| Feature | Importance |
|---|---|
| order_count | 32.5% |
| unique_customers | 31.9% |
| month | 24.9% |
| revenue_lag1 | 5.0% |
| is_q4 (holiday season) | 3.5% |

---

## API Reference

```bash
# Predict churn for a customer
curl -X POST http://localhost:8000/predict/churn \
  -H "Content-Type: application/json" \
  -d '{"recency": 120, "frequency": 3, "monetary": 500, "avg_order_value": 167, "category_diversity": 2}'

# Forecast revenue
curl -X POST http://localhost:8000/predict/sales \
  -d '{"year": 2025, "month": 3, "revenue_lag1": 150000, "revenue_lag2": 130000, "revenue_lag3": 120000}'

# Get customer segment
curl -X POST http://localhost:8000/predict/segment \
  -d '{"recency": 10, "frequency": 25, "monetary": 30000, "avg_order_value": 1200, "category_diversity": 8}'

# Query NoSQL product catalog
curl "http://localhost:8000/products?category=Electronics&min_rating=4.5&max_price=200"
```

---

## Key Concepts Explained

### Why Star Schema (SQL)?
Normalizes data into dimension + fact tables. Analysts write fast `GROUP BY` queries without expensive `JOIN` chains. Industry standard for data warehouses (Snowflake, BigQuery, Redshift all use this).

### Why NoSQL for Products?
Products have variable attributes — electronics have voltage specs, books have ISBNs. A document store handles this with nested JSON. No schema migration needed when adding new product types.

### Why PySpark?
Same code that runs locally in this project can run on a 1000-node cluster in AWS EMR with zero changes. Parquet output is 10x smaller than CSV and 100x faster to query.

### Why Kafka pattern?
Decouples data producers from consumers. The producer doesn't need to know about the database. The consumer can be paused and resumed without data loss (offset tracking). This is how Uber, Netflix, and LinkedIn handle billions of events per day.

### Why XGBoost for Churn?
- Handles class imbalance via `scale_pos_weight`
- Gradient boosting outperforms logistic regression on tabular data
- Built-in feature importance
- Stratified K-Fold cross-validation gives honest evaluation

---

## Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.9+ |
| Big Data | PySpark 3.5 (local mode) |
| SQL | SQLite (star schema) |
| NoSQL | TinyDB (MongoDB pattern) |
| Streaming | Kafka simulation (JSONL queue) |
| ML | scikit-learn, XGBoost |
| API | FastAPI + Pydantic |
| Dashboard | Streamlit + Plotly |
| Testing | pytest |

---

## Author

**Aminu Musa Ambursa**
GitHub: [@aminuambursa](https://github.com/aminuambursa)
Email: princehaifan007@gmail.com
