"""
RetailIQ FastAPI prediction server.

Exposes three ML models as REST endpoints:
  POST /predict/churn      — predict if a customer will churn
  POST /predict/sales      — forecast revenue for a given month
  POST /predict/segment    — assign a customer to an RFM segment
  GET  /stats              — real-time KPIs from SQLite
  GET  /products           — query product catalog from NoSQL store
  GET  /health             — service health check

Run with: uvicorn api.main:app --reload --port 8000
Test with: http://localhost:8000/docs  (auto-generated Swagger UI)
"""

import sys
from pathlib import Path

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional

from ml.churn_model import predict_churn
from ml.sales_forecast import predict_next_month
from ml.segmentation import predict_segment
from storage.sql_store import get_summary_stats, query as sql_query
from storage.nosql_store import find_products, get_product

app = FastAPI(
    title="RetailIQ Intelligence API",
    description="ML-powered e-commerce analytics: churn prediction, sales forecasting, customer segmentation",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Pydantic request/response schemas ────────────────────────────────────────
# Pydantic validates incoming JSON automatically. If a required field is missing
# or the wrong type, FastAPI returns a 422 error with a clear message.

class CustomerFeatures(BaseModel):
    recency:            float = Field(..., description="Days since last purchase", ge=0)
    frequency:          int   = Field(..., description="Total number of orders", ge=0)
    monetary:           float = Field(..., description="Total lifetime spend", ge=0)
    avg_order_value:    float = Field(..., description="Average order value", ge=0)
    category_diversity: int   = Field(1,   description="Number of different categories purchased", ge=1)

class ChurnResponse(BaseModel):
    churn_probability: float
    will_churn:        bool
    risk_level:        str

class SegmentResponse(BaseModel):
    cluster:      int
    cluster_name: str

class SalesForecastRequest(BaseModel):
    year:               int   = Field(..., ge=2020, le=2030)
    month:              int   = Field(..., ge=1, le=12)
    order_count:        int   = Field(1000, ge=0)
    unique_customers:   int   = Field(500,  ge=0)
    avg_order_value:    float = Field(100.0, ge=0)
    revenue_lag1:       float = Field(0.0)
    revenue_lag2:       float = Field(0.0)
    revenue_lag3:       float = Field(0.0)
    revenue_rolling3:   float = Field(0.0)

class SalesForecastResponse(BaseModel):
    year:              int
    month:             int
    predicted_revenue: float


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
def health_check():
    return {"status": "ok", "service": "RetailIQ API"}


@app.get("/stats")
def get_stats():
    """Return live KPIs from the SQLite database."""
    try:
        return get_summary_stats()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/churn", response_model=ChurnResponse)
def churn_prediction(features: CustomerFeatures):
    """
    Predict whether a customer will churn.

    Send a customer's RFM metrics and get back:
    - churn_probability: 0.0 (definitely stays) to 1.0 (definitely churns)
    - will_churn: True/False at 0.5 threshold
    - risk_level: Low / Medium / High
    """
    try:
        result = predict_churn(features.model_dump())
        return result
    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="Churn model not trained. Run ml/churn_model.py first."
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/sales", response_model=SalesForecastResponse)
def sales_forecast(req: SalesForecastRequest):
    """
    Forecast monthly revenue for a target year/month.

    Provide recent lag features (last 3 months' revenue) for best accuracy.
    """
    try:
        recent = req.model_dump()
        result = predict_next_month(req.year, req.month, recent)
        return result
    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="Forecast model not trained. Run ml/sales_forecast.py first."
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/segment", response_model=SegmentResponse)
def customer_segment(features: CustomerFeatures):
    """Assign a customer to an RFM cluster (segment)."""
    try:
        result = predict_segment(features.model_dump())
        return result
    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="Segmentation model not trained. Run ml/segmentation.py first."
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/products")
def get_products(
    category:   Optional[str]   = Query(None),
    min_rating: Optional[float] = Query(None, ge=0, le=5),
    tag:        Optional[str]   = Query(None),
    max_price:  Optional[float] = Query(None, ge=0),
):
    """Query the NoSQL product catalog with flexible filters."""
    try:
        results = find_products(category=category, min_rating=min_rating,
                                tag=tag, max_price=max_price)
        return {"count": len(results), "products": results[:50]}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/products/{product_id}")
def get_single_product(product_id: str):
    """Get a single product document from NoSQL store."""
    product = get_product(product_id)
    if not product:
        raise HTTPException(status_code=404, detail=f"Product {product_id} not found")
    return product


@app.get("/revenue/monthly")
def monthly_revenue():
    """Return monthly revenue trend from SQL view."""
    try:
        df = sql_query("SELECT * FROM v_monthly_revenue")
        return df.to_dict(orient="records")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/customers/top")
def top_customers(limit: int = Query(10, ge=1, le=100)):
    """Return top customers by lifetime value."""
    try:
        df = sql_query(
            f"SELECT * FROM v_customer_ltv ORDER BY lifetime_value DESC LIMIT {limit}"
        )
        return df.to_dict(orient="records")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
