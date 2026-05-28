"""
RetailIQ Streamlit Dashboard.

Run with: streamlit run dashboard/app.py

Pages:
  1. Overview    — KPIs, revenue trend, top categories
  2. Customers   — Segments, RFM scatter, churn risk table
  3. Products    — Category breakdown, top products, NoSQL filter
  4. Predictions — Live ML prediction forms (churn, forecast, segment)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RetailIQ Intelligence",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Data loaders (cached for performance) ────────────────────────────────────
@st.cache_data
def load_monthly_revenue():
    p = Path("data/processed/monthly_revenue.csv")
    return pd.read_csv(p) if p.exists() else pd.DataFrame()

@st.cache_data
def load_category_perf():
    p = Path("data/processed/category_performance.csv")
    return pd.read_csv(p) if p.exists() else pd.DataFrame()

@st.cache_data
def load_segments():
    p = Path("data/processed/customer_segments.csv")
    return pd.read_csv(p) if p.exists() else pd.DataFrame()

@st.cache_data
def load_churn():
    p = Path("data/processed/churn_scores.csv")
    return pd.read_csv(p) if p.exists() else pd.DataFrame()

@st.cache_data
def load_feature_importance():
    p = Path("data/processed/feature_importance.csv")
    return pd.read_csv(p) if p.exists() else pd.DataFrame()

@st.cache_data
def load_orders():
    p = Path("data/raw/orders.csv")
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


def get_sql_stats():
    try:
        from storage.sql_store import get_summary_stats
        return get_summary_stats()
    except Exception:
        return {}


# ── Sidebar navigation ────────────────────────────────────────────────────────
st.sidebar.image("https://img.icons8.com/color/96/shopping-cart.png", width=60)
st.sidebar.title("RetailIQ")
st.sidebar.caption("E-Commerce Intelligence Platform")
page = st.sidebar.radio(
    "Navigate",
    ["Overview", "Customer Segments", "Product Analytics", "ML Predictions"],
    index=0,
)


# ═════════════════════════════════════════════════════════════════════════════
# PAGE 1: OVERVIEW
# ═════════════════════════════════════════════════════════════════════════════
if page == "Overview":
    st.title("Business Overview")
    st.caption("Key performance indicators and revenue trends")

    stats = get_sql_stats()

    # KPI cards
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Total Revenue",      f"${stats.get('total_revenue', 0):,.0f}")
    col2.metric("Completed Orders",   f"{stats.get('completed_orders', 0):,}")
    col3.metric("Active Customers",   f"{stats.get('active_customers', 0):,}")
    col4.metric("Avg Order Value",    f"${stats.get('avg_order_value', 0):,.2f}")
    col5.metric("Products in Catalog", f"{stats.get('total_products', 0):,}")

    st.divider()

    # Revenue trend
    monthly = load_monthly_revenue()
    if not monthly.empty:
        monthly["period"] = monthly["year"].astype(str) + "-" + monthly["month"].astype(str).str.zfill(2)
        fig = px.area(
            monthly, x="period", y="revenue",
            title="Monthly Revenue Trend",
            labels={"revenue": "Revenue ($)", "period": "Month"},
            color_discrete_sequence=["#636EFA"],
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

        col_a, col_b = st.columns(2)
        with col_a:
            fig2 = px.bar(monthly, x="period", y="order_count",
                          title="Orders per Month", color_discrete_sequence=["#EF553B"])
            st.plotly_chart(fig2, use_container_width=True)
        with col_b:
            fig3 = px.line(monthly, x="period", y="unique_customers",
                           title="Unique Customers per Month", markers=True,
                           color_discrete_sequence=["#00CC96"])
            st.plotly_chart(fig3, use_container_width=True)

    # Category performance
    cat = load_category_perf()
    if not cat.empty:
        st.subheader("Revenue by Category")
        fig4 = px.bar(
            cat.head(10), x="revenue", y="category", orientation="h",
            title="Top 10 Categories by Revenue", color="revenue",
            color_continuous_scale="Blues",
        )
        fig4.update_layout(yaxis={"categoryorder": "total ascending"}, showlegend=False)
        st.plotly_chart(fig4, use_container_width=True)


# ═════════════════════════════════════════════════════════════════════════════
# PAGE 2: CUSTOMER SEGMENTS
# ═════════════════════════════════════════════════════════════════════════════
elif page == "Customer Segments":
    st.title("Customer Intelligence")
    st.caption("RFM segmentation and churn analysis")

    segments = load_segments()
    churn    = load_churn()

    if not segments.empty:
        # Segment distribution
        seg_counts = segments["cluster_name"].value_counts().reset_index()
        seg_counts.columns = ["Segment", "Count"]

        col1, col2 = st.columns(2)
        with col1:
            fig = px.pie(seg_counts, values="Count", names="Segment",
                         title="Customer Segments", hole=0.4,
                         color_discrete_sequence=px.colors.qualitative.Set2)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.subheader("Segment Summary")
            summary = (
                segments.groupby("cluster_name")
                .agg(
                    customers=("customer_id", "count"),
                    avg_recency=("recency", "mean"),
                    avg_frequency=("frequency", "mean"),
                    avg_monetary=("monetary", "mean"),
                )
                .round(1)
                .reset_index()
            )
            st.dataframe(summary, use_container_width=True)

        # RFM 3D scatter
        st.subheader("RFM Scatter (Frequency vs Monetary vs Recency)")
        sample = segments.sample(min(2000, len(segments)), random_state=42)
        fig2 = px.scatter(
            sample, x="frequency", y="monetary", color="cluster_name",
            size="avg_order_value", size_max=15,
            hover_data=["customer_id", "recency"],
            title="Customer Segments — RFM Space",
            labels={"frequency": "Frequency (orders)", "monetary": "Lifetime Value ($)"},
            color_discrete_sequence=px.colors.qualitative.Set1,
        )
        st.plotly_chart(fig2, use_container_width=True)

    # Churn risk table
    if not churn.empty:
        st.subheader("High-Risk Customers (Churn Probability > 70%)")
        high_risk = churn[churn["churn_probability"] > 0.7].sort_values(
            "churn_probability", ascending=False
        ).head(50)
        if not high_risk.empty:
            st.dataframe(
                high_risk[["customer_id", "segment", "recency", "frequency",
                            "monetary", "churn_probability"]].style.background_gradient(
                    subset=["churn_probability"], cmap="Reds"
                ),
                use_container_width=True,
            )
        else:
            st.info("No high-risk customers found.")


# ═════════════════════════════════════════════════════════════════════════════
# PAGE 3: PRODUCT ANALYTICS
# ═════════════════════════════════════════════════════════════════════════════
elif page == "Product Analytics":
    st.title("Product Analytics")
    st.caption("Category performance and catalog insights")

    cat = load_category_perf()
    if not cat.empty:
        col1, col2 = st.columns(2)

        with col1:
            fig = px.bar(
                cat, x="category", y="revenue", title="Revenue by Category",
                color="category", color_discrete_sequence=px.colors.qualitative.Pastel,
            )
            fig.update_xaxes(tickangle=45)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            fig2 = px.scatter(
                cat, x="order_count", y="revenue", size="avg_discount",
                text="category", title="Orders vs Revenue (bubble = avg discount)",
                color_discrete_sequence=["#AB63FA"],
            )
            st.plotly_chart(fig2, use_container_width=True)

        st.subheader("Category Details")
        st.dataframe(cat.style.format({
            "revenue": "${:,.0f}", "avg_discount": "{:.1%}"
        }), use_container_width=True)


# ═════════════════════════════════════════════════════════════════════════════
# PAGE 4: ML PREDICTIONS
# ═════════════════════════════════════════════════════════════════════════════
elif page == "ML Predictions":
    st.title("Live ML Predictions")
    st.caption("Use trained models for real-time inference")

    tab1, tab2, tab3 = st.tabs(["Churn Prediction", "Sales Forecast", "Customer Segment"])

    # ── Churn prediction ─────────────────────────────────────────────────────
    with tab1:
        st.subheader("Will this customer churn?")
        st.info("Enter a customer's RFM profile. The model predicts their churn probability.")

        col1, col2 = st.columns(2)
        with col1:
            recency   = st.slider("Recency (days since last order)", 0, 365, 45)
            frequency = st.slider("Frequency (total orders)", 1, 100, 8)
            monetary  = st.number_input("Monetary (lifetime spend $)", 0.0, 100000.0, 1200.0)
        with col2:
            aov = st.number_input("Average Order Value ($)", 0.0, 5000.0, 150.0)
            cat_div = st.slider("Category Diversity (# of categories)", 1, 10, 3)

        if st.button("Predict Churn", type="primary"):
            try:
                from ml.churn_model import predict_churn
                result = predict_churn({
                    "recency": recency, "frequency": frequency, "monetary": monetary,
                    "avg_order_value": aov, "category_diversity": cat_div,
                })
                color = "red" if result["will_churn"] else "green"
                st.markdown(f"### Churn Probability: :{color}[{result['churn_probability']:.1%}]")
                st.metric("Risk Level", result["risk_level"])
                st.metric("Will Churn", "Yes" if result["will_churn"] else "No")

                # Gauge chart
                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=result["churn_probability"] * 100,
                    domain={"x": [0, 1], "y": [0, 1]},
                    title={"text": "Churn Risk"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": "red" if result["will_churn"] else "green"},
                        "steps": [
                            {"range": [0, 40],  "color": "#d4edda"},
                            {"range": [40, 70], "color": "#fff3cd"},
                            {"range": [70, 100],"color": "#f8d7da"},
                        ],
                    }
                ))
                st.plotly_chart(fig, use_container_width=True)
            except FileNotFoundError:
                st.error("Model not trained yet. Run `python ml/churn_model.py` first.")

    # ── Sales forecast ───────────────────────────────────────────────────────
    with tab2:
        st.subheader("Forecast next month's revenue")

        col1, col2 = st.columns(2)
        with col1:
            year  = st.selectbox("Year",  [2024, 2025, 2026], index=1)
            month = st.selectbox("Month", list(range(1, 13)), index=0)
        with col2:
            lag1 = st.number_input("Last month revenue ($)",    0.0, 1e7, 150000.0)
            lag2 = st.number_input("2 months ago revenue ($)",  0.0, 1e7, 130000.0)
            lag3 = st.number_input("3 months ago revenue ($)",  0.0, 1e7, 120000.0)

        if st.button("Forecast Revenue", type="primary"):
            try:
                from ml.sales_forecast import predict_next_month
                result = predict_next_month(year, month, {
                    "revenue_lag1": lag1, "revenue_lag2": lag2, "revenue_lag3": lag3,
                    "revenue_rolling3": (lag1 + lag2 + lag3) / 3,
                    "order_count": 1200, "unique_customers": 700, "avg_order_value": 120,
                })
                st.success(f"Predicted Revenue for {year}-{month:02d}: **${result['predicted_revenue']:,.2f}**")
            except FileNotFoundError:
                st.error("Model not trained yet. Run `python ml/sales_forecast.py` first.")

    # ── Segment assignment ───────────────────────────────────────────────────
    with tab3:
        st.subheader("Assign customer to a segment")

        col1, col2 = st.columns(2)
        with col1:
            s_recency   = st.slider("Recency",   0, 365, 30, key="seg_r")
            s_frequency = st.slider("Frequency", 1, 200, 15, key="seg_f")
            s_monetary  = st.number_input("Monetary ($)", 0.0, 100000.0, 2500.0, key="seg_m")
        with col2:
            s_aov     = st.number_input("Avg Order Value ($)", 0.0, 5000.0, 167.0, key="seg_aov")
            s_cat_div = st.slider("Category Diversity", 1, 10, 5, key="seg_cd")

        if st.button("Classify Segment", type="primary"):
            try:
                from ml.segmentation import predict_segment
                result = predict_segment({
                    "recency": s_recency, "frequency": s_frequency,
                    "monetary": s_monetary, "avg_order_value": s_aov,
                    "category_diversity": s_cat_div,
                })
                st.success(f"Segment: **{result['cluster_name']}** (Cluster {result['cluster']})")
            except FileNotFoundError:
                st.error("Model not trained yet. Run `python ml/segmentation.py` first.")
