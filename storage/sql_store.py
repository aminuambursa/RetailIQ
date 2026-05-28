"""
SQL storage layer using SQLite.

WHY SQLite? It's a production-grade SQL database that runs entirely as a
single file — no server to start, perfect for local + portfolio projects.
The same SQL code runs on PostgreSQL/MySQL in production with minimal changes.
"""

import sqlite3
import pandas as pd
from pathlib import Path

DB_PATH     = Path(__file__).parent.parent / "data" / "retailiq.db"
SCHEMA_PATH = Path(__file__).parent / "schema.sql"


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")   # enforce referential integrity
    conn.row_factory = sqlite3.Row             # rows behave like dicts
    return conn


def init_database() -> None:
    """Create all tables and views from schema.sql."""
    conn = get_connection()
    with open(SCHEMA_PATH) as f:
        conn.executescript(f.read())
    conn.commit()
    conn.close()
    print(f"Database initialized at {DB_PATH}")


def _build_date_dimension(start: str, end: str) -> pd.DataFrame:
    """
    Pre-compute every date between start and end as a dimension row.
    This is a classic data warehouse pattern — analysts join on date_key
    to filter by month/quarter/week without string parsing.
    """
    dates = pd.date_range(start=start, end=end, freq="D")
    holiday_months_days = {(1, 1), (12, 25), (12, 26), (7, 4), (11, 11)}

    rows = []
    for d in dates:
        rows.append({
            "date_key":    d.strftime("%Y-%m-%d"),
            "year":        d.year,
            "quarter":     d.quarter,
            "month":       d.month,
            "month_name":  d.strftime("%B"),
            "week":        d.isocalendar().week,
            "day_of_week": d.weekday(),
            "is_weekend":  int(d.weekday() >= 5),
            "is_holiday":  int((d.month, d.day) in holiday_months_days),
        })
    return pd.DataFrame(rows)


def load_csv_to_sql(
    customers_csv: Path,
    products_csv: Path,
    orders_csv: Path,
) -> None:
    """ETL: read CSVs → load into star schema tables."""
    print("Loading data into SQLite...")

    customers = pd.read_csv(customers_csv)
    products  = pd.read_csv(products_csv)
    orders    = pd.read_csv(orders_csv)

    conn = get_connection()

    # 1. Dimension: customers
    customers.to_sql("dim_customers", conn, if_exists="replace", index=False)
    print(f"  dim_customers: {len(customers):,} rows")

    # 2. Dimension: products
    products.to_sql("dim_products", conn, if_exists="replace", index=False)
    print(f"  dim_products:  {len(products):,} rows")

    # 3. Dimension: dates (auto-generated from order date range)
    start_date = orders["order_date"].min()
    end_date   = orders["order_date"].max()
    dim_dates  = _build_date_dimension(start_date, end_date)
    dim_dates.to_sql("dim_dates", conn, if_exists="replace", index=False)
    print(f"  dim_dates:     {len(dim_dates):,} rows")

    # 4. Fact: orders (reference date_key from orders)
    fact = orders.rename(columns={"order_date": "date_key"})
    fact.to_sql("fact_orders", conn, if_exists="replace", index=False)
    print(f"  fact_orders:   {len(fact):,} rows")

    conn.commit()
    conn.close()
    print("Load complete.")


def query(sql: str, params: tuple = ()) -> pd.DataFrame:
    """Run any SQL query and return a DataFrame."""
    conn = get_connection()
    df = pd.read_sql_query(sql, conn, params=params)
    conn.close()
    return df


def get_summary_stats() -> dict:
    """Return high-level business KPIs via SQL aggregations."""
    conn = get_connection()
    cur = conn.cursor()

    stats = {}

    cur.execute("SELECT COUNT(*) FROM fact_orders WHERE status = 'Completed'")
    stats["completed_orders"] = cur.fetchone()[0]

    cur.execute("SELECT SUM(total_amount) FROM fact_orders WHERE status = 'Completed'")
    stats["total_revenue"] = round(cur.fetchone()[0] or 0, 2)

    cur.execute("SELECT COUNT(DISTINCT customer_id) FROM fact_orders")
    stats["active_customers"] = cur.fetchone()[0]

    cur.execute("SELECT AVG(total_amount) FROM fact_orders WHERE status = 'Completed'")
    stats["avg_order_value"] = round(cur.fetchone()[0] or 0, 2)

    cur.execute("SELECT COUNT(*) FROM dim_products")
    stats["total_products"] = cur.fetchone()[0]

    conn.close()
    return stats


if __name__ == "__main__":
    from pathlib import Path
    raw = Path(__file__).parent.parent / "data" / "raw"
    init_database()
    load_csv_to_sql(raw / "customers.csv", raw / "products.csv", raw / "orders.csv")
    print("\nKPIs:", get_summary_stats())
