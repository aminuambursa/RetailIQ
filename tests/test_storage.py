"""
Unit tests for the storage layer.
Run with: pytest tests/ -v
"""

import sqlite3
import pytest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))


def test_sql_connection():
    from storage.sql_store import get_connection
    conn = get_connection()
    assert conn is not None
    conn.close()


def test_sql_init_creates_tables():
    from storage.sql_store import init_database, get_connection
    init_database()
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT name FROM sqlite_master WHERE type='table'")
    tables = {row[0] for row in cur.fetchall()}
    conn.close()
    assert "dim_customers" in tables
    assert "dim_products" in tables
    assert "fact_orders" in tables
    assert "dim_dates" in tables


def test_date_dimension_range():
    from storage.sql_store import _build_date_dimension
    df = _build_date_dimension("2024-01-01", "2024-03-31")
    assert len(df) == 91  # Jan(31) + Feb(29 in 2024) + Mar(31)
    assert df["is_weekend"].isin([0, 1]).all()


def test_nosql_catalog_ops():
    from storage.nosql_store import get_catalog_stats, get_db

    db = get_db()
    table = db.table("products")
    table.truncate()
    table.insert_multiple([
        {"product_id": "TEST001", "category": "Electronics", "price": 99.99,
         "ratings": {"average": 4.5}, "tags": ["sale"]},
        {"product_id": "TEST002", "category": "Books", "price": 15.00,
         "ratings": {"average": 3.8}, "tags": ["new"]},
    ])
    db.close()

    stats = get_catalog_stats()
    assert stats["total_products"] == 2
    assert "Electronics" in stats["category_breakdown"]


def test_nosql_filter():
    from storage.nosql_store import find_products
    results = find_products(category="Electronics")
    assert all(r["category"] == "Electronics" for r in results)
