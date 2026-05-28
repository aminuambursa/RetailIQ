"""
NoSQL document store using TinyDB (MongoDB-compatible API pattern).

WHY NoSQL for products?
Product data is variable — electronics have voltage specs, clothing has sizes,
books have ISBNs. A relational table would need dozens of nullable columns.
A document store handles this naturally with nested JSON.

TinyDB API mirrors MongoDB:
  MongoDB:  db.products.find({"category": "Electronics"})
  TinyDB:   Product.find(category="Electronics")
"""

import json
from pathlib import Path
from typing import Optional
from tinydb import TinyDB, Query

DB_PATH      = Path(__file__).parent.parent / "data" / "nosql_store.json"
CATALOG_PATH = Path(__file__).parent.parent / "data" / "raw" / "product_catalog.json"


def get_db() -> TinyDB:
    return TinyDB(DB_PATH)


def load_catalog() -> None:
    """Load JSON product catalog into TinyDB."""
    with open(CATALOG_PATH) as f:
        products = json.load(f)

    db = get_db()
    db.drop_table("products")
    db.table("products").insert_multiple(products)
    print(f"Loaded {len(products)} products into NoSQL store.")
    db.close()


def find_products(
    category: Optional[str] = None,
    min_rating: Optional[float] = None,
    tag: Optional[str] = None,
    max_price: Optional[float] = None,
) -> list[dict]:
    """
    Query products with flexible filters.

    This shows the power of NoSQL — we can query nested fields like
    ratings.average or tags (a list) without schema changes.
    """
    db    = get_db()
    table = db.table("products")
    Item  = Query()

    results = table.all()

    if category:
        results = [r for r in results if r.get("category") == category]
    if min_rating:
        results = [r for r in results if r.get("ratings", {}).get("average", 0) >= min_rating]
    if tag:
        results = [r for r in results if tag in r.get("tags", [])]
    if max_price:
        results = [r for r in results if r.get("price", 0) <= max_price]

    db.close()
    return results


def get_product(product_id: str) -> Optional[dict]:
    db     = get_db()
    table  = db.table("products")
    Item   = Query()
    result = table.get(Item.product_id == product_id)
    db.close()
    return result


def upsert_product(product: dict) -> None:
    db    = get_db()
    table = db.table("products")
    Item  = Query()
    table.upsert(product, Item.product_id == product["product_id"])
    db.close()


def get_catalog_stats() -> dict:
    db    = get_db()
    table = db.table("products")
    all_products = table.all()
    db.close()

    if not all_products:
        return {}

    categories = {}
    for p in all_products:
        cat = p.get("category", "Unknown")
        categories[cat] = categories.get(cat, 0) + 1

    ratings = [p.get("ratings", {}).get("average", 0) for p in all_products]
    return {
        "total_products":      len(all_products),
        "category_breakdown":  categories,
        "avg_rating":          round(sum(ratings) / len(ratings), 2),
    }


if __name__ == "__main__":
    load_catalog()
    stats = get_catalog_stats()
    print("NoSQL catalog stats:", stats)

    print("\nElectronics with rating >= 4.5:")
    results = find_products(category="Electronics", min_rating=4.5)
    for p in results[:3]:
        print(f"  {p['product_id']}: {p['name']} | ${p['price']} | ★{p['ratings']['average']}")
