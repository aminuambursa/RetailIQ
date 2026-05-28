"""
Synthetic e-commerce data generator.

Generates realistic data with embedded patterns that ML models can learn:
- High-value customers who buy frequently (VIP segment)
- Seasonal spikes (Dec/Nov/July)
- Churn signals (declining purchase frequency)
"""

import random
import json
import pandas as pd
import numpy as np
from faker import Faker
from datetime import datetime, timedelta
from pathlib import Path

fake = Faker()
random.seed(42)
np.random.seed(42)

# ── CONFIG ────────────────────────────────────────────────────────────────────
N_CUSTOMERS = 5_000
N_PRODUCTS  = 500
N_ORDERS    = 60_000
START_DATE  = datetime(2023, 1, 1)
END_DATE    = datetime(2024, 12, 31)
RAW_DIR     = Path(__file__).parent / "raw"
RAW_DIR.mkdir(exist_ok=True)

CATEGORIES = {
    "Electronics":    (50, 1500),
    "Clothing":       (10, 200),
    "Home & Kitchen": (15, 500),
    "Books":          (5, 60),
    "Sports":         (20, 400),
    "Beauty":         (8, 150),
    "Toys":           (10, 100),
    "Food & Grocery": (3, 80),
    "Automotive":     (20, 600),
    "Garden":         (15, 300),
}

CUSTOMER_SEGMENTS = {
    "VIP":        0.10,  # 10%: high spend, frequent, low churn
    "Regular":    0.50,  # 50%: moderate spend, average frequency
    "Occasional": 0.30,  # 30%: low frequency, price-sensitive
    "At-Risk":    0.10,  # 10%: previously active, now declining
}


def random_date(start: datetime, end: datetime, bias_month: int = None) -> datetime:
    delta = (end - start).days
    day = random.randint(0, delta)
    d = start + timedelta(days=day)
    if bias_month and random.random() < 0.3:
        d = d.replace(month=bias_month, day=random.randint(1, 28))
    return d


def generate_customers() -> pd.DataFrame:
    segments = random.choices(
        list(CUSTOMER_SEGMENTS.keys()),
        weights=list(CUSTOMER_SEGMENTS.values()),
        k=N_CUSTOMERS,
    )
    rows = []
    for i in range(N_CUSTOMERS):
        reg_date = random_date(START_DATE, START_DATE + timedelta(days=180))
        rows.append({
            "customer_id":   f"CUST{i+1:05d}",
            "name":          fake.name(),
            "email":         fake.unique.email(),
            "country":       fake.country(),
            "city":          fake.city(),
            "segment":       segments[i],
            "registered_at": reg_date.strftime("%Y-%m-%d"),
            "age":           random.randint(18, 70),
            "gender":        random.choice(["M", "F", "Other"]),
        })
    return pd.DataFrame(rows)


def generate_products() -> pd.DataFrame:
    rows = []
    for i in range(N_PRODUCTS):
        category = random.choice(list(CATEGORIES.keys()))
        low, high = CATEGORIES[category]
        rows.append({
            "product_id":   f"PROD{i+1:04d}",
            "name":         fake.catch_phrase(),
            "category":     category,
            "price":        round(random.uniform(low, high), 2),
            "cost":         round(random.uniform(low * 0.3, low * 0.7), 2),
            "stock":        random.randint(0, 1000),
            "supplier":     fake.company(),
            "weight_kg":    round(random.uniform(0.1, 20.0), 2),
        })
    return pd.DataFrame(rows)


def generate_orders(customers: pd.DataFrame, products: pd.DataFrame) -> pd.DataFrame:
    """
    Segment-aware order generation so ML models find real signal.

    VIP customers:       high quantity, high-price products, frequent
    Regular customers:   medium quantity, mixed categories
    Occasional:          small orders, price-sensitive (cheap products)
    At-Risk:             orders concentrated in first half of date range
    """
    segment_map = dict(zip(customers["customer_id"], customers["segment"]))
    cust_ids    = customers["customer_id"].tolist()
    prod_ids    = products["product_id"].tolist()
    price_map   = dict(zip(products["product_id"], products["price"]))

    # Weight customer selection by segment (VIPs order more)
    seg_weights = {
        "VIP": 5.0, "Regular": 2.0, "Occasional": 0.8, "At-Risk": 0.5
    }
    weights = [seg_weights[segment_map[c]] for c in cust_ids]

    rows = []
    for i in range(N_ORDERS):
        cust_id  = random.choices(cust_ids, weights=weights)[0]
        segment  = segment_map[cust_id]

        # At-risk customers only ordered in first half
        if segment == "At-Risk":
            end = START_DATE + timedelta(days=365)
        else:
            end = END_DATE

        # Seasonal bias: more orders in November and December
        order_date = random_date(START_DATE, end, bias_month=random.choice([11, 12]))

        # Segment-based quantity and discount
        if segment == "VIP":
            quantity = random.randint(2, 10)
            discount = round(random.uniform(0.0, 0.15), 2)
        elif segment == "Regular":
            quantity = random.randint(1, 5)
            discount = round(random.uniform(0.0, 0.10), 2)
        elif segment == "Occasional":
            quantity = random.randint(1, 3)
            discount = round(random.uniform(0.0, 0.05), 2)
        else:  # At-Risk
            quantity = random.randint(1, 2)
            discount = round(random.uniform(0.0, 0.20), 2)

        prod_id    = random.choice(prod_ids)
        unit_price = price_map[prod_id]
        total      = round(unit_price * quantity * (1 - discount), 2)

        rows.append({
            "order_id":    f"ORD{i+1:07d}",
            "customer_id": cust_id,
            "product_id":  prod_id,
            "order_date":  order_date.strftime("%Y-%m-%d"),
            "quantity":    quantity,
            "unit_price":  unit_price,
            "discount":    discount,
            "total_amount": total,
            "status":      random.choices(
                ["Completed", "Shipped", "Cancelled", "Returned"],
                weights=[0.75, 0.15, 0.07, 0.03]
            )[0],
            "payment_method": random.choice(
                ["Credit Card", "PayPal", "Debit Card", "Bank Transfer"]
            ),
            "channel": random.choice(["Web", "Mobile", "In-Store"]),
        })

    return pd.DataFrame(rows)


def save_product_catalog_nosql(products: pd.DataFrame) -> None:
    """Save products as JSON documents (NoSQL format)."""
    catalog = []
    for _, row in products.iterrows():
        doc = row.to_dict()
        # Enrich with nested structure — this is what NoSQL is good at
        doc["ratings"] = {
            "average": round(random.uniform(2.5, 5.0), 1),
            "count":   random.randint(0, 5000),
            "reviews": [
                {"user": fake.name(), "score": random.randint(1, 5), "text": fake.sentence()}
                for _ in range(random.randint(0, 3))
            ],
        }
        doc["tags"] = random.sample(
            ["sale", "new", "popular", "eco-friendly", "premium", "budget", "limited"],
            k=random.randint(1, 3),
        )
        catalog.append(doc)

    with open(RAW_DIR / "product_catalog.json", "w") as f:
        json.dump(catalog, f, indent=2)
    print(f"  Saved {len(catalog)} product documents -> product_catalog.json")


def main():
    print("Generating synthetic e-commerce data...")

    print("  Generating customers...")
    customers = generate_customers()
    customers.to_csv(RAW_DIR / "customers.csv", index=False)
    print(f"  Saved {len(customers)} customers -> customers.csv")

    print("  Generating products...")
    products = generate_products()
    products.to_csv(RAW_DIR / "products.csv", index=False)
    print(f"  Saved {len(products)} products -> products.csv")

    print("  Generating orders...")
    orders = generate_orders(customers, products)
    orders.to_csv(RAW_DIR / "orders.csv", index=False)
    print(f"  Saved {len(orders)} orders -> orders.csv")

    print("  Saving NoSQL product catalog...")
    save_product_catalog_nosql(products)

    print("\nDataset summary:")
    print(f"  Customers : {len(customers):,}")
    print(f"  Products  : {len(products):,}")
    print(f"  Orders    : {len(orders):,}")
    print(f"  Revenue   : ${orders['total_amount'].sum():,.2f}")
    print(f"  Date range: {orders['order_date'].min()} to {orders['order_date'].max()}")
    print("\nDone. Files saved to data/raw/")


if __name__ == "__main__":
    main()
