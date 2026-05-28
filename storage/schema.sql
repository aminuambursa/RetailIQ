-- RetailIQ Star Schema
-- Star schema: one fact table surrounded by dimension tables.
-- This is the standard pattern for analytical databases (data warehouses).

-- ── DIMENSION: Customers ─────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS dim_customers (
    customer_id   TEXT PRIMARY KEY,
    name          TEXT NOT NULL,
    email         TEXT UNIQUE,
    country       TEXT,
    city          TEXT,
    segment       TEXT,           -- VIP / Regular / Occasional / At-Risk
    registered_at DATE,
    age           INTEGER,
    gender        TEXT
);

-- ── DIMENSION: Products ──────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS dim_products (
    product_id  TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    category    TEXT,
    price       REAL,
    cost        REAL,
    stock       INTEGER,
    supplier    TEXT,
    weight_kg   REAL
);

-- ── DIMENSION: Dates (pre-computed calendar) ─────────────────────────────────
-- Pre-populating a date dimension lets analysts query by week/month/quarter
-- without recalculating every time.
CREATE TABLE IF NOT EXISTS dim_dates (
    date_key    TEXT PRIMARY KEY,   -- "2024-01-15"
    year        INTEGER,
    quarter     INTEGER,
    month       INTEGER,
    month_name  TEXT,
    week        INTEGER,
    day_of_week INTEGER,            -- 0=Mon ... 6=Sun
    is_weekend  INTEGER,            -- 0 or 1
    is_holiday  INTEGER             -- 0 or 1 (simplified)
);

-- ── FACT: Orders ─────────────────────────────────────────────────────────────
-- The fact table stores measurable business events (transactions).
-- Foreign keys link to the dimension tables.
CREATE TABLE IF NOT EXISTS fact_orders (
    order_id       TEXT PRIMARY KEY,
    customer_id    TEXT REFERENCES dim_customers(customer_id),
    product_id     TEXT REFERENCES dim_products(product_id),
    date_key       TEXT REFERENCES dim_dates(date_key),
    quantity       INTEGER,
    unit_price     REAL,
    discount       REAL,
    total_amount   REAL,
    status         TEXT,
    payment_method TEXT,
    channel        TEXT
);

-- ── ANALYTICS VIEWS ──────────────────────────────────────────────────────────
-- Views are saved queries — they look like tables but are computed on the fly.
-- This saves analysts from writing complex JOINs every time.

CREATE VIEW IF NOT EXISTS v_monthly_revenue AS
    SELECT
        d.year,
        d.month,
        d.month_name,
        SUM(f.total_amount)  AS revenue,
        COUNT(f.order_id)    AS order_count,
        COUNT(DISTINCT f.customer_id) AS unique_customers
    FROM fact_orders f
    JOIN dim_dates d ON f.date_key = d.date_key
    WHERE f.status = 'Completed'
    GROUP BY d.year, d.month, d.month_name
    ORDER BY d.year, d.month;

CREATE VIEW IF NOT EXISTS v_customer_ltv AS
    SELECT
        c.customer_id,
        c.name,
        c.segment,
        c.country,
        COUNT(f.order_id)           AS total_orders,
        SUM(f.total_amount)         AS lifetime_value,
        AVG(f.total_amount)         AS avg_order_value,
        MAX(f.date_key)             AS last_order_date,
        MIN(f.date_key)             AS first_order_date
    FROM dim_customers c
    LEFT JOIN fact_orders f ON c.customer_id = f.customer_id
    GROUP BY c.customer_id, c.name, c.segment, c.country;

CREATE VIEW IF NOT EXISTS v_product_performance AS
    SELECT
        p.product_id,
        p.name,
        p.category,
        p.price,
        COUNT(f.order_id)       AS times_ordered,
        SUM(f.quantity)         AS total_units_sold,
        SUM(f.total_amount)     AS total_revenue,
        AVG(f.discount)         AS avg_discount
    FROM dim_products p
    LEFT JOIN fact_orders f ON p.product_id = f.product_id
    GROUP BY p.product_id, p.name, p.category, p.price;
