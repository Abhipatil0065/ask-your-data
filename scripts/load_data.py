"""Load the Olist Brazilian E-Commerce CSV dataset into PostgreSQL.

Reads CSV files from a ``data/`` folder, creates tables with proper types,
primary keys, and foreign keys, loads the data, and creates a read-only
database user that the agent uses to execute generated SQL.

Usage::

    python -m scripts.load_data

Environment variables (see ``.env.example``): POSTGRES_* for the admin
connection and READONLY_DB_* for the read-only user.

The CSV files are NOT committed to the repository. Download them from Kaggle
(Brazilian E-Commerce Public Dataset by Olist) and place them in ``data/``
before running this script. See README.md for details.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import psycopg2
from psycopg2.extras import execute_values
from dotenv import load_dotenv

# Mapping: table name -> (CSV filename, column order for insert)
# Column order must match the DDL column order below.
TABLE_CSV_MAP: Dict[str, Tuple[str, List[str]]] = {
    "product_category_name_translation": (
        "olist_product_category_name_translation.csv",
        ["product_category_name", "product_category_name_english"],
    ),
    "customers": (
        "olist_customers_dataset.csv",
        ["customer_id", "customer_unique_id", "customer_zip_code_prefix",
         "customer_city", "customer_state"],
    ),
    "orders": (
        "olist_orders_dataset.csv",
        ["order_id", "customer_id", "order_status",
         "order_purchase_timestamp", "order_approved_at",
         "order_delivered_carrier_date", "order_delivered_customer_date",
         "order_estimated_delivery_date"],
    ),
    "products": (
        "olist_products_dataset.csv",
        ["product_id", "product_category_name", "product_name_length",
         "product_description_length", "product_photos_qty", "product_weight_g",
         "product_length_cm", "product_height_cm", "product_width_cm"],
    ),
    "sellers": (
        "olist_sellers_dataset.csv",
        ["seller_id", "seller_zip_code_prefix", "seller_city", "seller_state"],
    ),
    "order_items": (
        "olist_order_items_dataset.csv",
        ["order_id", "order_item_id", "product_id", "seller_id",
         "shipping_limit_date", "price", "freight_value"],
    ),
    "order_payments": (
        "olist_order_payments_dataset.csv",
        ["order_id", "payment_sequential", "payment_type",
         "payment_installments", "payment_value"],
    ),
    "order_reviews": (
        "olist_order_reviews_dataset.csv",
        ["review_id", "order_id", "review_score", "review_comment_title",
         "review_comment_message", "review_creation_date", "review_answer_timestamp"],
    ),
    "geolocation": (
        "olist_geolocation_dataset.csv",
        ["geolocation_zip_code_prefix", "geolocation_lat", "geolocation_lng",
         "geolocation_city", "geolocation_state"],
    ),
}

# Load order matters: referenced tables must exist before referencing ones.
LOAD_ORDER: List[str] = [
    "product_category_name_translation",
    "customers",
    "orders",
    "products",
    "sellers",
    "order_items",
    "order_payments",
    "order_reviews",
    "geolocation",
]

DDL_STATEMENTS: List[str] = [
    """
    CREATE TABLE IF NOT EXISTS product_category_name_translation (
        product_category_name text PRIMARY KEY,
        product_category_name_english text NOT NULL
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS customers (
        customer_id text PRIMARY KEY,
        customer_unique_id text NOT NULL,
        customer_zip_code_prefix integer,
        customer_city text,
        customer_state text
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS orders (
        order_id text PRIMARY KEY,
        customer_id text NOT NULL REFERENCES customers(customer_id),
        order_status text NOT NULL,
        order_purchase_timestamp timestamptz NOT NULL,
        order_approved_at timestamptz,
        order_delivered_carrier_date timestamptz,
        order_delivered_customer_date timestamptz,
        order_estimated_delivery_date timestamptz
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS products (
        product_id text PRIMARY KEY,
        product_category_name text NOT NULL
            REFERENCES product_category_name_translation(product_category_name),
        product_name_length integer,
        product_description_length integer,
        product_photos_qty integer,
        product_weight_g integer,
        product_length_cm numeric,
        product_height_cm numeric,
        product_width_cm numeric
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS sellers (
        seller_id text PRIMARY KEY,
        seller_zip_code_prefix integer,
        seller_city text,
        seller_state text
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS order_items (
        order_id text NOT NULL REFERENCES orders(order_id),
        order_item_id integer NOT NULL,
        product_id text NOT NULL REFERENCES products(product_id),
        seller_id text NOT NULL REFERENCES sellers(seller_id),
        shipping_limit_date timestamptz NOT NULL,
        price numeric NOT NULL,
        freight_value numeric NOT NULL,
        PRIMARY KEY (order_id, order_item_id)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS order_payments (
        order_id text NOT NULL REFERENCES orders(order_id),
        payment_sequential integer NOT NULL,
        payment_type text NOT NULL,
        payment_installments integer NOT NULL,
        payment_value numeric NOT NULL,
        PRIMARY KEY (order_id, payment_sequential)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS order_reviews (
        review_id text PRIMARY KEY,
        order_id text NOT NULL REFERENCES orders(order_id),
        review_score integer NOT NULL,
        review_comment_title text,
        review_comment_message text,
        review_creation_date timestamptz NOT NULL,
        review_answer_timestamp timestamptz
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS geolocation (
        id SERIAL PRIMARY KEY,
        geolocation_zip_code_prefix integer NOT NULL,
        geolocation_lat numeric NOT NULL,
        geolocation_lng numeric NOT NULL,
        geolocation_city text NOT NULL,
        geolocation_state text NOT NULL
    );
    """,
]

# Helpful indexes for the analytical queries the agent generates.
INDEX_STATEMENTS: List[str] = [
    "CREATE INDEX IF NOT EXISTS idx_orders_customer_id ON orders(customer_id);",
    "CREATE INDEX IF NOT EXISTS idx_orders_purchase_ts ON orders(order_purchase_timestamp);",
    "CREATE INDEX IF NOT EXISTS idx_orders_status ON orders(order_status);",
    "CREATE INDEX IF NOT EXISTS idx_order_items_order_id ON order_items(order_id);",
    "CREATE INDEX IF NOT EXISTS idx_order_items_product_id ON order_items(product_id);",
    "CREATE INDEX IF NOT EXISTS idx_order_items_seller_id ON order_items(seller_id);",
    "CREATE INDEX IF NOT EXISTS idx_order_payments_order_id ON order_payments(order_id);",
    "CREATE INDEX IF NOT EXISTS idx_order_reviews_order_id ON order_reviews(order_id);",
    "CREATE INDEX IF NOT EXISTS idx_order_reviews_score ON order_reviews(review_score);",
    "CREATE INDEX IF NOT EXISTS idx_products_category ON products(product_category_name);",
    "CREATE INDEX IF NOT EXISTS idx_geolocation_zip ON geolocation(geolocation_zip_code_prefix);",
]


@dataclass(frozen=True)
class DbConfig:
    """PostgreSQL connection configuration."""

    host: str
    port: int
    dbname: str
    user: str
    password: str

    @classmethod
    def from_env(cls, prefix: str = "POSTGRES_") -> "DbConfig":
        return cls(
            host=os.environ[f"{prefix}HOST"],
            port=int(os.environ[f"{prefix}PORT"]),
            dbname=os.environ[f"{prefix}DB"],
            user=os.environ[f"{prefix}USER"],
            password=os.environ[f"{prefix}PASSWORD"],
        )

    def connect(self) -> psycopg2.extensions.connection:
        return psycopg2.connect(
            host=self.host,
            port=self.port,
            dbname=self.dbname,
            user=self.user,
            password=self.password,
        )


def _naive_to_none(value) -> Optional[object]:
    """Convert pandas NaN/NaT to None so psycopg2 stores SQL NULL."""
    import math

    if value is None:
        return None
    # floats: math.isnan raises on non-float, so guard with isinstance first.
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def _dataframe_rows(df) -> List[Tuple]:
    """Convert a pandas DataFrame to a list of tuples with None for missing values."""
    return [
        tuple(_naive_to_none(v) for v in row)
        for row in df.itertuples(index=False, name=None)
    ]


def create_schema(conn: psycopg2.extensions.connection) -> None:
    """Create all tables and indexes (idempotent)."""
    with conn:
        with conn.cursor() as cur:
            for ddl in DDL_STATEMENTS:
                cur.execute(ddl)
            for idx in INDEX_STATEMENTS:
                cur.execute(idx)
    print("Schema created (tables + indexes).")


def load_table(
    conn: psycopg2.extensions.connection,
    table: str,
    csv_path: Path,
    columns: List[str],
) -> int:
    """Load one CSV file into its table using COPY for speed.

    Returns the number of rows inserted.
    """
    import pandas as pd

    df = pd.read_csv(csv_path, dtype=str)
    # Keep only the columns we load, in DDL order. Missing CSV columns -> None.
    for col in columns:
        if col not in df.columns:
            df[col] = None
    df = df[columns]

    # Parse timestamp-like columns so Postgres receives proper timestamps.
    for col in columns:
        if "timestamp" in col or "date" in col:
            df[col] = pd.to_datetime(df[col], errors="coerce")

    rows = _dataframe_rows(df)
    if not rows:
        print(f"  {table}: no rows to load.")
        return 0

    col_list = ", ".join(columns)
    values_template = ", ".join(["%s"] * len(columns))
    sql = f"INSERT INTO {table} ({col_list}) VALUES {values_template}"

    with conn:
        with conn.cursor() as cur:
            execute_values(cur, sql, rows, page_size=1000)
    print(f"  {table}: loaded {len(rows)} rows.")
    return len(rows)


def create_readonly_user(
    admin_conn: psycopg2.extensions.connection,
    readonly_user: str,
    readonly_password: str,
) -> None:
    """Create (or update) the read-only user and grant SELECT on all tables."""
    # autocommit required for CREATE USER
    admin_conn.autocommit = True
    with admin_conn.cursor() as cur:
        cur.execute(
            "SELECT 1 FROM pg_roles WHERE rolname = %s", (readonly_user,)
        )
        exists = cur.fetchone() is not None
        if not exists:
            cur.execute(
                "CREATE USER %s WITH PASSWORD %%s",
                (readonly_user, readonly_password),
            )
        else:
            cur.execute(
                "ALTER USER %s WITH PASSWORD %%s",
                (readonly_user, readonly_password),
            )
        cur.execute("GRANT USAGE ON SCHEMA public TO %s", (readonly_user,))
        cur.execute(
            "GRANT SELECT ON ALL TABLES IN SCHEMA public TO %s", (readonly_user,)
        )
        cur.execute(
            "ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT SELECT TO %s",
            (readonly_user,),
        )
    admin_conn.autocommit = False
    print(f"Read-only user '{readonly_user}' configured with SELECT on all tables.")


def verify_load(conn: psycopg2.extensions.connection) -> None:
    """Print row counts per table as a sanity check."""
    with conn.cursor() as cur:
        for table, _ in TABLE_CSV_MAP.values():
            # table key is the dict key; map back via reverse lookup
            pass
        for table in LOAD_ORDER:
            cur.execute(f"SELECT COUNT(*) FROM {table}")
            count = cur.fetchone()[0]
            print(f"  {table}: {count} rows")


def main() -> int:
    load_dotenv()

    data_dir = Path(os.environ.get("DATA_DIR", "data"))
    if not data_dir.is_absolute():
        data_dir = Path.cwd() / data_dir

    missing = [f for f, _ in TABLE_CSV_MAP.values() if not (data_dir / f).exists()]
    if missing:
        print(f"ERROR: missing CSV files in {data_dir}: {missing}")
        print("Download the Olist dataset from Kaggle and place CSVs in data/. "
              "See README.md.")
        return 1

    config = DbConfig.from_env()
    conn = config.connect()
    try:
        create_schema(conn)
        counts: Dict[str, int] = {}
        for table in LOAD_ORDER:
            csv_name, columns = TABLE_CSV_MAP[table]
            counts[table] = load_table(conn, table, data_dir / csv_name, columns)

        readonly_cfg = DbConfig(
            host=os.environ.get("READONLY_DB_HOST", config.host),
            port=int(os.environ.get("READONLY_DB_PORT", config.port)),
            dbname=os.environ.get("READONLY_DB_NAME", config.dbname),
            user=os.environ["READONLY_DB_USER"],
            password=os.environ["READONLY_DB_PASSWORD"],
        )
        create_readonly_user(
            conn,
            readonly_cfg.user,
            readonly_cfg.password,
        )
        verify_load(conn)
    finally:
        conn.close()

    total = sum(counts.values())
    print(f"\nLoad complete. Total rows loaded: {total}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
