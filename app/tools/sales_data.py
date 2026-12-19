"""Structured-data tool. Numbers are computed deterministically with pandas;
the LLM only interprets them and never invents figures (data integrity)."""
from __future__ import annotations

from typing import Any

import pandas as pd

from app.core.config import get_settings
from app.tools.registry import Tool

DATASET_FILE = "sales_2026.csv"


def compute_sales_metrics(*, context: dict[str, Any]) -> dict[str, Any]:
    df = pd.read_csv(get_settings().documents_dir / DATASET_FILE)
    df["quarter"] = df["month"].str.slice(0, 7).map(_quarter)

    by_quarter = df.groupby("quarter")["revenue"].sum().sort_index()
    qoq = (by_quarter.pct_change() * 100).round(1)
    by_region = df.groupby("region")["revenue"].sum().sort_values(ascending=False)
    by_product = df.groupby("product")["revenue"].sum().sort_values(ascending=False)
    region_q = df.pivot_table(index="region", columns="quarter", values="revenue", aggfunc="sum")
    first_q, last_q = region_q.columns[0], region_q.columns[-1]
    region_growth = ((region_q[last_q] / region_q[first_q] - 1) * 100).round(1).sort_values()

    total = float(df["revenue"].sum())

    def share(series):
        return {k: round(float(v) / total * 100, 1) for k, v in series.items()}

    return {
        "dataset": DATASET_FILE,
        "period": f"{df['month'].min()} to {df['month'].max()}",
        "currency": "SAR",
        "total_revenue": int(df["revenue"].sum()),
        "total_units": int(df["units"].sum()),
        "revenue_by_quarter": {k: int(v) for k, v in by_quarter.items()},
        "qoq_growth_pct": {k: float(v) for k, v in qoq.dropna().items()},
        "revenue_by_region": {k: int(v) for k, v in by_region.items()},
        "revenue_by_product": {k: int(v) for k, v in by_product.items()},
        "revenue_share_by_product_pct": share(by_product),
        "revenue_share_by_region_pct": share(by_region),
        "revenue_share_by_quarter_pct": share(by_quarter),
        "software_share_pct": round(float(by_product.drop("Smart POS", errors="ignore").sum()) / total * 100, 1),
        f"region_growth_{first_q}_to_{last_q}_pct": {k: float(v) for k, v in region_growth.items()},
        "monthly_revenue": {k: int(v) for k, v in df.groupby("month")["revenue"].sum().items()},
    }


def _quarter(ym: str) -> str:
    year, month = ym.split("-")
    return f"{year}-Q{(int(month) - 1) // 3 + 1}"


sales_metrics_tool = Tool(
    name="sales_metrics",
    description="Compute revenue/unit metrics, trends and growth from the approved sales dataset.",
    func=compute_sales_metrics,
)
