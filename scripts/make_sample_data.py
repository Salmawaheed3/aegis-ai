"""Generate the deterministic demo sales dataset (documents/sales_2026.csv)."""
import csv
import random
from pathlib import Path

random.seed(42)
OUT = Path(__file__).resolve().parents[1] / "documents" / "sales_2026.csv"
PRODUCTS = {"Smart POS": 1800, "Cloud Inventory": 950, "Analytics Suite": 2400}
# monthly growth multipliers per region per quarter (Q1, Q2, Q3)
REGION_TREND = {"Riyadh": (1.00, 1.08, 1.18), "Jeddah": (1.00, 1.02, 1.03), "Dammam": (1.00, 0.98, 0.80)}
PRODUCT_TREND = {"Smart POS": (1.0, 1.0, 0.97), "Cloud Inventory": (1.0, 1.05, 1.08), "Analytics Suite": (1.0, 1.15, 1.35)}
BASE_UNITS = {"Riyadh": 60, "Jeddah": 45, "Dammam": 35}

rows = []
for m in range(1, 10):
    q = (m - 1) // 3
    for region, rt in REGION_TREND.items():
        for product, price in PRODUCTS.items():
            units = round(BASE_UNITS[region] * rt[q] * PRODUCT_TREND[product][q] * random.uniform(0.93, 1.07))
            rows.append({"month": f"2026-{m:02d}", "region": region, "product": product,
                         "units": units, "revenue": units * price})

OUT.parent.mkdir(exist_ok=True)
with open(OUT, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["month", "region", "product", "units", "revenue"])
    w.writeheader()
    w.writerows(rows)
print(f"wrote {len(rows)} rows to {OUT}")
