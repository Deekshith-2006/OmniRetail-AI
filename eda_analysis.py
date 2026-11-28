
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Project paths
RAW_DIR = Path("data/raw")
REPORT_DIR = Path("reports")
CHART_DIR = REPORT_DIR / "charts"

CHART_DIR.mkdir(parents=True, exist_ok=True)

# Load original datasets
click = pd.read_csv(RAW_DIR / "aiml_ecommerce_clickstream.csv")
reviews = pd.read_csv(RAW_DIR / "aiml_product_reviews.csv")

# Convert date columns
click["date"] = pd.to_datetime(click["date"], errors="coerce")
reviews["review_date"] = pd.to_datetime(
    reviews["review_date"], errors="coerce"
)

# --------------------------------------------------
# 1. PURCHASE LABEL AGREEMENT
# --------------------------------------------------
print("\n--- Purchase label comparison ---")
print(pd.crosstab(click["purchase_made"], click["label_purchased"]))
print(
    "Labels identical:",
    click["purchase_made"].equals(click["label_purchased"])
)

# --------------------------------------------------
# 2. PURCHASE RATE BY CATEGORY
# --------------------------------------------------
category_rate = (
    click.groupby("category")["purchase_made"]
    .mean()
    .sort_values(ascending=False) * 100
)

plt.figure(figsize=(10, 6))
category_rate.plot(kind="bar")
plt.title("Purchase Rate by Product Category")
plt.ylabel("Purchase Rate (%)")
plt.xlabel("Category")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig(CHART_DIR / "purchase_rate_by_category.png", dpi=150)
plt.close()

# --------------------------------------------------
# 3. SESSION COUNT OVER TIME
# --------------------------------------------------
daily_sessions = click.groupby("date").size().sort_index()

plt.figure(figsize=(12, 5))
daily_sessions.plot()
plt.title("Daily E-commerce Sessions")
plt.xlabel("Date")
plt.ylabel("Number of Sessions")
plt.tight_layout()
plt.savefig(CHART_DIR / "daily_sessions.png", dpi=150)
plt.close()

# --------------------------------------------------
# 4. REVENUE BY CATEGORY
# --------------------------------------------------
revenue = (
    click.groupby("category")["order_value_inr"]
    .sum()
    .sort_values(ascending=False)
)

plt.figure(figsize=(10, 6))
revenue.plot(kind="bar")
plt.title("Revenue by Category")
plt.ylabel("Revenue (INR)")
plt.xlabel("Category")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig(CHART_DIR / "revenue_by_category.png", dpi=150)
plt.close()

# --------------------------------------------------
# 5. PURCHASE RATE BY DEVICE
# --------------------------------------------------
device_rate = click.groupby("device")["purchase_made"].mean() * 100

plt.figure(figsize=(7, 5))
device_rate.plot(kind="bar")
plt.title("Purchase Rate by Device")
plt.ylabel("Purchase Rate (%)")
plt.xlabel("Device")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(CHART_DIR / "purchase_rate_by_device.png", dpi=150)
plt.close()

# --------------------------------------------------
# 6. PRODUCT RATINGS DISTRIBUTION
# --------------------------------------------------
plt.figure(figsize=(8, 5))
reviews["rating"].value_counts().sort_index().plot(kind="bar")
plt.title("Product Rating Distribution")
plt.xlabel("Rating")
plt.ylabel("Number of Reviews")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(CHART_DIR / "rating_distribution.png", dpi=150)
plt.close()

# --------------------------------------------------
# 7. SENTIMENT DISTRIBUTION
# --------------------------------------------------
sentiment_counts = reviews["sentiment"].value_counts()

plt.figure(figsize=(7, 5))
sentiment_counts.plot(kind="bar")
plt.title("Customer Review Sentiment Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Number of Reviews")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(CHART_DIR / "sentiment_distribution.png", dpi=150)
plt.close()

# --------------------------------------------------
# 8. SAVE ANALYSIS TABLES
# --------------------------------------------------
category_rate.to_csv(REPORT_DIR / "category_purchase_rates.csv")
revenue.to_csv(REPORT_DIR / "category_revenue.csv")
device_rate.to_csv(REPORT_DIR / "device_purchase_rates.csv")
sentiment_counts.to_csv(REPORT_DIR / "sentiment_counts.csv")

# --------------------------------------------------
# SUMMARY
# --------------------------------------------------
print("\n--- Category Purchase Rate (%) ---")
print(category_rate.round(2))

print("\n--- Revenue by Category (INR) ---")
print(revenue.round(2))

print("\n--- Purchase Rate by Device (%) ---")
print(device_rate.round(2))

print("\n--- Review Sentiment Counts ---")
print(sentiment_counts)

print("\nEDA COMPLETED!")
print(f"Charts saved in: {CHART_DIR}")
print(f"Tables saved in: {REPORT_DIR}")
