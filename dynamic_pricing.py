
# dynamic_pricing.py

import os
import pandas as pd
import matplotlib.pyplot as plt

# --------------------------------------------------
# 1. Load Dataset
# --------------------------------------------------

DATA_PATH = "data/raw/aiml_ecommerce_clickstream.csv"

df = pd.read_csv(DATA_PATH)

df["order_value_inr"] = pd.to_numeric(
    df["order_value_inr"], errors="coerce"
)

df["purchase_made"] = pd.to_numeric(
    df["purchase_made"], errors="coerce"
)

df["discount_applied"] = pd.to_numeric(
    df["discount_applied"], errors="coerce"
)

df = df.dropna(
    subset=["category", "order_value_inr", "purchase_made", "discount_applied"]
)

# --------------------------------------------------
# 2. Calculate Category-Level Pricing Statistics
# --------------------------------------------------

category_stats = df.groupby("category").agg(
    avg_order_value=("order_value_inr", "mean"),
    median_order_value=("order_value_inr", "median"),
    purchase_rate=("purchase_made", "mean"),
    discount_rate=("discount_applied", "mean"),
    sessions=("purchase_made", "count")
).reset_index()

overall_purchase_rate = df["purchase_made"].mean()
overall_discount_rate = df["discount_applied"].mean()

# --------------------------------------------------
# 3. Dynamic Pricing Recommendation Rules
# --------------------------------------------------

def recommend_price(row):

    purchase_rate = row["purchase_rate"]
    discount_rate = row["discount_rate"]

    # Strong conversion with relatively low discount usage
    if (
        purchase_rate >= overall_purchase_rate + 0.04
        and discount_rate <= overall_discount_rate
    ):
        adjustment = 0.03
        strategy = "Premium Price Test"

    # Weak conversion with relatively high discount usage
    elif (
        purchase_rate <= overall_purchase_rate - 0.03
        and discount_rate >= overall_discount_rate
    ):
        adjustment = -0.03
        strategy = "Promotional Price Test"

    # Weak conversion and low discount usage
    elif purchase_rate <= overall_purchase_rate - 0.03:
        adjustment = -0.02
        strategy = "Competitive Price Test"

    # Good conversion but high discount usage
    elif (
        purchase_rate >= overall_purchase_rate
        and discount_rate > overall_discount_rate
    ):
        adjustment = 0.00
        strategy = "Review Discount Strategy"

    else:
        adjustment = 0.00
        strategy = "Maintain Current Pricing"

    return adjustment, strategy


category_stats["price_adjustment"], category_stats["strategy"] = zip(
    *category_stats.apply(recommend_price, axis=1)
)

# --------------------------------------------------
# 4. Generate Recommended Price Values
# --------------------------------------------------

category_stats["recommended_order_value"] = (
    category_stats["avg_order_value"]
    * (1 + category_stats["price_adjustment"])
)

category_stats["estimated_price_change_inr"] = (
    category_stats["recommended_order_value"]
    - category_stats["avg_order_value"]
)

category_stats["price_adjustment_percent"] = (
    category_stats["price_adjustment"] * 100
)

# --------------------------------------------------
# 5. Display Results
# --------------------------------------------------

print("\n" + "=" * 70)
print("OMNIRETAIL AI - DYNAMIC PRICING RECOMMENDATIONS")
print("=" * 70)

print(f"\nOverall Purchase Rate: {overall_purchase_rate:.2%}")
print(f"Overall Discount Rate: {overall_discount_rate:.2%}")

print("\nCATEGORY-LEVEL PRICING RECOMMENDATIONS:\n")

display_columns = [
    "category",
    "avg_order_value",
    "purchase_rate",
    "discount_rate",
    "price_adjustment_percent",
    "recommended_order_value",
    "strategy"
]

print(
    category_stats[display_columns]
    .round(2)
    .to_string(index=False)
)

# --------------------------------------------------
# 6. Save Recommendation Results
# --------------------------------------------------

os.makedirs("reports/pricing", exist_ok=True)
os.makedirs("reports/charts", exist_ok=True)

output_path = "reports/pricing/dynamic_pricing_recommendations.csv"

category_stats.to_csv(output_path, index=False)

print(f"\nRecommendations saved to: {output_path}")

# --------------------------------------------------
# 7. Visualization
# --------------------------------------------------

plt.figure(figsize=(12, 7))

plt.bar(
    category_stats["category"],
    category_stats["avg_order_value"],
    label="Current Average Order Value"
)

plt.plot(
    category_stats["category"],
    category_stats["recommended_order_value"],
    marker="o",
    label="Recommended Order Value"
)

plt.title("Dynamic Pricing Recommendations by Product Category")
plt.xlabel("Product Category")
plt.ylabel("Order Value (INR)")
plt.xticks(rotation=45, ha="right")
plt.legend()
plt.tight_layout()

chart_path = "reports/charts/dynamic_pricing_recommendations.png"

plt.savefig(chart_path, dpi=300)
plt.close()

print(f"Pricing chart saved to: {chart_path}")

# --------------------------------------------------
# 8. MLflow Tracking
# --------------------------------------------------

try:
    import mlflow

    mlflow.set_experiment("OmniRetail_Dynamic_Pricing")

    with mlflow.start_run(run_name="Category_Pricing_Recommendations"):

        mlflow.log_param("pricing_method", "Rule-Based Recommendation")
        mlflow.log_param("maximum_adjustment", "3 percent")
        mlflow.log_param("categories_analyzed", len(category_stats))

        mlflow.log_metric(
            "overall_purchase_rate",
            overall_purchase_rate
        )

        mlflow.log_metric(
            "overall_discount_rate",
            overall_discount_rate
        )

        mlflow.log_artifact(output_path)
        mlflow.log_artifact(chart_path)

        print("\nMLflow tracking completed successfully.")

except Exception as e:
    print(f"\nMLflow tracking warning: {e}")

# --------------------------------------------------
# 9. Completion
# --------------------------------------------------

print("\n" + "=" * 70)
print("DYNAMIC PRICING MODULE FINISHED!")
print("=" * 70)
