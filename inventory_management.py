
# inventory_management.py

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --------------------------------------------------
# 1. Load Demand Forecast
# --------------------------------------------------

FORECAST_PATH = "reports/forecasting/category_forecast_summary.csv"

forecast_df = pd.read_csv(FORECAST_PATH)

forecast_df["forecasted_30_day_demand"] = pd.to_numeric(
    forecast_df["forecasted_30_day_demand"],
    errors="coerce"
)

forecast_df = forecast_df.dropna(
    subset=["category", "forecasted_30_day_demand"]
)

# --------------------------------------------------
# 2. Calculate Demand Metrics
# --------------------------------------------------

forecast_df["daily_demand"] = (
    forecast_df["forecasted_30_day_demand"] / 30
)

forecast_df["forecasted_7_day_demand"] = (
    forecast_df["daily_demand"] * 7
)

forecast_df["forecasted_14_day_demand"] = (
    forecast_df["daily_demand"] * 14
)

# --------------------------------------------------
# 3. Simulate Inventory Stock
# --------------------------------------------------
# The original dataset does not contain actual stock quantities.
# Therefore, stock levels are simulated for this prototype.
# Random seed makes the simulation reproducible.

np.random.seed(42)

simulated_coverage_days = np.random.randint(
    5, 46, size=len(forecast_df)
)

forecast_df["simulated_current_stock"] = np.maximum(
    1,
    np.ceil(
        forecast_df["daily_demand"]
        * simulated_coverage_days
    )
).astype(int)

# --------------------------------------------------
# 4. Define Inventory Status
# --------------------------------------------------

def determine_inventory_status(row):

    stock = row["simulated_current_stock"]
    demand_7_days = row["forecasted_7_day_demand"]
    demand_14_days = row["forecasted_14_day_demand"]

    if stock <= demand_7_days:
        return "Critical"

    elif stock <= demand_14_days:
        return "Low Stock"

    else:
        return "Normal"


forecast_df["inventory_status"] = forecast_df.apply(
    determine_inventory_status,
    axis=1
)

# --------------------------------------------------
# 5. Reorder Recommendation
# --------------------------------------------------

# Target inventory coverage: 30 days

forecast_df["target_stock_30_days"] = np.ceil(
    forecast_df["forecasted_30_day_demand"]
).astype(int)

forecast_df["suggested_reorder_quantity"] = np.maximum(
    forecast_df["target_stock_30_days"]
    - forecast_df["simulated_current_stock"],
    0
).astype(int)

# --------------------------------------------------
# 6. Generate Alerts
# --------------------------------------------------

def generate_inventory_alert(row):

    status = row["inventory_status"]

    if status == "Critical":
        return "URGENT REORDER - Critical inventory"

    elif status == "Low Stock":
        return "REORDER ALERT - Low inventory"

    elif row["suggested_reorder_quantity"] > 0:
        return "Stock replenishment recommended"

    else:
        return "Inventory sufficient"


forecast_df["inventory_alert"] = forecast_df.apply(
    generate_inventory_alert,
    axis=1
)

# --------------------------------------------------
# 7. Display Inventory Report
# --------------------------------------------------

print("\n" + "=" * 75)
print("OMNIRETAIL AI - INVENTORY MANAGEMENT & STOCK ALERT SYSTEM")
print("=" * 75)

display_columns = [
    "category",
    "forecasted_30_day_demand",
    "forecasted_7_day_demand",
    "simulated_current_stock",
    "inventory_status",
    "suggested_reorder_quantity",
    "inventory_alert"
]

print("\nINVENTORY STATUS REPORT:\n")

print(
    forecast_df[display_columns]
    .sort_values(
        by="forecasted_30_day_demand",
        ascending=False
    )
    .round(2)
    .to_string(index=False)
)

# --------------------------------------------------
# 8. Summary
# --------------------------------------------------

critical_count = (
    forecast_df["inventory_status"] == "Critical"
).sum()

low_stock_count = (
    forecast_df["inventory_status"] == "Low Stock"
).sum()

normal_count = (
    forecast_df["inventory_status"] == "Normal"
).sum()

total_reorder_quantity = (
    forecast_df["suggested_reorder_quantity"].sum()
)

print("\n" + "-" * 75)
print("INVENTORY SUMMARY")
print("-" * 75)

print(f"Total Categories: {len(forecast_df)}")
print(f"Critical Categories: {critical_count}")
print(f"Low Stock Categories: {low_stock_count}")
print(f"Normal Categories: {normal_count}")
print(f"Total Suggested Reorder Quantity: {total_reorder_quantity}")

# --------------------------------------------------
# 9. Save Report
# --------------------------------------------------

os.makedirs("reports/inventory", exist_ok=True)
os.makedirs("reports/charts", exist_ok=True)

report_path = "reports/inventory/inventory_status_report.csv"

forecast_df.to_csv(
    report_path,
    index=False
)

print(f"\nInventory report saved: {report_path}")

# --------------------------------------------------
# 10. Inventory Visualization
# --------------------------------------------------

plot_df = forecast_df.sort_values(
    by="forecasted_30_day_demand",
    ascending=True
)

plt.figure(figsize=(12, 7))

plt.barh(
    plot_df["category"],
    plot_df["simulated_current_stock"],
    label="Simulated Current Stock"
)

plt.plot(
    plot_df["category"],
    plot_df["forecasted_30_day_demand"],
    marker="o",
    label="Forecasted 30-Day Demand"
)

plt.title("Inventory Stock vs Forecasted 30-Day Demand")
plt.xlabel("Units")
plt.ylabel("Product Category")
plt.legend()
plt.tight_layout()

chart_path = "reports/charts/inventory_status.png"

plt.savefig(
    chart_path,
    dpi=300
)

plt.close()

print(f"Inventory chart saved: {chart_path}")

# --------------------------------------------------
# 11. MLflow Tracking
# --------------------------------------------------

try:

    import mlflow

    mlflow.set_experiment("OmniRetail_Inventory_Management")

    with mlflow.start_run(
        run_name="Inventory_Alert_and_Reorder_System"
    ):

        mlflow.log_param(
            "inventory_method",
            "Forecast-Based Simulated Inventory"
        )

        mlflow.log_param(
            "target_stock_coverage_days",
            30
        )

        mlflow.log_param(
            "critical_threshold_days",
            7
        )

        mlflow.log_param(
            "low_stock_threshold_days",
            14
        )

        mlflow.log_metric(
            "critical_categories",
            int(critical_count)
        )

        mlflow.log_metric(
            "low_stock_categories",
            int(low_stock_count)
        )

        mlflow.log_metric(
            "normal_categories",
            int(normal_count)
        )

        mlflow.log_metric(
            "total_reorder_quantity",
            int(total_reorder_quantity)
        )

        mlflow.log_artifact(report_path)
        mlflow.log_artifact(chart_path)

        print("\nMLflow inventory tracking completed.")

except Exception as e:

    print(f"\nMLflow tracking warning: {e}")

# --------------------------------------------------
# 12. Completion
# --------------------------------------------------

print("\n" + "=" * 75)
print("INVENTORY MANAGEMENT MODULE FINISHED!")
print("=" * 75)
