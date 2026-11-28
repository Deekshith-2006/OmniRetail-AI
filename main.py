
# main.py

from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

# --------------------------------------------------
# 1. Project Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(
    title="OmniRetail AI API",
    description=(
        "API for purchase analytics, demand forecasting, "
        "dynamic pricing, and inventory management."
    ),
    version="1.0.0"
)

# Enable dashboard access during development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --------------------------------------------------
# 2. Helper Function
# --------------------------------------------------

def load_csv(relative_path: str) -> pd.DataFrame:

    file_path = BASE_DIR / relative_path

    if not file_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Report file not found: {relative_path}"
        )

    try:
        return pd.read_csv(file_path)

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error reading report: {str(e)}"
        )


def dataframe_to_records(df: pd.DataFrame):
    # Replace NaN/Infinity values so API output is valid JSON
    clean_df = df.astype(object).where(pd.notna(df), None)
    return clean_df.to_dict(orient="records")


# --------------------------------------------------
# 3. Root Endpoint
# --------------------------------------------------

@app.get("/")
def home():

    return {
        "project": "OmniRetail AI",
        "message": "Retail analytics and AI API is running",
        "version": "1.0.0",
        "available_endpoints": [
            "/health",
            "/api/pricing",
            "/api/forecast/summary",
            "/api/forecast/daily",
            "/api/inventory",
            "/api/inventory/alerts",
            "/docs"
        ]
    }


# --------------------------------------------------
# 4. Health Check
# --------------------------------------------------

@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "service": "OmniRetail AI API"
    }


# --------------------------------------------------
# 5. Dynamic Pricing Endpoint
# --------------------------------------------------

@app.get("/api/pricing")
def get_pricing(category: str = None):

    df = load_csv(
        "reports/pricing/dynamic_pricing_recommendations.csv"
    )

    if category:
        df = df[
            df["category"].str.lower() == category.lower()
        ]

    return {
        "module": "Dynamic Pricing",
        "total_categories": len(df),
        "data": dataframe_to_records(df)
    }


# --------------------------------------------------
# 6. Demand Forecast Summary Endpoint
# --------------------------------------------------

@app.get("/api/forecast/summary")
def get_forecast_summary(category: str = None):

    df = load_csv(
        "reports/forecasting/category_forecast_summary.csv"
    )

    if category:
        df = df[
            df["category"].str.lower() == category.lower()
        ]

    return {
        "module": "Demand Forecasting",
        "forecast_period": "30 days",
        "total_categories": len(df),
        "data": dataframe_to_records(df)
    }


# --------------------------------------------------
# 7. Daily Demand Forecast Endpoint
# --------------------------------------------------

@app.get("/api/forecast/daily")
def get_daily_forecast(category: str = None):

    df = load_csv(
        "reports/forecasting/future_demand_forecast.csv"
    )

    if category:
        df = df[
            df["category"].str.lower() == category.lower()
        ]

    return {
        "module": "Daily Demand Forecast",
        "forecast_dates": (
            "2024-12-30 to 2025-01-28"
        ),
        "total_records": len(df),
        "data": dataframe_to_records(df)
    }


# --------------------------------------------------
# 8. Inventory Endpoint
# --------------------------------------------------

@app.get("/api/inventory")
def get_inventory(category: str = None):

    df = load_csv(
        "reports/inventory/inventory_status_report.csv"
    )

    if category:
        df = df[
            df["category"].str.lower() == category.lower()
        ]

    return {
        "module": "Inventory Management",
        "total_categories": len(df),
        "inventory_is_simulated": True,
        "data": dataframe_to_records(df)
    }


# --------------------------------------------------
# 9. Inventory Alerts Endpoint
# --------------------------------------------------

@app.get("/api/inventory/alerts")
def get_inventory_alerts():

    df = load_csv(
        "reports/inventory/inventory_status_report.csv"
    )

    alerts = df[
        df["inventory_status"].isin(["Critical", "Low Stock"])
        | (df["suggested_reorder_quantity"] > 0)
    ]

    return {
        "module": "Inventory Alerts",
        "alert_count": len(alerts),
        "data": dataframe_to_records(alerts)
    }


# --------------------------------------------------
# 10. Purchase Model Results Endpoint
# --------------------------------------------------

@app.get("/api/purchase-model/results")
def get_purchase_model_results():

    df = load_csv(
        "reports/purchase_model_results.csv"
    )

    return {
        "module": "Purchase Prediction Model Evaluation",
        "data": dataframe_to_records(df)
    }


# --------------------------------------------------
# 11. Project Summary Endpoint
# --------------------------------------------------

@app.get("/api/summary")
def get_project_summary():

    pricing = load_csv(
        "reports/pricing/dynamic_pricing_recommendations.csv"
    )

    forecast = load_csv(
        "reports/forecasting/category_forecast_summary.csv"
    )

    inventory = load_csv(
        "reports/inventory/inventory_status_report.csv"
    )

    purchase_results = load_csv(
        "reports/purchase_model_results.csv"
    )

    return {
        "project": "OmniRetail AI",
        "modules": {
            "purchase_prediction": {
                "status": "completed",
                "models_evaluated": len(purchase_results)
            },
            "demand_forecasting": {
                "status": "completed",
                "categories": len(forecast)
            },
            "dynamic_pricing": {
                "status": "completed",
                "categories": len(pricing)
            },
            "inventory_management": {
                "status": "completed",
                "categories": len(inventory),
                "simulated_stock": True
            }
        }
    }
