# ============================================================
# OMNIRETAIL AI - DEMAND FORECASTING
# ============================================================

import os
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

import mlflow
import mlflow.sklearn

warnings.filterwarnings("ignore")

# ------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------

DATA_PATH = "data/raw/aiml_ecommerce_clickstream.csv"

OUTPUT_DIR = "reports/forecasting"
CHART_DIR = "reports/charts"

FORECAST_DAYS = 30
TEST_DAYS = 30

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CHART_DIR, exist_ok=True)

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("OmniRetail_Demand_Forecasting")

print("=" * 65)
print("OMNIRETAIL AI - DEMAND FORECASTING")
print("=" * 65)


# ------------------------------------------------------------
# 2. LOAD DATA
# ------------------------------------------------------------

df = pd.read_csv(DATA_PATH)

df["date"] = pd.to_datetime(df["date"])

print("\nDataset loaded successfully!")
print("Dataset shape:", df.shape)
print("Date range:", df["date"].min(), "to", df["date"].max())


# ------------------------------------------------------------
# 3. CREATE DAILY CATEGORY DEMAND
# ------------------------------------------------------------

daily_demand = (
    df.groupby(["date", "category"])["purchase_made"]
    .sum()
    .reset_index()
)

all_dates = pd.date_range(
    start=df["date"].min(),
    end=df["date"].max(),
    freq="D"
)

categories = sorted(df["category"].unique())

full_index = pd.MultiIndex.from_product(
    [all_dates, categories],
    names=["date", "category"]
)

daily_demand = (
    daily_demand.set_index(["date", "category"])
    .reindex(full_index, fill_value=0)
    .reset_index()
)

daily_demand["demand"] = daily_demand["purchase_made"]

daily_demand = daily_demand[
    ["date", "category", "demand"]
]

print("\nDaily demand created!")
print("Total daily records:", len(daily_demand))
print("Categories:", len(categories))
print("Dates:", len(all_dates))


# ------------------------------------------------------------
# 4. FEATURE ENGINEERING
# ------------------------------------------------------------

def create_features(series, category, dates):

    records = []

    for current_date in dates:

        # Previous day demand
        lag_1 = series.get(
            current_date - pd.Timedelta(days=1), 0
        )

        # Previous week demand
        lag_7 = series.get(
            current_date - pd.Timedelta(days=7), 0
        )

        # Previous 2 weeks
        lag_14 = series.get(
            current_date - pd.Timedelta(days=14), 0
        )

        # Previous 4 weeks
        lag_28 = series.get(
            current_date - pd.Timedelta(days=28), 0
        )

        # Rolling averages using only previous days
        previous_7_days = [
            series.get(
                current_date - pd.Timedelta(days=i), 0
            )
            for i in range(1, 8)
        ]

        previous_28_days = [
            series.get(
                current_date - pd.Timedelta(days=i), 0
            )
            for i in range(1, 29)
        ]

        records.append({
            "date": current_date,
            "category": category,
            "lag_1": lag_1,
            "lag_7": lag_7,
            "lag_14": lag_14,
            "lag_28": lag_28,
            "rolling_mean_7": np.mean(previous_7_days),
            "rolling_mean_28": np.mean(previous_28_days),
            "day_of_week": current_date.dayofweek,
            "day_of_month": current_date.day,
            "month": current_date.month,
            "week_of_year": current_date.isocalendar().week,
        })

    return pd.DataFrame(records)


# Build feature data for every category

feature_frames = []

demand_series = {}

for category in categories:

    category_data = daily_demand[
        daily_demand["category"] == category
    ].copy()

    series = category_data.set_index("date")["demand"]

    demand_series[category] = series.to_dict()

    category_features = create_features(
        series=series.to_dict(),
        category=category,
        dates=all_dates
    )

    category_features["target"] = category_data["demand"].values

    feature_frames.append(category_features)


feature_data = pd.concat(
    feature_frames,
    ignore_index=True
)

print("\nFeature engineering completed!")
print("Feature dataset shape:", feature_data.shape)


# ------------------------------------------------------------
# 5. CHRONOLOGICAL TRAIN-TEST SPLIT
# ------------------------------------------------------------

latest_date = daily_demand["date"].max()

test_start_date = latest_date - pd.Timedelta(
    days=TEST_DAYS - 1
)

train_data = feature_data[
    feature_data["date"] < test_start_date
].copy()

test_data = feature_data[
    feature_data["date"] >= test_start_date
].copy()

print("\nTraining period ends:", test_start_date - pd.Timedelta(days=1))
print("Testing period starts:", test_start_date)
print("Training rows:", len(train_data))
print("Testing rows:", len(test_data))


# ------------------------------------------------------------
# 6. PREPARE MODEL FEATURES
# ------------------------------------------------------------

feature_columns = [
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_28",
    "rolling_mean_7",
    "rolling_mean_28",
    "day_of_week",
    "day_of_month",
    "month",
    "week_of_year",
    "category"
]

X_train = train_data[feature_columns].copy()

X_test = test_data[feature_columns].copy()

y_train = train_data["target"]

y_test = test_data["target"]


# One-hot encode category

X_train = pd.get_dummies(
    X_train,
    columns=["category"]
)

X_test = pd.get_dummies(
    X_test,
    columns=["category"]
)

# Ensure training and testing have identical columns

X_test = X_test.reindex(
    columns=X_train.columns,
    fill_value=0
)


# ------------------------------------------------------------
# 7. TRAIN RANDOM FOREST FORECASTING MODEL
# ------------------------------------------------------------

print("\nTraining Random Forest Demand Forecasting Model...")

model = RandomForestRegressor(
    n_estimators=200,
    max_depth=12,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

print("Model training completed!")


# ------------------------------------------------------------
# 8. EVALUATE MODEL
# ------------------------------------------------------------

predictions = model.predict(X_test)

predictions = np.maximum(
    predictions,
    0
)

baseline_predictions = test_data["lag_7"].values

model_mae = mean_absolute_error(
    y_test,
    predictions
)

model_rmse = np.sqrt(
    mean_squared_error(y_test, predictions)
)

baseline_mae = mean_absolute_error(
    y_test,
    baseline_predictions
)

baseline_rmse = np.sqrt(
    mean_squared_error(y_test, baseline_predictions)
)


print("\n" + "=" * 65)
print("MODEL EVALUATION")
print("=" * 65)

print("\nRandom Forest:")
print("MAE :", round(model_mae, 4))
print("RMSE:", round(model_rmse, 4))

print("\nWeekly Baseline (previous week demand):")
print("MAE :", round(baseline_mae, 4))
print("RMSE:", round(baseline_rmse, 4))


# ------------------------------------------------------------
# 9. SAVE TEST PREDICTIONS
# ------------------------------------------------------------

test_results = test_data[
    ["date", "category", "target"]
].copy()

test_results.rename(
    columns={"target": "actual_demand"},
    inplace=True
)

test_results["predicted_demand"] = predictions

test_results["baseline_demand"] = baseline_predictions

test_results.to_csv(
    os.path.join(OUTPUT_DIR, "forecast_test_results.csv"),
    index=False
)

print("\nTest predictions saved!")


# ------------------------------------------------------------
# 10. GENERATE 30-DAY FUTURE FORECAST
# ------------------------------------------------------------

print("\nGenerating future demand forecasts...")

future_dates = pd.date_range(
    start=latest_date + pd.Timedelta(days=1),
    periods=FORECAST_DAYS,
    freq="D"
)

future_records = []

for category in categories:

    history = demand_series[category].copy()

    for forecast_date in future_dates:

        future_feature = create_features(
            series=history,
            category=category,
            dates=[forecast_date]
        )

        future_X = future_feature[feature_columns].copy()

        future_X = pd.get_dummies(
            future_X,
            columns=["category"]
        )

        future_X = future_X.reindex(
            columns=X_train.columns,
            fill_value=0
        )

        predicted_demand = model.predict(future_X)[0]

        predicted_demand = max(
            0,
            predicted_demand
        )

        future_records.append({
            "date": forecast_date,
            "category": category,
            "predicted_demand": predicted_demand
        })

        # Update history with forecast for recursive forecasting

        history[forecast_date] = predicted_demand


future_forecast = pd.DataFrame(
    future_records
)

future_forecast["predicted_demand"] = (
    future_forecast["predicted_demand"].round(2)
)

future_forecast.to_csv(
    os.path.join(OUTPUT_DIR, "future_demand_forecast.csv"),
    index=False
)

print("Future forecasts generated successfully!")


# ------------------------------------------------------------
# 11. CATEGORY-WISE FORECAST SUMMARY
# ------------------------------------------------------------

category_summary = (
    future_forecast.groupby("category")["predicted_demand"]
    .sum()
    .sort_values(ascending=False)
    .reset_index()
)

category_summary.rename(
    columns={
        "predicted_demand": "forecasted_30_day_demand"
    },
    inplace=True
)

category_summary.to_csv(
    os.path.join(OUTPUT_DIR, "category_forecast_summary.csv"),
    index=False
)

print("\n30-DAY CATEGORY FORECAST:")
print(category_summary.to_string(index=False))


# ------------------------------------------------------------
# 12. CREATE FORECAST CHART
# ------------------------------------------------------------

plt.figure(figsize=(14, 7))

for category in categories:

    category_forecast = future_forecast[
        future_forecast["category"] == category
    ]

    plt.plot(
        category_forecast["date"],
        category_forecast["predicted_demand"],
        label=category
    )

plt.title("OmniRetail AI - 30-Day Demand Forecast")
plt.xlabel("Forecast Date")
plt.ylabel("Predicted Purchases")
plt.legend(
    bbox_to_anchor=(1.02, 1),
    loc="upper left"
)

plt.xticks(rotation=45)
plt.tight_layout()

forecast_chart_path = os.path.join(
    CHART_DIR,
    "demand_forecast_30_days.png"
)

plt.savefig(
    forecast_chart_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nForecast chart saved!")


# ------------------------------------------------------------
# 13. ACTUAL VS PREDICTED CHART
# ------------------------------------------------------------

daily_test = (
    test_results.groupby("date")[
        ["actual_demand", "predicted_demand"]
    ]
    .sum()
)

plt.figure(figsize=(12, 6))

plt.plot(
    daily_test.index,
    daily_test["actual_demand"],
    label="Actual Demand"
)

plt.plot(
    daily_test.index,
    daily_test["predicted_demand"],
    label="Predicted Demand"
)

plt.title("Actual vs Predicted Demand - Test Period")
plt.xlabel("Date")
plt.ylabel("Purchase Count")
plt.legend()
plt.xticks(rotation=45)

plt.tight_layout()

actual_vs_predicted_path = os.path.join(
    CHART_DIR,
    "actual_vs_predicted_demand.png"
)

plt.savefig(
    actual_vs_predicted_path,
    dpi=300
)

plt.close()

print("Actual vs predicted chart saved!")


# ------------------------------------------------------------
# 14. LOG EXPERIMENT IN MLFLOW
# ------------------------------------------------------------

with mlflow.start_run(
    run_name="RandomForest_Demand_Forecasting"
):

    mlflow.log_param(
        "forecast_horizon_days",
        FORECAST_DAYS
    )

    mlflow.log_param(
        "test_days",
        TEST_DAYS
    )

    mlflow.log_param(
        "n_estimators",
        200
    )

    mlflow.log_param(
        "max_depth",
        12
    )

    mlflow.log_param(
        "number_of_categories",
        len(categories)
    )

    mlflow.log_metric(
        "random_forest_mae",
        model_mae
    )

    mlflow.log_metric(
        "random_forest_rmse",
        model_rmse
    )

    mlflow.log_metric(
        "baseline_mae",
        baseline_mae
    )

    mlflow.log_metric(
        "baseline_rmse",
        baseline_rmse
    )

    mlflow.log_artifact(
        os.path.join(OUTPUT_DIR, "forecast_test_results.csv")
    )

    mlflow.log_artifact(
        os.path.join(OUTPUT_DIR, "future_demand_forecast.csv")
    )

    mlflow.log_artifact(
        os.path.join(OUTPUT_DIR, "category_forecast_summary.csv")
    )

    mlflow.log_artifact(forecast_chart_path)

    mlflow.log_artifact(actual_vs_predicted_path)

    mlflow.sklearn.log_model(
        model,
        name="demand_forecasting_model",
        serialization_format="cloudpickle"
    )


# ------------------------------------------------------------
# 15. FINAL OUTPUT
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("DEMAND FORECASTING COMPLETED SUCCESSFULLY!")
print("=" * 65)

print("\nModel MAE:", round(model_mae, 4))
print("Model RMSE:", round(model_rmse, 4))

print("\nBaseline MAE:", round(baseline_mae, 4))
print("Baseline RMSE:", round(baseline_rmse, 4))

print("\nForecast period:")
print(
    future_dates.min().date(),
    "to",
    future_dates.max().date()
)

print("\nOutput files:")
print("1. reports/forecasting/forecast_test_results.csv")
print("2. reports/forecasting/future_demand_forecast.csv")
print("3. reports/forecasting/category_forecast_summary.csv")
print("4. reports/charts/demand_forecast_30_days.png")
print("5. reports/charts/actual_vs_predicted_demand.png")

print("\nDEMAND FORECASTING MODULE FINISHED!")