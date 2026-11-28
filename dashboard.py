
import streamlit as st
import requests
import pandas as pd
import plotly.express as px

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="OmniRetail AI Dashboard",
    page_icon="🛒",
    layout="wide"
)

API_URL = "http://127.0.0.1:8000"

# ---------------- HEADER ----------------
st.title("🛒 OmniRetail AI")
st.subheader("AI-Powered Retail Analytics & Decision Support System")
st.caption("Machine Learning • Demand Forecasting • Dynamic Pricing • Inventory Intelligence")

st.divider()

# ---------------- SUMMARY API ----------------
try:
    response = requests.get(f"{API_URL}/api/summary", timeout=10)
    response.raise_for_status()
    summary = response.json()

    modules = summary.get("modules", {})

    st.success("🟢 Backend Connected | Live API Data")

    # ---------------- KPI CARDS ----------------
    col1, col2, col3, col4 = st.columns(4

    )

    with col1:
        st.metric("AI Modules", len(modules))

    with col2:
        completed = sum(
            1 for module in modules.values()
            if module.get("status") == "completed"
        )
        st.metric("Completed Modules", completed)

    with col3:
        purchase = modules.get("purchase_prediction", {})
        st.metric("Models Evaluated", purchase.get("models_evaluated", 0))

    with col4:
        st.metric("Retail Categories", 10)

    st.divider()

    # ---------------- MODULE STATUS ----------------
    st.header("🤖 AI Module Status")

    module_names = {
        "purchase_prediction": "🛒 Purchase Prediction",
        "demand_forecasting": "📈 Demand Forecasting",
        "dynamic_pricing": "💰 Dynamic Pricing",
        "inventory_management": "📦 Inventory Management"
    }

    columns = st.columns(4)

    for i, (key, module) in enumerate(modules.items()):
        with columns[i % 4]:
            with st.container(border=True):
                st.subheader(module_names.get(key, key))

                status = module.get("status", "unknown")

                if status == "completed":
                    st.success("✅ Completed")
                else:
                    st.warning(f"Status: {status}")

                if "models_evaluated" in module:
                    st.metric("Models Evaluated", module["models_evaluated"])

                if "categories" in module:
                    st.metric("Categories", module["categories"])

                if module.get("simulated_stock"):
                    st.warning("⚠️ Stock values are simulated")

    st.divider()

    # ---------------- PROJECT OVERVIEW ----------------
    st.header("📊 Project Overview")

    st.write(
        "OmniRetail AI integrates machine learning and analytics "
        "to support retail decision-making through purchase prediction, "
        "demand forecasting, pricing recommendations, and inventory management."
    )

    st.info(
        "Inventory stock values are simulated. Forecasts and pricing "
        "recommendations are based on the available historical dataset."
    )

except requests.exceptions.RequestException:
    st.error("❌ Cannot connect to FastAPI backend.")
    st.code("uvicorn main:app --reload")


# ==================================================
# DYNAMIC PRICING MODULE
# ==================================================

st.divider()
st.header("💰 Dynamic Pricing Intelligence")
st.write(
    "Category-level pricing recommendations generated using "
    "purchase rate, discount rate and average order value."
)

try:
    pricing_response = requests.get(f"{API_URL}/api/pricing", timeout=10)
    pricing_response.raise_for_status()

    pricing_json = pricing_response.json()
    pricing_data = pricing_json.get("data", [])

    df_pricing = pd.DataFrame(pricing_data)

    if not df_pricing.empty:

        # ---------------- PRICING KPIs ----------------
        total_categories = len(df_pricing)

        increase_count = (
            df_pricing["price_adjustment_percent"] > 0
        ).sum()

        decrease_count = (
            df_pricing["price_adjustment_percent"] < 0
        ).sum()

        unchanged_count = (
            df_pricing["price_adjustment_percent"] == 0
        ).sum()

        avg_purchase_rate = df_pricing["purchase_rate"].mean() * 100

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Categories Analyzed", total_categories)
        col2.metric("Price Increase Tests", int(increase_count))
        col3.metric("Price Reduction Tests", int(decrease_count))
        col4.metric("Avg. Purchase Rate", f"{avg_purchase_rate:.1f}%")

        st.divider()

        # ---------------- PRICE COMPARISON CHART ----------------
        st.subheader("📊 Average vs Recommended Order Value")

        chart_df = df_pricing[
            ["category", "avg_order_value", "recommended_order_value"]
        ].melt(
            id_vars="category",
            var_name="Price Type",
            value_name="Value (₹)"
        )

        chart_df["Price Type"] = chart_df["Price Type"].replace({
            "avg_order_value": "Current Average",
            "recommended_order_value": "Recommended"
        })

        fig_price = px.bar(
            chart_df,
            x="category",
            y="Value (₹)",
            color="Price Type",
            barmode="group",
            title="Category-wise Pricing Comparison",
            labels={
                "category": "Product Category",
                "Value (₹)": "Order Value (₹)"
            }
        )

        fig_price.update_layout(
            xaxis_title="Category",
            yaxis_title="Order Value (₹)",
            legend_title="Price Type"
        )

        st.plotly_chart(fig_price, use_container_width=True)

        # ---------------- ADJUSTMENT CHART ----------------
        st.subheader("📈 Recommended Price Adjustments")

        fig_adjustment = px.bar(
            df_pricing.sort_values("price_adjustment_percent"),
            x="category",
            y="price_adjustment_percent",
            color="price_adjustment_percent",
            title="Recommended Price Adjustment by Category",
            labels={
                "category": "Category",
                "price_adjustment_percent": "Adjustment (%)"
            }
        )

        fig_adjustment.update_layout(
            xaxis_title="Category",
            yaxis_title="Adjustment (%)"
        )

        st.plotly_chart(fig_adjustment, use_container_width=True)

        # ---------------- STRATEGY TABLE ----------------
        st.subheader("📋 Category-wise Pricing Recommendations")

        display_df = df_pricing[[
            "category",
            "avg_order_value",
            "recommended_order_value",
            "price_adjustment_percent",
            "purchase_rate",
            "discount_rate",
            "strategy"
        ]].copy()

        display_df["avg_order_value"] = display_df["avg_order_value"].round(2)
        display_df["recommended_order_value"] = (
            display_df["recommended_order_value"].round(2)
        )

        display_df["purchase_rate"] = (
            display_df["purchase_rate"] * 100
        ).round(2)

        display_df["discount_rate"] = (
            display_df["discount_rate"] * 100
        ).round(2)

        display_df = display_df.rename(columns={
            "category": "Category",
            "avg_order_value": "Current Avg (₹)",
            "recommended_order_value": "Recommended (₹)",
            "price_adjustment_percent": "Adjustment (%)",
            "purchase_rate": "Purchase Rate (%)",
            "discount_rate": "Discount Rate (%)",
            "strategy": "Strategy"
        })

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "⚠️ These are heuristic pricing recommendations for testing. "
            "They are not proven causal price optimization or guaranteed revenue outcomes."
        )

    else:
        st.warning("Pricing API returned no category data.")

except requests.exceptions.RequestException as e:
    st.error("Unable to retrieve pricing data from FastAPI.")
    st.write(e)


# ==================================================
# DEMAND FORECASTING MODULE
# ==================================================

st.divider()
st.header("📈 Demand Forecasting Intelligence")

st.write(
    "Machine learning-based demand forecasting across 10 retail categories "
    "for the next 30-day forecast horizon."
)

try:
    forecast_response = requests.get(
        f"{API_URL}/api/forecast/summary",
        timeout=10
    )
    forecast_response.raise_for_status()

    forecast_json = forecast_response.json()
    forecast_data = forecast_json.get("data", [])

    df_forecast = pd.DataFrame(forecast_data)

    if not df_forecast.empty:

        # ---------------- FORECAST KPI CARDS ----------------
        total_demand = df_forecast[
            "forecasted_30_day_demand"
        ].sum()

        highest_category = df_forecast.loc[
            df_forecast["forecasted_30_day_demand"].idxmax(),
            "category"
        ]

        highest_demand = df_forecast[
            "forecasted_30_day_demand"
        ].max()

        lowest_category = df_forecast.loc[
            df_forecast["forecasted_30_day_demand"].idxmin(),
            "category"
        ]

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Forecast Period", "30 Days")
        col2.metric("Categories Forecasted", len(df_forecast))
        col3.metric("Total Predicted Demand", f"{total_demand:.2f}")
        col4.metric("Highest Demand Category", highest_category)

        st.divider()

        # ---------------- CATEGORY FORECAST CHART ----------------
        st.subheader("📊 30-Day Demand Forecast by Category")

        df_sorted = df_forecast.sort_values(
            "forecasted_30_day_demand",
            ascending=False
        )

        fig_forecast = px.bar(
            df_sorted,
            x="category",
            y="forecasted_30_day_demand",
            color="forecasted_30_day_demand",
            title="Predicted Demand Across Retail Categories",
            labels={
                "category": "Product Category",
                "forecasted_30_day_demand": "Predicted Demand (30 Days)"
            },
            text_auto=".2f"
        )

        fig_forecast.update_layout(
            xaxis_title="Category",
            yaxis_title="Predicted Demand (30 Days)"
        )

        st.plotly_chart(
            fig_forecast,
            use_container_width=True
        )

        # ---------------- TOP DEMAND CATEGORY ----------------
        st.subheader("🏆 Demand Insights")

        col1, col2 = st.columns(2)

        with col1:
            st.success(
                f"**Highest predicted demand:** {highest_category} "
                f"({highest_demand:.2f})"
            )

        with col2:
            st.info(
                f"**Lowest predicted demand:** {lowest_category} "
                f"({df_forecast['forecasted_30_day_demand'].min():.2f})"
            )

        # ---------------- FORECAST TABLE ----------------
        st.subheader("📋 Category-wise Forecast Report")

        forecast_display = df_sorted.copy()

        forecast_display[
            "forecasted_30_day_demand"
        ] = forecast_display[
            "forecasted_30_day_demand"
        ].round(2)

        forecast_display = forecast_display.rename(columns={
            "category": "Category",
            "forecasted_30_day_demand": "Predicted Demand (30 Days)"
        })

        st.dataframe(
            forecast_display,
            use_container_width=True,
            hide_index=True
        )

        # ---------------- INSIGHTS ----------------
        st.subheader("💡 Business Insights")

        st.write(
            f"• **{highest_category}** has the highest predicted demand "
            f"among the analyzed categories."
        )

        st.write(
            f"• **{lowest_category}** has the lowest predicted demand "
            f"among the analyzed categories."
        )

        st.write(
            "• These forecasts can support inventory planning, "
            "replenishment decisions, and category-level business planning."
        )

        st.warning(
            "Forecasts are generated from historical data. "
            "The forecast horizon in this dataset is dated "
            "December 30, 2024 – January 28, 2025, not future dates "
            "relative to the current date."
        )

    else:
        st.warning("The forecasting API returned no data.")

except requests.exceptions.RequestException as e:
    st.error("Unable to retrieve forecasting data from FastAPI.")
    st.write(e)


# ==================================================
# INVENTORY MANAGEMENT MODULE
# ==================================================

st.divider()
st.header("📦 Inventory Management Intelligence")

st.write(
    "Inventory monitoring using forecasted demand, simulated stock levels, "
    "target stock, and replenishment recommendations."
)

try:
    inventory_response = requests.get(
        f"{API_URL}/api/inventory",
        timeout=10
    )
    inventory_response.raise_for_status()

    inventory_json = inventory_response.json()
    inventory_data = inventory_json.get("data", [])

    df_inventory = pd.DataFrame(inventory_data)

    if not df_inventory.empty:

        # ---------------- INVENTORY KPIs ----------------
        total_categories = len(df_inventory)

        total_stock = df_inventory[
            "simulated_current_stock"
        ].sum()

        total_reorder = df_inventory[
            "suggested_reorder_quantity"
        ].sum()

        replenishment_categories = (
            df_inventory["suggested_reorder_quantity"] > 0
        ).sum()

        critical_count = (
            df_inventory["inventory_status"] == "Critical"
        ).sum()

        low_stock_count = (
            df_inventory["inventory_status"] == "Low Stock"
        ).sum()

        normal_count = (
            df_inventory["inventory_status"] == "Normal"
        ).sum()

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Categories Tracked", total_categories)
        col2.metric("Simulated Total Stock", int(total_stock))
        col3.metric("Suggested Reorder Units", int(total_reorder))
        col4.metric("Categories to Replenish", int(replenishment_categories))

        st.divider()

        # ---------------- INVENTORY STATUS ----------------
        st.subheader("🚦 Inventory Status Overview")

        col1, col2, col3 = st.columns(3)

        col1.metric("Critical", int(critical_count))
        col2.metric("Low Stock", int(low_stock_count))
        col3.metric("Normal", int(normal_count))

        status_df = pd.DataFrame({
            "Status": ["Critical", "Low Stock", "Normal"],
            "Categories": [
                critical_count,
                low_stock_count,
                normal_count
            ]
        })

        fig_status = px.pie(
            status_df,
            names="Status",
            values="Categories",
            title="Inventory Status Distribution",
            hole=0.45
        )

        st.plotly_chart(
            fig_status,
            use_container_width=True
        )

        st.divider()

        # ---------------- STOCK VS TARGET ----------------
        st.subheader("📊 Current Stock vs Target Stock")

        stock_chart_df = df_inventory[
            ["category", "simulated_current_stock", "target_stock_30_days"]
        ].melt(
            id_vars="category",
            var_name="Stock Type",
            value_name="Units"
        )

        stock_chart_df["Stock Type"] = stock_chart_df[
            "Stock Type"
        ].replace({
            "simulated_current_stock": "Simulated Current Stock",
            "target_stock_30_days": "30-Day Target Stock"
        })

        fig_stock = px.bar(
            stock_chart_df,
            x="category",
            y="Units",
            color="Stock Type",
            barmode="group",
            title="Category-wise Stock Comparison",
            labels={
                "category": "Category",
                "Units": "Stock Units"
            }
        )

        st.plotly_chart(
            fig_stock,
            use_container_width=True
        )

        # ---------------- REORDER CHART ----------------
        st.subheader("🔄 Suggested Replenishment")

        reorder_df = df_inventory.sort_values(
            "suggested_reorder_quantity",
            ascending=False
        )

        fig_reorder = px.bar(
            reorder_df,
            x="category",
            y="suggested_reorder_quantity",
            color="suggested_reorder_quantity",
            title="Recommended Reorder Quantity by Category",
            labels={
                "category": "Category",
                "suggested_reorder_quantity": "Units to Reorder"
            },
            text_auto=True
        )

        st.plotly_chart(
            fig_reorder,
            use_container_width=True
        )

        # ---------------- REPLENISHMENT ALERTS ----------------
        st.subheader("⚠️ Replenishment Alerts")

        items_to_reorder = df_inventory[
            df_inventory["suggested_reorder_quantity"] > 0
        ].sort_values(
            "suggested_reorder_quantity",
            ascending=False
        )

        if not items_to_reorder.empty:

            for _, item in items_to_reorder.iterrows():

                st.warning(
                    f"**{item['category']}** — Reorder "
                    f"{int(item['suggested_reorder_quantity'])} units | "
                    f"Current simulated stock: "
                    f"{int(item['simulated_current_stock'])} | "
                    f"30-day target: {int(item['target_stock_30_days'])}"
                )

        else:
            st.success("No replenishment recommendations currently.")

        # ---------------- INVENTORY REPORT ----------------
        st.subheader("📋 Detailed Inventory Report")

        inventory_display = df_inventory[[
            "category",
            "forecasted_30_day_demand",
            "forecasted_7_day_demand",
            "simulated_current_stock",
            "target_stock_30_days",
            "suggested_reorder_quantity",
            "inventory_status",
            "inventory_alert"
        ]].copy()

        numeric_columns = [
            "forecasted_30_day_demand",
            "forecasted_7_day_demand"
        ]

        inventory_display[numeric_columns] = (
            inventory_display[numeric_columns].round(2)
        )

        inventory_display = inventory_display.rename(columns={
            "category": "Category",
            "forecasted_30_day_demand": "Forecast (30 Days)",
            "forecasted_7_day_demand": "Forecast (7 Days)",
            "simulated_current_stock": "Simulated Stock",
            "target_stock_30_days": "30-Day Target Stock",
            "suggested_reorder_quantity": "Suggested Reorder",
            "inventory_status": "Status",
            "inventory_alert": "Inventory Alert"
        })

        st.dataframe(
            inventory_display,
            use_container_width=True,
            hide_index=True
        )

        st.warning(
            "⚠️ Inventory quantities are simulated for this project. "
            "They do not represent real-time warehouse stock."
        )

    else:
        st.warning("Inventory API returned no category data.")

except requests.exceptions.RequestException as e:
    st.error("Unable to retrieve inventory data from FastAPI.")
    st.write(e)


# ---------------- FOOTER ----------------
st.divider()
st.caption(
    "OmniRetail AI | Internship Project | Machine Learning & Retail Analytics"
)


# ==========================================
# PURCHASE PREDICTION MODEL EVALUATION
# ==========================================

import plotly.express as px

st.divider()
st.header("🛒 Purchase Prediction Intelligence")
st.write("Machine learning model evaluation for customer purchase behavior prediction.")

try:
    purchase_response = requests.get(
        f"{API_URL}/api/purchase-model/results",
        timeout=10
    )

    if purchase_response.status_code == 200:
        purchase_data = purchase_response.json()
        purchase_df = pd.DataFrame(purchase_data["data"])

        # Performance metrics for Random Forest
        rf = purchase_df[purchase_df["model"] == "Random Forest"].iloc[0]

        st.subheader("🏆 Best Performing Model")

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Accuracy", f"{rf['accuracy']:.1%}")

        with col2:
            st.metric("Precision", f"{rf['precision']:.1%}")

        with col3:
            st.metric("Recall", f"{rf['recall']:.1%}")

        with col4:
            st.metric("F1 Score", f"{rf['f1_score']:.1%}")

        st.divider()

        # Model comparison chart
        st.subheader("📊 Model Performance Comparison")

        metrics = ["accuracy", "precision", "recall", "f1_score"]

        comparison_df = purchase_df.melt(
            id_vars="model",
            value_vars=metrics,
            var_name="Metric",
            value_name="Score"
        )

        comparison_df["Metric"] = comparison_df["Metric"].replace({
            "accuracy": "Accuracy",
            "precision": "Precision",
            "recall": "Recall",
            "f1_score": "F1 Score"
        })

        fig = px.bar(
            comparison_df,
            x="Metric",
            y="Score",
            color="model",
            barmode="group",
            text_auto=".1%",
            title="Logistic Regression vs Random Forest",
            range_y=[0, 1],
            labels={"Score": "Performance Score"}
        )

        fig.update_layout(
            height=500,
            yaxis_tickformat=".0%"
        )

        st.plotly_chart(fig, use_container_width=True)

        # Detailed results table
        st.subheader("📋 Model Evaluation Report")

        display_df = purchase_df.copy()

        for metric in metrics:
            display_df[metric] = display_df[metric].map(
                lambda x: f"{x:.2%}"
            )

        display_df.columns = [
            "Model",
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score"
        ]

        st.dataframe(display_df, use_container_width=True)

        # Insights
        st.subheader("💡 Model Insights")

        st.success(
            "Random Forest achieved the highest F1 Score "
            "among the evaluated models."
        )

        st.info(
            "Random Forest performed better than Logistic Regression "
            "across all four reported metrics in this evaluation."
        )

        st.warning(
            "Model accuracy is approximately 50.5%. The dataset is limited "
            "and the purchase-related target labels show inconsistencies. "
            "Therefore, these models should be treated as experimental "
            "prototypes rather than production-ready purchase predictors."
        )

    else:
        st.error("Unable to retrieve Purchase Prediction results from API.")

except Exception as e:
    st.error(f"Purchase Prediction module error: {e}")
