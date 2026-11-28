
import pandas as pd
import mlflow
import mlflow.sklearn
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# --------------------------------------------------
# PATHS
# --------------------------------------------------
DATA_PATH = Path("data/raw/aiml_ecommerce_clickstream.csv")
REPORT_DIR = Path("reports")
MODEL_DIR = Path("models")

REPORT_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

# MLflow tracking using SQLite database
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("OmniRetail_Purchase_Prediction")

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------
df = pd.read_csv(DATA_PATH)

print("=" * 60)
print("OMNIRETAIL AI - PURCHASE PREDICTION + MLFLOW")
print("=" * 60)

print(f"Dataset shape: {df.shape}")

target = "purchase_made"

# --------------------------------------------------
# FEATURE ENGINEERING
# --------------------------------------------------
df["date"] = pd.to_datetime(df["date"], errors="coerce")
df["session_month"] = df["date"].dt.month
df["session_day_of_week"] = df["date"].dt.day_of_week

drop_columns = [
    "session_id",
    "user_id",
    "date",
    "purchase_made",
    "label_purchased",
    "order_value_inr"
]

X = df.drop(columns=drop_columns)
y = df[target]

# --------------------------------------------------
# IDENTIFY COLUMN TYPES
# --------------------------------------------------
categorical_features = X.select_dtypes(
    include=["object", "string"]
).columns.tolist()

numerical_features = X.select_dtypes(
    include=["number"]
).columns.tolist()

print("\nCategorical features:")
print(categorical_features)

print("\nNumerical features:")
print(numerical_features)

# --------------------------------------------------
# PREPROCESSING
# --------------------------------------------------
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numerical_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# --------------------------------------------------
# TRAIN / TEST SPLIT
# --------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print(f"\nTraining samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")

# Baseline: always predict the majority class in training data
majority_class = y_train.mode()[0]
baseline_predictions = [majority_class] * len(y_test)

baseline_accuracy = accuracy_score(y_test, baseline_predictions)

print(f"\nMajority-class baseline accuracy: {baseline_accuracy:.4f}")

# --------------------------------------------------
# MODELS
# --------------------------------------------------
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    )
}

results = []
best_model = None
best_f1 = -1
best_name = ""

# --------------------------------------------------
# TRAIN, EVALUATE AND TRACK
# --------------------------------------------------
for name, classifier in models.items():

    pipeline = Pipeline([
        ("preprocessing", preprocessor),
        ("model", classifier)
    ])

    print(f"\n{'-' * 60}")
    print(f"Training: {name}")
    print("-" * 60)

    with mlflow.start_run(run_name=name):

        # Log experiment parameters
        mlflow.log_param("model_name", name)
        mlflow.log_param("target_column", target)
        mlflow.log_param("test_size", 0.20)
        mlflow.log_param("random_state", 42)
        mlflow.log_param("training_samples", len(X_train))
        mlflow.log_param("testing_samples", len(X_test))
        mlflow.log_param("feature_count", X.shape[1])
        mlflow.log_param("dataset_rows", len(df))
        mlflow.log_param("dataset_columns", df.shape[1])
        mlflow.log_param("baseline_accuracy", baseline_accuracy)

        # Model-specific parameters
        if name == "Logistic Regression":
            mlflow.log_param("max_iter", 1000)
            mlflow.log_param("class_weight", "balanced")

        elif name == "Random Forest":
            mlflow.log_param("n_estimators", 200)
            mlflow.log_param("max_depth", 10)
            mlflow.log_param("class_weight", "balanced")

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(
            y_test, predictions, zero_division=0
        )
        recall = recall_score(
            y_test, predictions, zero_division=0
        )
        f1 = f1_score(
            y_test, predictions, zero_division=0
        )

        # Log metrics
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)
        mlflow.log_metric("f1_score", f1)

        print(f"Accuracy : {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall   : {recall:.4f}")
        print(f"F1 Score : {f1:.4f}")

        print("\nClassification Report:")
        print(classification_report(
            y_test, predictions, zero_division=0
        ))

        cm = confusion_matrix(y_test, predictions)

        print("Confusion Matrix:")
        print(cm)

        # Save confusion matrix as CSV artifact
        cm_df = pd.DataFrame(
            cm,
            index=["Actual_0", "Actual_1"],
            columns=["Predicted_0", "Predicted_1"]
        )

        cm_path = REPORT_DIR / f"{name.replace(' ', '_').lower()}_confusion_matrix.csv"
        cm_df.to_csv(cm_path)

        mlflow.log_artifact(str(cm_path))

        # Log trained pipeline to MLflow
        mlflow.sklearn.log_model(
        pipeline,
        name="model",
        serialization_format="cloudpickle"
        
        )     
        

        # Log classification report as text artifact
        report_text = classification_report(
            y_test, predictions, zero_division=0
        )

        report_path = REPORT_DIR / f"{name.replace(' ', '_').lower()}_classification_report.txt"

        with open(report_path, "w", encoding="utf-8") as file:
            file.write(report_text)

        mlflow.log_artifact(str(report_path))

        # Store comparison results
        results.append({
            "model": name,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1
        })

        if f1 > best_f1:
            best_f1 = f1
            best_model = pipeline
            best_name = name

# --------------------------------------------------
# MODEL COMPARISON
# --------------------------------------------------
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="f1_score",
    ascending=False
)

results_path = REPORT_DIR / "purchase_model_results.csv"
results_df.to_csv(results_path, index=False)

print("\n" + "=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

print(results_df.to_string(index=False))

print(f"\nBest model: {best_name}")
print(f"Best F1 score: {best_f1:.4f}")

# --------------------------------------------------
# SAVE BEST MODEL
# --------------------------------------------------
joblib.dump(
    best_model,
    MODEL_DIR / "purchase_prediction_model.pkl"
)

print("\nBest model saved successfully!")
print(f"Model path: {MODEL_DIR / 'purchase_prediction_model.pkl'}")

print("\nPURCHASE PREDICTION + MLFLOW COMPLETED!")
