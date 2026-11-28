
import pandas as pd
import json
from pathlib import Path

# Define dataset folder
DATA_DIR = Path("data/raw")

clickstream_file = DATA_DIR / "aiml_ecommerce_clickstream.csv"
reviews_file = DATA_DIR / "aiml_product_reviews.csv"
tests_file = DATA_DIR / "aiml_ecommerce_tests.json"


def inspect_csv(file_path, dataset_name):
    print("\n" + "=" * 70)
    print(f"DATASET: {dataset_name}")
    print("=" * 70)

    df = pd.read_csv(file_path)

    print(f"\nShape: {df.shape}")
    print(f"Rows: {df.shape[0]}")
    print(f"Columns: {df.shape[1]}")

    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nData types:")
    print(df.dtypes)

    print("\nFirst 5 rows:")
    print(df.head())

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDuplicate rows:")
    print(df.duplicated().sum())

    print("\nStatistical summary:")
    print(df.describe(include="all").T)

    return df


# Inspect clickstream dataset
clickstream_df = inspect_csv(
    clickstream_file,
    "E-commerce Clickstream"
)

# Inspect product reviews dataset
reviews_df = inspect_csv(
    reviews_file,
    "Product Reviews"
)

# Inspect JSON test dataset
print("\n" + "=" * 70)
print("DATASET: E-commerce Test JSON")
print("=" * 70)

with open(tests_file, "r", encoding="utf-8") as file:
    test_data = json.load(file)

print("\nJSON data type:", type(test_data))

if isinstance(test_data, dict):
    print("\nJSON keys:", list(test_data.keys()))

elif isinstance(test_data, list):
    print("\nNumber of JSON records:", len(test_data))
    print("\nFirst 3 records:")
    print(json.dumps(test_data[:3], indent=2, ensure_ascii=False))

else:
    print("\nJSON content:")
    print(test_data)

print("\nDATA INSPECTION COMPLETED")
