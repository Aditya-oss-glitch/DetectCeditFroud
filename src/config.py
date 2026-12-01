"""Shared paths and constants.

Every module imports these values so the CSV, the saved model, and the
charts always live in the same place.
"""

from pathlib import Path

# Fixed seed so a second run of this project produces the same split.
RANDOM_STATE = 42

# 20% of the full dataset is held out for the final test.
# A further 20% of the remaining training rows is used only to compare models.
TEST_SIZE = 0.2
VALIDATION_SIZE = 0.2

TARGET_COLUMN = "Class"
FEATURE_COLUMNS = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount"]
EXPECTED_COLUMNS = FEATURE_COLUMNS + [TARGET_COLUMN]

# Published size of the ULB / Kaggle European cardholder file.
# These numbers are a sanity check, not a substitute for reading the CSV.
PUBLISHED_ROW_COUNT = 284_807
PUBLISHED_FRAUD_COUNT = 492

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "creditcard.csv"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "best_model.pkl"
OUTPUT_DIR = ROOT / "outputs"
METRICS_PATH = OUTPUT_DIR / "metrics.json"

DATASET_INSTRUCTIONS = """
The credit-card CSV was not found, or it is not the real transaction file.

Expected location:
    data/creditcard.csv

Official public dataset (Machine Learning Group - ULB, also published on Kaggle):
    https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

That page requires a free Kaggle account. The same creditcard.csv is hosted
for the TensorFlow "imbalanced data" tutorial. From the project folder, run:

    curl -L -o data/creditcard.csv \\
      https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv

The file should be about 144 MB and its header should start with:
    Time,V1,V2,...,V28,Amount,Class

Do not replace this file with randomly generated transactions.
""".strip()
