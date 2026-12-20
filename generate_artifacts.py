from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "Churn Modeling.csv"
OUTLIER_FEATURES = [
    "CreditScore",
    "Age",
    "NumOfProducts",
    "Balance",
    "EstimatedSalary",
]


def main() -> None:
    customers = pd.read_csv(DATA_PATH)
    target = customers["Exited"]
    features = customers.drop(
        columns=["Exited", "RowNumber", "CustomerId", "Surname"]
    ).copy()

    outlier_bounds = {}
    for column in OUTLIER_FEATURES:
        first_quartile = features[column].quantile(0.25)
        third_quartile = features[column].quantile(0.75)
        interquartile_range = third_quartile - first_quartile
        lower_bound = first_quartile - 1.5 * interquartile_range
        upper_bound = third_quartile + 1.5 * interquartile_range
        outlier_bounds[column] = {
            "lower": float(lower_bound),
            "upper": float(upper_bound),
        }
        features[column] = features[column].clip(lower_bound, upper_bound)

    train_features, _test_features, _train_target, _test_target = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=42,
        stratify=target,
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "skewed_numeric",
                Pipeline(
                    [
                        ("log1p", FunctionTransformer(np.log1p, validate=False)),
                        ("scale", StandardScaler()),
                    ]
                ),
                ["Age"],
            ),
            (
                "numeric",
                StandardScaler(),
                [
                    "CreditScore",
                    "Balance",
                    "NumOfProducts",
                    "Tenure",
                    "EstimatedSalary",
                ],
            ),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ["Geography", "Gender", "HasCrCard", "IsActiveMember"],
            ),
        ],
        remainder="drop",
    )
    preprocessor.fit(train_features)
    transformed_shape = preprocessor.transform(train_features).shape

    joblib.dump(preprocessor, ROOT / "preprocessor.joblib")
    joblib.dump(outlier_bounds, ROOT / "outlier_bounds.joblib")
    joblib.dump(
        {
            "model_name": "Low-Loss Tuner ANN",
            "prediction_threshold": 0.5,
            "test_accuracy": 0.862,
            "test_roc_auc": 0.857241,
            "test_loss": 0.338828,
            "transformed_feature_count": transformed_shape[1],
        },
        ROOT / "model_metadata.joblib",
    )

    print(f"Fitted preprocessor on {len(train_features):,} training rows.")
    print(f"Transformed feature count: {transformed_shape[1]}")
    print("Saved preprocessor.joblib, outlier_bounds.joblib, and model_metadata.joblib.")


if __name__ == "__main__":
    main()
