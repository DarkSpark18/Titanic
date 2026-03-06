import shutil
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.predict import predict
from src.preprocess_data import preprocess


class SchemaCheckingModel:
    def __init__(self, expected_columns):
        self.expected_columns = expected_columns

    def predict(self, X):
        if list(X.columns) != self.expected_columns:
            raise ValueError(
                f"Column mismatch. Expected {self.expected_columns}, got {list(X.columns)}"
            )
        return np.zeros(len(X), dtype=int)


class TestTitanicPipeline(unittest.TestCase):
    def test_preprocess_drops_expected_columns_and_fills_missing(self):
        train_df = pd.DataFrame(
            {
                "PassengerId": [1, 2],
                "Survived": [0, 1],
                "Pclass": [3, 1],
                "Name": ["A", "B"],
                "Sex": ["male", "female"],
                "Age": [22.0, np.nan],
                "SibSp": [1, 1],
                "Parch": [0, 0],
                "Ticket": ["A/5", "PC"],
                "Fare": [7.25, 71.2833],
                "Cabin": [np.nan, "C85"],
                "Embarked": ["S", np.nan],
            }
        )
        test_df = pd.DataFrame(
            {
                "PassengerId": [3],
                "Pclass": [3],
                "Name": ["C"],
                "Sex": ["female"],
                "Age": [np.nan],
                "SibSp": [0],
                "Parch": [0],
                "Ticket": ["STON/O2"],
                "Fare": [np.nan],
                "Cabin": [np.nan],
                "Embarked": [np.nan],
            }
        )

        processed_train, processed_test = preprocess(train_df, test_df)

        for col in ["PassengerId", "Ticket", "Cabin"]:
            self.assertNotIn(col, processed_train.columns)
            self.assertNotIn(col, processed_test.columns)

        self.assertFalse(processed_train["Age"].isna().any())
        self.assertFalse(processed_test["Age"].isna().any())
        self.assertFalse(processed_test["Fare"].isna().any())

    def test_predict_enforces_feature_order_and_outputs_submission(self):
        feature_columns = ["Pclass", "Sex", "Age", "Fare"]
        model = SchemaCheckingModel(expected_columns=feature_columns)

        test_df = pd.DataFrame(
            {
                "Age": [30.0, 25.0],
                "Fare": [10.0, 20.0],
                "Sex": [0, 1],
                "Pclass": [3, 1],
                "Name": ["X", "Y"],
            }
        )
        passenger_ids = pd.Series([1001, 1002], name="PassengerId")

        artifacts_dir = Path("outputs/test_artifacts")
        artifacts_dir.mkdir(parents=True, exist_ok=True)

        try:
            model_path = artifacts_dir / "model.pkl"
            out_path = artifacts_dir / "submission.csv"

            joblib.dump(model, model_path)

            submission = predict(
                model_path=str(model_path),
                test_data=test_df,
                output_path=str(out_path),
                feature_columns=feature_columns,
                passenger_ids=passenger_ids,
            )

            self.assertTrue(out_path.exists())
            self.assertListEqual(list(submission.columns), ["PassengerId", "Survived"])
            self.assertListEqual(submission["PassengerId"].tolist(), [1001, 1002])
            self.assertListEqual(submission["Survived"].tolist(), [0, 0])
        finally:
            if artifacts_dir.exists():
                shutil.rmtree(artifacts_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
