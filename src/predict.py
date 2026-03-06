import os
import pandas as pd
import joblib


def predict(
    model_path,
    test_data,
    output_path="outputs/submission.csv",
    feature_columns=None,
    passenger_ids=None,
):
    """
    Generate predictions and create a Kaggle-style submission file.
    """

    model = joblib.load(model_path)

    if passenger_ids is None:
        if "PassengerId" not in test_data.columns:
            raise ValueError("PassengerId not found. Pass passenger_ids explicitly.")
        passenger_ids = test_data["PassengerId"]

    X_test = test_data.copy()

    if "PassengerId" in X_test.columns:
        X_test = X_test.drop(columns=["PassengerId"], errors="ignore")

    if feature_columns is not None:
        missing = [col for col in feature_columns if col not in X_test.columns]
        if missing:
            raise ValueError(f"Missing required prediction columns: {missing}")
        X_test = X_test.reindex(columns=feature_columns)
    else:
        X_test = X_test.drop(["Name", "Ticket", "Cabin"], axis=1, errors="ignore")

    predictions = model.predict(X_test)

    submission = pd.DataFrame({
        "PassengerId": passenger_ids,
        "Survived": predictions,
    })

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    submission.to_csv(output_path, index=False)

    print(f"Submission file saved to {output_path}")

    return submission