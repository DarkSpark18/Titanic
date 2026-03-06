import os

from sklearn.model_selection import train_test_split

from src.load_data import load_data
from src.preprocess_data import preprocess
from src.feature_engineering import engineer_features
from src.train_model import train_model
from src.evaluate import evaluate
from src.predict import predict
from src.visualize_results import titanic_dashboard
from src.data_info import data_info


def main():
    print("\nTITANIC ML PIPELINE STARTED\n")

    train_path = "data/raw/train.csv"
    test_path = "data/raw/test.csv"

    model_path = "models/titanic_model.pkl"
    submission_path = "outputs/submission.csv"

    train_data, test_data = load_data(train_path, test_path)
    passenger_ids = test_data["PassengerId"].copy()
    print("Data loaded successfully\n")

    data_info(train_data, test_data)
    titanic_dashboard(train_data)

    train_data, test_data = preprocess(train_data, test_data)
    print("Preprocessing completed\n")

    train_data, test_data = engineer_features(train_data, test_data)
    print("Feature engineering completed\n")

    X = train_data.drop(columns=["Survived", "Name"], errors="ignore")
    y = train_data["Survived"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("Features prepared\n")

    model, leaderboard = train_model(
        X_train,
        y_train,
        X_test,
        y_test,
        model_path=model_path,
    )
    print("Model trained\n")
    print("Model leaderboard:\n", leaderboard[["Model", "Accuracy", "F1 Score"]])

    results = evaluate(model, X_test, y_test, model_name="Best Model")

    print("\nModel Evaluation")
    for metric, value in results.items():
        if isinstance(value, (int, float)):
            print(f"{metric}: {value:.4f}")
        else:
            print(f"{metric}: {value}")

    os.makedirs("models", exist_ok=True)
    print(f"\nModel saved to {model_path}")

    predict(
        model_path=model_path,
        test_data=test_data,
        output_path=submission_path,
        feature_columns=list(X.columns),
        passenger_ids=passenger_ids,
    )

    print(f"\nSubmission saved to {submission_path}")
    print("\nTITANIC PIPELINE FINISHED\n")


if __name__ == "__main__":
    main()