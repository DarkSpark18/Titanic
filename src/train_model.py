import os
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import GradientBoostingClassifier

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from src.evaluate import evaluate


def train_model(X_train, y_train, X_test, y_test, model_path="models/titanic_model.pkl"):
    """
    Train multiple ML models, save the best estimator, and return it.
    """

    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            random_state=42,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=300,
            learning_rate=0.05,
            random_state=42,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            eval_metric="logloss",
            random_state=42,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            random_state=42,
        ),
    }

    results = []
    best_model = None
    best_score = float("-inf")

    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)

        metrics = evaluate(model, X_test, y_test, model_name=name, show_plot=False)
        results.append(metrics)

        if metrics["Accuracy"] > best_score:
            best_score = metrics["Accuracy"]
            best_model = model

    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(best_model, model_path)

    print("\nBest Model Saved")
    print("Best Accuracy:", best_score)

    return best_model, pd.DataFrame(results)