import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)


def evaluate(model, X_test, y_test, model_name="Model", show_plot=True):
    """
    Evaluate a trained model using multiple metrics.

    Parameters
    ----------
    model : trained model
    X_test : pd.DataFrame
    y_test : pd.Series
    model_name : str
    show_plot : bool

    Returns
    -------
    dict
        Dictionary of evaluation metrics
    """

    # Predictions
    y_pred = model.predict(X_test)

    # Metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    # ROC-AUC (only if probability available)
    try:
        y_prob = model.predict_proba(X_test)[:, 1]
        roc_auc = roc_auc_score(y_test, y_prob)
    except:
        roc_auc = None

    metrics = {
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC-AUC": roc_auc
    }

    print("\nModel Evaluation:", model_name)
    print(pd.DataFrame([metrics]))

    # Classification report
    print("\nClassification Report")
    print(classification_report(y_test, y_pred))

    # Confusion Matrix
    if show_plot:
        cm = confusion_matrix(y_test, y_pred)

        plt.figure(figsize=(5,4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
        plt.title(f"{model_name} Confusion Matrix")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.show()

    return metrics