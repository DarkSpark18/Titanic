import pandas as pd
import numpy as np


def preprocess(train_data: pd.DataFrame, test_data: pd.DataFrame):
    """
    Perform preprocessing on Titanic dataset.

    Steps:
    - Drop unnecessary columns
    - Handle missing values
    - Encode categorical variables

    Returns:
        processed train_data, test_data
    """

    train = train_data.copy()
    test = test_data.copy()

    drop_cols = ["PassengerId", "Ticket", "Cabin"]
    train.drop(columns=drop_cols, inplace=True)
    test.drop(columns=drop_cols, inplace=True)

    train_age_median = train["Age"].median()
    test_age_median = test["Age"].median()
    if pd.isna(test_age_median):
        test_age_median = train_age_median

    train["Age"] = train["Age"].fillna(train_age_median)
    test["Age"] = test["Age"].fillna(test_age_median)

    train_fare_median = train["Fare"].median()
    test_fare_median = test["Fare"].median()
    if pd.isna(test_fare_median):
        test_fare_median = train_fare_median

    test["Fare"] = test["Fare"].fillna(test_fare_median)

    embarked_mode = train["Embarked"].mode()[0]
    train["Embarked"] = train["Embarked"].fillna(embarked_mode)
    test["Embarked"] = test["Embarked"].fillna(embarked_mode)

    train["Sex"] = train["Sex"].map({"male": 0, "female": 1})
    test["Sex"] = test["Sex"].map({"male": 0, "female": 1})

    train["Embarked"] = train["Embarked"].map({"S": 0, "C": 1, "Q": 2})
    test["Embarked"] = test["Embarked"].map({"S": 0, "C": 1, "Q": 2})

    return train, test