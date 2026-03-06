import pandas as pd


def data_info(train_data: pd.DataFrame, test_data: pd.DataFrame) -> None:
    """
    Display useful information about training and testing datasets.

    Args:
        train_data (pd.DataFrame): Training dataset
        test_data (pd.DataFrame): Testing dataset
    """

    print("\n========== DATASET OVERVIEW ==========\n")

    print("Train Shape:", train_data.shape)
    print("Test Shape :", test_data.shape)

    print("\n========== TRAIN DATA INFO ==========\n")
    train_data.info()

    print("\n========== TEST DATA INFO ==========\n")
    test_data.info()

    print("\n========== TRAIN HEAD ==========\n")
    print(train_data.head())

    print("\n========== TEST HEAD ==========\n")
    print(test_data.head())

    print("\n========== TRAIN STATISTICS ==========\n")
    print(train_data.describe(include="all"))

    print("\n========== TEST STATISTICS ==========\n")
    print(test_data.describe(include="all"))

    print("\n========== MISSING VALUES ==========\n")
    print("Train Missing Values:\n", train_data.isnull().sum())
    print("\nTest Missing Values:\n", test_data.isnull().sum())

    print("\n=====================================\n")