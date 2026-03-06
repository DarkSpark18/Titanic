import pandas as pd
from pathlib import Path


def load_data(train_path: str, test_path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load training and testing datasets.

    Args:
        train_path (str): Path to training CSV file
        test_path (str): Path to testing CSV file

    Returns:
        tuple: (train_data, test_data) as pandas DataFrames
    """

    train_path = Path(train_path)
    test_path = Path(test_path)

    # Check if files exist
    if not train_path.exists():
        raise FileNotFoundError(f"Training file not found: {train_path}")

    if not test_path.exists():
        raise FileNotFoundError(f"Testing file not found: {test_path}")

    # Load datasets
    train_data = pd.read_csv(train_path)
    test_data = pd.read_csv(test_path)

    # Print dataset information
    print("Data Loaded Successfully")

    return train_data, test_data