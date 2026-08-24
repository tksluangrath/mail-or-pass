import openml
import pandas as pd
from sklearn.model_selection import train_test_split


def load_kdd98() -> tuple[pd.DataFrame, pd.Series]:
    try:
        dataset = openml.datasets.get_dataset(42343)
        X, y, _, _ = dataset.get_data(target=dataset.default_target_attribute)
    except Exception:
        raise RuntimeError(
            "OpenML fetch failed for dataset 42343 — check network and dataset ID."
        )
    return X, y


def split_data(X, y, cal_size=0.20, test_size=0.20, random_state=42):
    X_train_cal, X_test, y_train_cal, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    cal_frac_of_remaining = cal_size / (1 - test_size)
    X_train, X_cal, y_train, y_cal = train_test_split(
        X_train_cal,
        y_train_cal,
        test_size=cal_frac_of_remaining,
        stratify=y_train_cal,
        random_state=random_state,
    )

    assert len(set(X_train.index) & set(X_cal.index)) == 0
    assert len(set(X_cal.index) & set(X_test.index)) == 0

    return X_train, X_cal, X_test, y_train, y_cal, y_test
