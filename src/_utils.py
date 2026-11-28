import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

# Operating-point goal (v2): maximize recall subject to precision >= MIN_PRECISION.
# The threshold is chosen on a time-based validation slice of the training period, never on the test set.
MIN_PRECISION = 0.5

# Fraction of the (time-ordered) training period held out as validation for threshold selection.
VAL_SIZE = 0.15

def column_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Helper function to summarize dataframe columns.

    Args:
        df (pandas.DataFrame)

    Returns:
        summary_df (pandas.DataFrame)
    """
    summary_data = []
    for col_name in df.columns:
        col_dtype = df[col_name].dtype
        num_of_nulls = df[col_name].isnull().sum()
        num_of_non_nulls = df[col_name].notnull().sum()
        num_of_distinct_values = df[col_name].nunique()

        if num_of_distinct_values <= 10:
            distinct_values_counts = df[col_name].value_counts().to_dict()
        else:
            top_10_values_counts = df[col_name].value_counts().head(10).to_dict()
            distinct_values_counts = {k: v for k, v in sorted(top_10_values_counts.items(), key= lambda item: item[1], reverse=True )}
        summary_data.append({
            'col_name': col_name,
            'col_dtype': col_dtype,
            'num_of_nulls': num_of_nulls,
            'num_of_non_nulls': num_of_non_nulls,
            'num_of_distinct_values': num_of_distinct_values,
            'distinct_values_counts': distinct_values_counts
        })
    summary_df = pd.DataFrame(summary_data)
    return summary_df

def split_data(df: pd.DataFrame, test_size: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Time-based split (v2): train on the earliest (1 - test_size) of the timeline, test on the most recent period.
    The cutoff is the (1 - test_size) quantile of 'date'. Returned frames are sorted chronologically and
    'date' is removed from the features.
    """
    df = df.sort_values('date', kind='mergesort')
    cutoff = df['date'].quantile(1 - test_size)
    train_mask = df['date'] < cutoff

    X = df.drop(['target', 'date'], axis=1)
    y = df['target'].astype(int)

    X_train, X_test = X[train_mask], X[~train_mask]
    y_train, y_test = y[train_mask], y[~train_mask]

    print(f"ℹ️ [INFO] Time-based split. Train: {df.loc[train_mask, 'date'].min()} -> {df.loc[train_mask, 'date'].max()}")
    print(f"ℹ️ [INFO] Time-based split. Test:  {df.loc[~train_mask, 'date'].min()} -> {df.loc[~train_mask, 'date'].max()}")
    print(f'ℹ️ [INFO] Train features shape: {X_train.shape}')
    print(f'ℹ️ [INFO] Test features shape: {X_test.shape}')
    print(f'ℹ️ [INFO] Train fraud rate: {y_train.mean():.5f}')
    print(f'ℹ️ [INFO] Test fraud rate: {y_test.mean():.5f}')

    return X_train, X_test, y_train, y_test

def split_validation(X_train: pd.DataFrame, y_train: pd.Series, val_size: float = VAL_SIZE) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Splits a chronologically sorted training set (as returned by split_data) into an earlier 'fit' part
    and a later 'validation' part. Used for threshold selection (train.py) and kept out of tuning (tune.py).
    """
    n_val = int(len(X_train) * val_size)
    return X_train.iloc[:-n_val], X_train.iloc[-n_val:], y_train.iloc[:-n_val], y_train.iloc[-n_val:]

def choose_threshold(y_true: pd.Series, y_prob: np.ndarray, min_precision: float = MIN_PRECISION) -> dict:
    """
    Picks the threshold with the highest recall among those with precision >= min_precision
    (ties broken by higher precision). If no threshold reaches min_precision, falls back to the
    max-F1 threshold and reports goal_met=False.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    p, r = precision[:-1], recall[:-1]  # last PR point has no associated threshold

    ok = p >= min_precision
    if ok.any():
        candidates = np.flatnonzero(ok & (r == r[ok].max()))
        idx = candidates[np.argmax(p[candidates])]
        goal_met = True
    else:
        f1 = np.where(p + r > 0, 2 * p * r / np.maximum(p + r, 1e-12), 0)
        idx = int(np.argmax(f1))
        goal_met = False

    return {
        'threshold': float(thresholds[idx]),
        'precision': float(p[idx]),
        'recall': float(r[idx]),
        'goal_met': goal_met,
    }
