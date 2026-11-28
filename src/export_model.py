"""
Export the serving model (v2) for the app.

The served model is the LAST model of the walk-forward evaluation (walk_forward.py): the one that scores the final
month of the dataset. It is rebuilt here with exactly the same rules:
- trained on the TRAIN_WINDOW_MONTHS most recent months of labeled data, ending LABEL_DELAY_DAYS before that month;
- its decision threshold is chosen (max recall s.t. precision >= MIN_PRECISION) on the out-of-time predictions of
  the latest earlier month whose labels are available, scored by the model trained for that month.

Outputs:
- app/serving_model.pkl     (pickled XGBClassifier, loaded by app/model.py)
- app/serving_config.json   (decision threshold and training metadata, read by app/model.py)
"""
import json
import pickle
import sys
import time
from pathlib import Path

import pandas as pd
import xgboost
from sklearn.metrics import average_precision_score

from _utils import choose_threshold, MIN_PRECISION
from walk_forward import _periods, _fit_models, LABEL_DELAY_DAYS, TRAIN_WINDOW_MONTHS


def _window(dates: pd.Series, p_start: pd.Timestamp) -> tuple[pd.Series, pd.Timestamp, pd.Timestamp]:
    train_end = p_start - pd.Timedelta(days=LABEL_DELAY_DAYS)
    train_start = train_end - pd.DateOffset(months=TRAIN_WINDOW_MONTHS)
    return (dates >= train_start) & (dates < train_end), train_start, train_end


def export_model(df: pd.DataFrame, app_dir: Path) -> None:
    start_time = time.time()
    with open(Path(__file__).parent / '../outputs' / 'tuning' / 'best_params.json') as f:
        best_params = json.load(f)['best_params']

    df = df.sort_values('date', kind='mergesort')
    dates = df['date']
    X_all = df.drop(['target', 'date'], axis=1)
    y_all = df['target'].astype(int)

    periods, _ = _periods(df)
    last_start, last_end = periods[-1]
    train_mask, train_start, train_end = _window(dates, last_start)

    # Threshold: latest period with frauds whose labels are available when the serving model is trained
    month_has_fraud = [(s, e) for s, e in periods[:-1] if e <= train_end and y_all[(dates >= s) & (dates < e)].sum() > 0]
    thr_start, thr_end = month_has_fraud[-1]
    thr_train_mask, _, _ = _window(dates, thr_start)
    thr_mask = (dates >= thr_start) & (dates < thr_end)
    print(f'ℹ️ [INFO] Choosing threshold on {thr_start:%Y-%m-%d} -> {thr_end:%Y-%m-%d} (model trained for that month)...')
    thr_model = _fit_models(X_all[thr_train_mask], y_all[thr_train_mask], best_params)['xgb']
    op = choose_threshold(y_all[thr_mask], thr_model.predict_proba(X_all[thr_mask])[:, 1])
    print(f"ℹ️ [INFO] Threshold={op['threshold']:.4f} (precision={op['precision']:.4f}, recall={op['recall']:.4f}).")

    print(f'ℹ️ [INFO] Training serving model on {train_start:%Y-%m-%d} -> {train_end:%Y-%m-%d} ({int(train_mask.sum())} rows)...')
    model = _fit_models(X_all[train_mask], y_all[train_mask], best_params)['xgb']

    # Check: score the final month, as in the walk-forward evaluation
    last_mask = (dates >= last_start) & (dates < last_end)
    p_last = model.predict_proba(X_all[last_mask])[:, 1]
    y_last = y_all[last_mask]
    pred = p_last >= op['threshold']
    tp = int((pred & (y_last.values == 1)).sum())
    pr_auc = float(average_precision_score(y_last, p_last))
    print(f"ℹ️ [INFO] Check on {last_start:%Y-%m}: PR-AUC={pr_auc:.4f} | precision={tp / max(pred.sum(), 1):.4f} | recall={tp / max(y_last.sum(), 1):.4f}")

    app_dir.mkdir(parents=True, exist_ok=True)
    with open(app_dir / 'serving_model.pkl', 'wb') as f:
        pickle.dump(model, f)
    config = {
        'model_version': 'v2',
        'description': 'Last model of the v2 walk-forward evaluation (monthly retraining)',
        'threshold': op['threshold'],
        'threshold_goal': f'max recall s.t. precision >= {MIN_PRECISION}',
        'threshold_chosen_on': f'{thr_start:%Y-%m-%d} -> {thr_end:%Y-%m-%d}',
        'train_window': f'{train_start:%Y-%m-%d} -> {train_end:%Y-%m-%d}',
        'train_window_months': TRAIN_WINDOW_MONTHS,
        'label_delay_days': LABEL_DELAY_DAYS,
        'check_month': f'{last_start:%Y-%m}',
        'check_month_pr_auc': pr_auc,
        'xgboost_version': xgboost.__version__,
        'features': list(X_all.columns),
    }
    with open(app_dir / 'serving_config.json', 'w') as f:
        json.dump(config, f, indent=4)

    total = time.time() - start_time
    print(f"ℹ️ [INFO] Serving model and config saved to {app_dir}.")
    print(f'ℹ️ [INFO] Export - Total execution time: {total//60} min {total%60:.2f} sec.')


if __name__ == '__main__':
    root = Path(__file__).parent / '..'
    df = pd.read_parquet(root / 'data' / 'preprocessed' / 'PreprocessedDataset.parquet')
    try:
        export_model(df, root / 'app')
    except Exception as e:
        print(f'⚠️ [SYS] An error ocurred while exporting the serving model: {e}.')
        sys.exit(1)
