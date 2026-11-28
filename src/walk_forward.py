"""
Walk-forward evaluation (v2): how the model performs when it is RETRAINED MONTHLY, as it would be in production.

The static v2 evaluation (evaluate.py) trains once on pre-2018 data and scores ~2 years ahead. In this dataset the
fraud pattern changes at the start of the test period (online fraud -> in-person fraud in one city), so the static
model fails. This script answers a different question: if the model is retrained every month with the labels
available at that time, how well does it catch fraud in the following month?

Design (fixed before looking at results):
- Test period: same as split_data (most recent 20% of the timeline), scored month by month.
- Model for month m: trained on a sliding window of TRAIN_WINDOW_MONTHS of labeled data ending LABEL_DELAY_DAYS before
  m starts (fraud labels such as chargebacks arrive late).
- Threshold for month m: chosen (max recall s.t. precision >= MIN_PRECISION) on the out-of-time predictions of the
  latest earlier month whose labels are already available. Test labels are never used to choose it.
- Hyperparameters: the v2 tuning results (tuned on pre-test data only), same as train.py.
"""
import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from pathlib import Path
import mlflow
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve
import json
import sys
import time
from _utils import choose_threshold, MIN_PRECISION
from train import build_logreg, LOGREG_MAX_ROWS

LABEL_DELAY_DAYS = 30
TRAIN_WINDOW_MONTHS = 24
TEST_SIZE = 0.2
WARMUP_MONTHS = 2  # months scored before the test period, only to provide the first thresholds

MODEL_NAMES = {'xgb': 'XGBoost (retrained monthly)', 'logreg': 'Logistic Regression (retrained monthly)'}


def _periods(df: pd.DataFrame) -> tuple[list[tuple[pd.Timestamp, pd.Timestamp]], pd.Timestamp]:
    cutoff = df['date'].quantile(1 - TEST_SIZE)
    first = (cutoff.to_period('M') - WARMUP_MONTHS).to_timestamp()
    bounds = [first] + [m.to_timestamp() for m in pd.period_range(first.to_period('M') + 1, df['date'].max().to_period('M'), freq='M')]
    # Split the month containing the cutoff so the test period starts exactly at the cutoff
    if cutoff not in bounds:
        bounds.append(cutoff)
    bounds = sorted(set(bounds)) + [df['date'].max() + pd.Timedelta(minutes=1)]
    periods = list(zip(bounds[:-1], bounds[1:]))

    # Fraud comes in waves: the warm-up months may contain no frauds at all (2017 has none until November).
    # Add, as an extra warm-up period, the latest month WITH frauds whose labels are available for the first test period.
    month_frauds = df.groupby(df['date'].dt.to_period('M'))['target'].sum()
    available_by = cutoff - pd.Timedelta(days=LABEL_DELAY_DAYS)
    seeds = [m for m, n in month_frauds.items() if n > 0 and (m + 1).to_timestamp() <= available_by]
    if seeds and seeds[-1].to_timestamp() < first:
        periods.insert(0, (seeds[-1].to_timestamp(), (seeds[-1] + 1).to_timestamp()))
    return periods, cutoff


def _fit_models(X: pd.DataFrame, y: pd.Series, best_params: dict) -> dict:
    xgb = XGBClassifier(enable_categorical=True, tree_method='hist', eval_metric='aucpr', random_state=123, **best_params)
    xgb.fit(X, y)
    X_lr, y_lr = (X.iloc[-LOGREG_MAX_ROWS:], y.iloc[-LOGREG_MAX_ROWS:]) if LOGREG_MAX_ROWS and len(X) > LOGREG_MAX_ROWS else (X, y)
    logreg = build_logreg(X_lr)
    logreg.fit(X_lr, y_lr)
    return {'xgb': xgb, 'logreg': logreg}


def walk_forward(df: pd.DataFrame, output_root: Path) -> None:
    start_time = time.time()
    with open(output_root / 'tuning' / 'best_params.json') as f:
        best_params = json.load(f)['best_params']

    df = df.sort_values('date', kind='mergesort')
    dates = df['date']
    X_all = df.drop(['target', 'date'], axis=1)
    y_all = df['target'].astype(int)

    periods, cutoff = _periods(df)
    print(f'ℹ️ [INFO] Walk-forward: {len(periods)} periods ({WARMUP_MONTHS} warm-up months), test starts {cutoff}.')

    history = []  # (period_end, y, {model: probs}) of every scored period, for threshold selection
    thresholds = {k: None for k in MODEL_NAMES}
    rows, pooled = [], {'y': [], **{k: [] for k in MODEL_NAMES}, **{f'{k}_pred': [] for k in MODEL_NAMES}}

    for p_start, p_end in periods:
        t0 = time.time()
        train_end = p_start - pd.Timedelta(days=LABEL_DELAY_DAYS)
        train_start = train_end - pd.DateOffset(months=TRAIN_WINDOW_MONTHS)
        tr = (dates >= train_start) & (dates < train_end)
        te = (dates >= p_start) & (dates < p_end)

        # Threshold: latest scored period with frauds whose labels are available by the time this model is trained
        available = [h for h in history if h[0] <= train_end and h[1].sum() > 0]
        if available:
            _, y_prev, probs_prev = available[-1]
            for k in MODEL_NAMES:
                thresholds[k] = choose_threshold(y_prev, probs_prev[k])['threshold']
        elif p_start >= cutoff:
            raise ValueError(f'No labeled period with frauds available to choose a threshold for {p_start}.')

        models = _fit_models(X_all[tr], y_all[tr], best_params)
        y_te = y_all[te]
        probs = {k: m.predict_proba(X_all[te])[:, 1] for k, m in models.items()}
        history.append((p_end, y_te, probs))

        is_test = p_start >= cutoff
        row = {'period_start': str(p_start), 'test': bool(is_test), 'n': int(te.sum()), 'frauds': int(y_te.sum()),
               'train_rows': int(tr.sum()), 'train_frauds': int(y_all[tr].sum())}
        for k in MODEL_NAMES:
            row[f'{k}_pr_auc'] = float(average_precision_score(y_te, probs[k])) if y_te.sum() else None
            thr = thresholds[k]
            row[f'{k}_threshold'] = thr
            if is_test and thr is not None:
                pred = (probs[k] >= thr).astype(int)
                tp = int(((pred == 1) & (y_te.values == 1)).sum())
                row[f'{k}_tp'], row[f'{k}_flagged'] = tp, int(pred.sum())
                pooled[k].append(probs[k]); pooled[f'{k}_pred'].append(pred)
        if is_test:
            pooled['y'].append(y_te.values)
        rows.append(row)
        print(f"ℹ️ [INFO] {p_start:%Y-%m-%d} {'TEST' if is_test else 'warm'} | frauds={row['frauds']:4d} | "
              f"train frauds={row['train_frauds']:5d} | xgb PR-AUC={row['xgb_pr_auc'] if row['xgb_pr_auc'] is None else round(row['xgb_pr_auc'], 4)} | "
              f"{time.time() - t0:.0f}s")

    # Pooled test metrics
    y = np.concatenate(pooled['y'])
    summary = {}
    for k in MODEL_NAMES:
        p, pred = np.concatenate(pooled[k]), np.concatenate(pooled[f'{k}_pred'])
        tp, fp, fn = int(((pred == 1) & (y == 1)).sum()), int(((pred == 1) & (y == 0)).sum()), int(((pred == 0) & (y == 1)).sum())
        prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        summary[k] = {'pr_auc': float(average_precision_score(y, p)), 'roc_auc': float(roc_auc_score(y, p)),
                      'precision': prec, 'recall': rec, 'f1': 2 * prec * rec / max(prec + rec, 1e-12),
                      'tp': tp, 'fp': fp, 'fn': fn, 'flagged': tp + fp}
        print(f"ℹ️ [INFO] {MODEL_NAMES[k]}: pooled PR-AUC={summary[k]['pr_auc']:.4f} | ROC-AUC={summary[k]['roc_auc']:.4f} | "
              f"precision={prec:.4f} | recall={rec:.4f} | flagged={tp + fp}")

    out_dir = output_root / 'evaluation'
    out_dir.mkdir(parents=True, exist_ok=True)
    monthly = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for k in MODEL_NAMES:
        pr, rc, _ = precision_recall_curve(y, np.concatenate(pooled[k]))
        axes[0].plot(rc, pr, label=f"{MODEL_NAMES[k]} (PR-AUC {summary[k]['pr_auc']:.3f})")
        axes[0].scatter(summary[k]['recall'], summary[k]['precision'], edgecolor='black', zorder=3)
    axes[0].axhline(MIN_PRECISION, linestyle='--', color='grey', linewidth=1, label=f'Precision goal ({MIN_PRECISION})')
    axes[0].set(xlabel='Recall', ylabel='Precision', xlim=(0, 1), ylim=(0, 1.02),
                title='Pooled PR curve - test period\nDots: monthly thresholds (chosen on past months)')
    axes[0].legend(loc='upper right', fontsize=8)
    m = monthly[monthly['test']]
    for k in MODEL_NAMES:
        axes[1].plot(pd.to_datetime(m['period_start']), m[f'{k}_pr_auc'], marker='o', label=MODEL_NAMES[k])
    axes[1].set(ylabel='PR-AUC', ylim=(0, 1.02), title='PR-AUC by month (each month scored by a model trained before it)')
    axes[1].legend(loc='lower right', fontsize=8)
    axes[1].tick_params(axis='x', rotation=45)
    fig.tight_layout()

    mlflow.set_tracking_uri('sqlite:///' + str(output_root / 'mlruns.db'))
    mlflow.set_experiment('FraudDetection')
    with mlflow.start_run(run_name='v2_walk_forward_monthly_retraining') as run:
        run_id = run.info.run_id
        plot_path = out_dir / f'{run_id}_walk_forward.png'
        fig.savefig(plot_path, dpi=150)
        plt.close(fig)
        monthly_path = out_dir / f'{run_id}_walk_forward_monthly.csv'
        monthly.to_csv(monthly_path, index=False)
        json_path = out_dir / f'{run_id}_walk_forward.json'
        with open(json_path, 'w') as f:
            json.dump({'run_id': run_id, 'label_delay_days': LABEL_DELAY_DAYS, 'train_window_months': TRAIN_WINDOW_MONTHS,
                       'min_precision': MIN_PRECISION, 'test_start': str(cutoff), 'test_size': int(len(y)),
                       'test_frauds': int(y.sum()), 'models': summary}, f, indent=4)

        mlflow.set_tags({'pipeline_version': 'v2-walk-forward', 'evaluation': 'walk-forward, monthly retraining'})
        mlflow.log_params({'label_delay_days': LABEL_DELAY_DAYS, 'train_window_months': TRAIN_WINDOW_MONTHS,
                           'min_precision': MIN_PRECISION, 'logreg_max_rows': LOGREG_MAX_ROWS, **best_params})
        for k, s in summary.items():
            mlflow.log_metrics({f'{k}_wf_{name}': v for name, v in s.items()})
        for path in [plot_path, monthly_path, json_path]:
            mlflow.log_artifact(str(path), artifact_path='walk_forward')

    total = time.time() - start_time
    print(f'ℹ️ [INFO] Walk-forward results saved to {json_path}')
    print(f'ℹ️ [INFO] Walk-forward - Total execution time: {total//60} min {total%60:.2f} sec.')


if __name__ == '__main__':
    root = Path(__file__).parent / '..'
    df = pd.read_parquet(root / 'data' / 'preprocessed' / 'PreprocessedDataset.parquet')
    try:
        walk_forward(df, root / 'outputs')
    except Exception as e:
        print(f'⚠️ [SYS] An error ocurred during walk-forward evaluation: {e}.')
        sys.exit(1)
