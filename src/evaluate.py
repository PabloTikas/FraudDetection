import pandas as pd
import numpy as np
from pathlib import Path
import mlflow
import mlflow.sklearn
import mlflow.xgboost
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import (average_precision_score, classification_report, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score)
import time
import json
import sys
from _utils import split_data, MIN_PRECISION

MODELS = {'xgb': ('xgb_model', 'XGBoost (tuned)'), 'logreg': ('logreg_model', 'Logistic Regression (baseline)')}


def _metrics_at(y_true: pd.Series, y_prob: np.ndarray, threshold: float) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        'threshold': float(threshold),
        'precision': float(precision_score(y_true, y_pred, zero_division=0)),
        'recall': float(recall_score(y_true, y_pred, zero_division=0)),
        'f1': float(f1_score(y_true, y_pred, zero_division=0)),
        'flagged': int(tp + fp),
        'confusion_matrix': {'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp)},
        'classification_report': classification_report(y_true, y_pred, output_dict=True, zero_division=0),
    }


def evaluate_model(X_test: pd.DataFrame, y_test: pd.Series) -> None:
    start_time = time.time()

    try:
        mlruns_path = Path(__file__).parent / '../outputs' / 'mlruns.db'
        mlflow.set_tracking_uri('sqlite:///' + str(mlruns_path))

        client = mlflow.tracking.MlflowClient()

        experiment = client.get_experiment_by_name('FraudDetection')
        runs = client.search_runs(
            experiment_ids=[experiment.experiment_id],
            filter_string="tags.pipeline_version = 'v2'",
            order_by=['start_time DESC'],
            max_results=1
        )
        last_run = runs[0]
        run_id = last_run.info.run_id
        logged_models = {m.name: m for m in client.search_logged_models(
            experiment_ids=[experiment.experiment_id],
            filter_string=f"source_run_id = '{run_id}'"
        )}
        models = {
            'xgb': mlflow.xgboost.load_model(logged_models['xgb_model'].artifact_location),
            'logreg': mlflow.sklearn.load_model(logged_models['logreg_model'].artifact_location),
        }
        thresholds = {k: last_run.data.metrics[f'{k}_threshold'] for k in models}
        print(f'ℹ️ [INFO] Models successfully retrieved from run {run_id}.')
    except Exception as e:
        print(f'⚠️ [SYS] An error ocurred while retrieving last trained models: {e}.')
        sys.exit(1)

    try:
        print(f'ℹ️ [INFO] Evaluating models on the most recent period (test set)...')
        results, curves = {}, {}
        for key, model in models.items():
            y_prob = model.predict_proba(X_test)[:, 1]
            precision, recall, _ = precision_recall_curve(y_test, y_prob)
            curves[key] = (precision, recall)
            results[key] = {
                'pr_auc': float(average_precision_score(y_test, y_prob)),
                'roc_auc': float(roc_auc_score(y_test, y_prob)),
                'at_chosen_threshold': _metrics_at(y_test, y_prob, thresholds[key]),
                'at_default_0.5': _metrics_at(y_test, y_prob, 0.5),
            }
            r = results[key]
            op = r['at_chosen_threshold']
            print(f"ℹ️ [INFO] {MODELS[key][1]}: PR-AUC={r['pr_auc']:.4f} | ROC-AUC={r['roc_auc']:.4f}")
            print(f"ℹ️ [INFO]   @threshold {op['threshold']:.4f}: precision={op['precision']:.4f} | recall={op['recall']:.4f} | f1={op['f1']:.4f} | flagged={op['flagged']}")
            print(classification_report(y_test, (y_prob >= op['threshold']).astype(int), digits=4, zero_division=0))
    except Exception as e:
        print(f'⚠️ [SYS] An error ocurred while evaluating models: {e}.')
        sys.exit(1)

    try:
        output_dir = Path(__file__).parent / '../outputs' / 'evaluation'
        output_dir.mkdir(parents=True, exist_ok=True)

        # Precision-recall curve
        fig, ax = plt.subplots(figsize=(7, 5))
        for key, (precision, recall) in curves.items():
            op = results[key]['at_chosen_threshold']
            line, = ax.plot(recall, precision, label=f"{MODELS[key][1]} (PR-AUC {results[key]['pr_auc']:.3f})")
            ax.scatter(op['recall'], op['precision'], color=line.get_color(), zorder=3, edgecolor='black')
        ax.axhline(MIN_PRECISION, linestyle='--', color='grey', linewidth=1, label=f'Precision goal ({MIN_PRECISION})')
        ax.set_xlabel('Recall')
        ax.set_ylabel('Precision')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.set_title('Precision-Recall curve - test set (most recent period)\nDots: thresholds chosen on validation')
        ax.legend(loc='upper right')
        fig.tight_layout()
        pr_curve_path = output_dir / f'{run_id}_pr_curve.png'
        fig.savefig(pr_curve_path, dpi=150)
        plt.close(fig)

        evaluation = {
            'run_id': run_id,
            'pipeline_version': 'v2',
            'threshold_goal': f'max recall s.t. precision >= {MIN_PRECISION}, threshold chosen on validation slice',
            'test_size': int(len(y_test)),
            'test_frauds': int(y_test.sum()),
            'models': results,
        }
        output_path = output_dir / f'{run_id}_evaluation.json'
        with open(output_path, 'w') as f:
            json.dump(evaluation, f, indent=4)

        # Log everything into the same (new) v2 run
        print(f'ℹ️ [INFO] Logging evaluation to MLflow run {run_id}...')
        with mlflow.start_run(run_id=run_id):
            for key, r in results.items():
                op = r['at_chosen_threshold']
                mlflow.log_metrics({
                    f'{key}_test_pr_auc': r['pr_auc'],
                    f'{key}_test_roc_auc': r['roc_auc'],
                    f'{key}_test_precision_at_threshold': op['precision'],
                    f'{key}_test_recall_at_threshold': op['recall'],
                    f'{key}_test_f1_at_threshold': op['f1'],
                    f'{key}_test_flagged_at_threshold': op['flagged'],
                    f'{key}_test_precision_at_0.5': r['at_default_0.5']['precision'],
                    f'{key}_test_recall_at_0.5': r['at_default_0.5']['recall'],
                })
            mlflow.log_artifact(str(pr_curve_path), artifact_path='evaluation')
            mlflow.log_artifact(str(output_path), artifact_path='evaluation')

        print(f'ℹ️ [INFO] Evaluation saved to {output_path}')
        print(f'ℹ️ [INFO] PR curve saved to {pr_curve_path}')
        total_time = time.time() - start_time
        print(f'ℹ️ [INFO] Model Evaluation phase - Total execution time: {total_time//60} min {total_time%60:.2f} sec.')
    except Exception as e:
        print(f'⚠️ [SYS] An error ocurred while logging model evaluation: {e}.')
        sys.exit(1)

if __name__ == '__main__':
    script_dir = Path(__file__).parent
    dataset_path = script_dir / '../data' / 'preprocessed' / 'PreprocessedDataset.parquet'

    df = pd.read_parquet(dataset_path)

    _, X_test, _, y_test = split_data(df)

    evaluate_model(X_test, y_test)
