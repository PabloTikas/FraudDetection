import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import average_precision_score
from pathlib import Path
import json
import sys
import time
import mlflow
import mlflow.xgboost
from _utils import split_data, split_validation, choose_threshold, MIN_PRECISION, VAL_SIZE

PIPELINE_VERSION = 'v2'


def train_model(X_train: pd.DataFrame, y_train: pd.Series) -> None:
    start_time = time.time()

    try:
        params_path = Path(__file__).parent / '../outputs' / 'tuning' / 'best_params.json'
        with open(params_path, 'r') as f:
            data = json.load(f)
            best_params = data['best_params']
            best_value = data['best_value']
        print(f'ℹ️ [INFO] Hyperparameters successfully retrieved from {params_path}.')
    except Exception as e:
        print(f'⚠️ [SYS] An error ocurred while retrieving optimal hyperparameters: {e}.')
        sys.exit(1)

    # v2: hold out the most recent slice of the training period to choose decision thresholds
    X_fit, X_val, y_fit, y_val = split_validation(X_train, y_train)
    print(f'ℹ️ [INFO] Fit shape: {X_fit.shape} | Validation shape: {X_val.shape} (fraud rate {y_val.mean():.5f}).')

    # Experiment tracking with MLFlow. A NEW run is created; previous runs are left untouched.
    try:
        mlflow_path = Path(__file__).parent / '../outputs' / 'mlruns.db'
        mlflow.set_tracking_uri('sqlite:///' + str(mlflow_path))
        mlflow.set_experiment('FraudDetection')
        with mlflow.start_run(run_name=f'{PIPELINE_VERSION}_time_split_no_leakage'):
            mlflow.set_tags({
                'pipeline_version': PIPELINE_VERSION,
                'split': 'time-based (train earlier, test most recent 20%)',
                'aggregates': 'point-in-time, label-free',
                'threshold_goal': f'max recall s.t. precision >= {MIN_PRECISION} (chosen on validation)',
            })
            mlflow.log_params({'val_size': VAL_SIZE, 'min_precision': MIN_PRECISION})
            mlflow.log_metric('Tuning PR-AUC score', best_value)
            mlflow.log_params(best_params)

            # --- XGBoost with tuned hyperparameters ---
            print(f'ℹ️ [INFO] Training XGBoost...')
            xgb_model_tuned = XGBClassifier(
                enable_categorical=True,
                tree_method='hist',
                eval_metric='aucpr',
                random_state=123,
                **best_params
            )
            xgb_model_tuned.fit(X_fit, y_fit)

            # --- Threshold selection on validation ---
            val_prob = xgb_model_tuned.predict_proba(X_val)[:, 1]
            op = choose_threshold(y_val, val_prob)
            mlflow.log_metrics({
                'xgb_threshold': op['threshold'],
                'xgb_val_pr_auc': average_precision_score(y_val, val_prob),
                'xgb_val_precision_at_threshold': op['precision'],
                'xgb_val_recall_at_threshold': op['recall'],
                'xgb_val_goal_met': float(op['goal_met']),
            })
            goal = 'goal met' if op['goal_met'] else f'precision >= {MIN_PRECISION} NOT reachable, using max-F1'
            print(f"ℹ️ [INFO] xgb: threshold={op['threshold']:.4f} | val precision={op['precision']:.4f} | val recall={op['recall']:.4f} ({goal}).")

            mlflow.xgboost.log_model(xgb_model_tuned, name='xgb_model')

        print(f'ℹ️ [INFO] Model successfully trained.')
        print(f'ℹ️ [INFO] Artifacts saved to {mlflow_path}.')

        total_time = time.time() - start_time
        print(f'ℹ️ [INFO] Model Training phase - Total execution time: {total_time//60} min {total_time%60:.2f} sec.')
    except Exception as e:
        print(f'⚠️ [SYS] An error ocurred while training the model: {e}.')
        sys.exit(1)


if __name__ == '__main__':

    script_dir = Path(__file__).parent
    dataset_path = script_dir / '../data' / 'preprocessed' / 'PreprocessedDataset.parquet'

    df = pd.read_parquet(dataset_path)

    X_train, _, y_train, _ = split_data(df)

    train_model(X_train, y_train)


# To visualize MLFlow UI, use command in root directory: mlflow ui --backend-store-uri sqlite:///outputs/mlruns.db
