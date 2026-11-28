import pandas as pd
from xgboost import XGBClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from pathlib import Path
import json
import sys
import time
import mlflow
import mlflow.sklearn
import mlflow.xgboost
from _utils import split_data, split_validation, choose_threshold, MIN_PRECISION, VAL_SIZE

PIPELINE_VERSION = 'v2'

# Logistic regression is fit on the most recent rows of the fit period only, to stay within memory
# (~16 GB RAM, one-hot + scaled design matrix). Set to None to use the whole fit period.
LOGREG_MAX_ROWS = 2_000_000


def build_logreg(X: pd.DataFrame) -> Pipeline:
    cat_cols = X.select_dtypes(include='category').columns.tolist()
    num_cols = [c for c in X.columns if c not in cat_cols]

    preprocessor = ColumnTransformer([
        ('num', Pipeline([
            ('impute', SimpleImputer(strategy='median', add_indicator=True)),
            ('scale', StandardScaler()),
        ]), num_cols),
        ('cat', OneHotEncoder(handle_unknown='infrequent_if_exist', max_categories=30), cat_cols),
    ])

    return Pipeline([
        ('preprocess', preprocessor),
        ('clf', LogisticRegression(class_weight='balanced', max_iter=1000, random_state=123)),
    ])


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
            mlflow.log_params({'val_size': VAL_SIZE, 'min_precision': MIN_PRECISION, 'logreg_max_rows': LOGREG_MAX_ROWS})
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

            # --- Logistic regression baseline ---
            print(f'ℹ️ [INFO] Training Logistic Regression baseline...')
            X_lr, y_lr = X_fit, y_fit
            if LOGREG_MAX_ROWS is not None and len(X_fit) > LOGREG_MAX_ROWS:
                X_lr, y_lr = X_fit.iloc[-LOGREG_MAX_ROWS:], y_fit.iloc[-LOGREG_MAX_ROWS:]
            logreg = build_logreg(X_lr)
            logreg.fit(X_lr, y_lr)

            # --- Threshold selection on validation ---
            for prefix, model in [('xgb', xgb_model_tuned), ('logreg', logreg)]:
                val_prob = model.predict_proba(X_val)[:, 1]
                op = choose_threshold(y_val, val_prob)
                mlflow.log_metrics({
                    f'{prefix}_threshold': op['threshold'],
                    f'{prefix}_val_pr_auc': average_precision_score(y_val, val_prob),
                    f'{prefix}_val_precision_at_threshold': op['precision'],
                    f'{prefix}_val_recall_at_threshold': op['recall'],
                    f'{prefix}_val_goal_met': float(op['goal_met']),
                })
                goal = 'goal met' if op['goal_met'] else f'precision >= {MIN_PRECISION} NOT reachable, using max-F1'
                print(f"ℹ️ [INFO] {prefix}: threshold={op['threshold']:.4f} | val precision={op['precision']:.4f} | val recall={op['recall']:.4f} ({goal}).")

            mlflow.xgboost.log_model(xgb_model_tuned, name='xgb_model')
            mlflow.sklearn.log_model(logreg, name='logreg_model')

        print(f'ℹ️ [INFO] Models successfully trained.')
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
