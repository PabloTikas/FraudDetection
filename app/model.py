import json
import pickle
import pandas as pd

file_name = 'serving_model.pkl'
config_name = 'serving_config.json'


try:
    with open(file_name, 'rb') as f:
        model = pickle.load(f)
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

# v2: the decision threshold is chosen for a stated goal (max recall with precision >= 0.5)
# and exported with the model by src/export_model.py, instead of the default 0.5.
try:
    with open(config_name) as f:
        THRESHOLD = float(json.load(f)['threshold'])
except Exception as e:
    print(f"Error loading serving config, falling back to threshold 0.5: {e}")
    THRESHOLD = 0.5


FEATURE_ORDER = [
    'amount', 'use_chip', 'merchant_city', 'errors', 'current_age', 'gender',
    'latitude', 'longitude', 'per_capita_income', 'yearly_income', 'total_debt',
    'credit_score', 'num_credit_cards', 'card_brand', 'card_type', 'has_chip',
    'num_cards_issued', 'credit_limit', 'merchant_category', 'trans_count_cli',
    'avg_amount_cli', 'max_amount_cli', 'trans_count_card', 'hour', 'day_of_week',
    'month', 'day', 'days_since_acct_open', 'days_until_expiration',
    'years_since_pin_change', 'years_retired'
]

CAT_COLUMNS = ['use_chip', 'merchant_city', 'errors', 'gender', 'card_brand', 'card_type', 'has_chip', 'merchant_category']

def predict_pipeline(X) -> tuple[int, float]:
    pred_df = pd.DataFrame([X.model_dump()])[FEATURE_ORDER]

    for col in CAT_COLUMNS:
        pred_df[col] = pred_df[col].astype('category')

    y_prob = float(model.predict_proba(pred_df)[:,1][0])
    y_pred = int(y_prob >= THRESHOLD)
    return y_pred, y_prob