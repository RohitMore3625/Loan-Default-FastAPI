import pandas as pd

FEATURE_COLUMNS = [
    "education",
    "self_employed",
    "income_annum",
    "loan_amount",
    "loan_term",
    "cibil_score",
    "residential_assets_value",
    "commercial_assets_value",
    "luxury_assets_value",
    "bank_asset_value"
]

def preprocess_input(input_data, encoders, scaler):
    df = pd.DataFrame([input_data])
    df = df[FEATURE_COLUMNS]

    for col in ["education", "self_employed"]:
        if df[col].iloc[0] not in encoders[col].classes_:
            raise ValueError(
                f"Invalid value '{df[col].iloc[0]}' for {col}. "
                f"Allowed values: {list(encoders[col].classes_)}"
            )
        df[col] = encoders[col].transform(df[col])

    return scaler.transform(df)
