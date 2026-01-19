import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# Load dataset
df = pd.read_csv("data/loan_approval_dataset.csv")
df.columns = df.columns.str.strip()

# Drop ID
if "loan_id" in df.columns:
    df.drop(columns=["loan_id"], inplace=True)

# Clean text
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].str.strip()

# Target mapping
df["loan_status"] = df["loan_status"].map({
    "Approved": 0,
    "Rejected": 1
})

# Categorical encoding
categorical_cols = ["education", "self_employed"]
encoders = {}

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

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

X = df[FEATURE_COLUMNS]
y = df["loan_status"]

X_train, _, y_train, _ = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    class_weight="balanced",
    random_state=42
)

model.fit(X_train_scaled, y_train)

# Save artifacts
joblib.dump(model, "model/loan_default_model.pkl")
joblib.dump(scaler, "model/scaler.pkl")
joblib.dump(encoders, "model/encoders.pkl")

print("✅ Training completed successfully")
