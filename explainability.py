
import shap
import pandas as pd
from pathlib import Path

from app.model_loader import model


# --------------------------------------------------
# 1. Define dataset path
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent.parent

DATA_PATH = (
    BASE_DIR
    / "Task_1_Data_Cleaning"
    / "cleaned_AR_dataset.csv"
)


# --------------------------------------------------
# 2. Load and prepare dataset
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

df["invoice_date"] = pd.to_datetime(df["invoice_date"])
df["due_date"] = pd.to_datetime(df["due_date"])

df["payment_term_days"] = (
    df["due_date"] - df["invoice_date"]
).dt.days

df["invoice_month"] = df["invoice_date"].dt.month
df["invoice_quarter"] = df["invoice_date"].dt.quarter
df["invoice_weekday"] = df["invoice_date"].dt.weekday
df["is_month_end"] = (
    df["invoice_date"].dt.is_month_end.astype(int)
)


# --------------------------------------------------
# 3. Select paid invoices
# --------------------------------------------------

paid_df = df[df["payment_status"] == "Paid"].copy()


# --------------------------------------------------
# 4. Select model features
# --------------------------------------------------

features = [
    "quantity",
    "unit_price",
    "discount_percent",
    "tax_percent",
    "subtotal",
    "discount_amount",
    "tax_amount",
    "shipping_cost",
    "total_amount",
    "payment_term_days",
    "invoice_month",
    "invoice_quarter",
    "invoice_weekday",
    "is_month_end",
    "customer_country",
    "product_category",
    "currency",
    "payment_method",
    "order_channel"
]

X = paid_df[features]


# --------------------------------------------------
# 5. Prepare SHAP background data
# --------------------------------------------------

background = X.sample(
    n=100,
    random_state=42
)


# --------------------------------------------------
# 6. Access trained Ridge model and preprocessor
# --------------------------------------------------

preprocessor = model.named_steps["preprocessor"]

ridge_model = model.named_steps["model"]

background_transformed = preprocessor.transform(background)

feature_names = preprocessor.get_feature_names_out()


# --------------------------------------------------
# 7. Create SHAP explainer
# --------------------------------------------------

explainer = shap.LinearExplainer(
    ridge_model,
    background_transformed,
    feature_names=feature_names
)


# --------------------------------------------------
# 8. Explain individual invoice predictions
# --------------------------------------------------

def explain_invoice(invoice_data, top_n=5):

    transformed_data = preprocessor.transform(invoice_data)

    shap_values = explainer(transformed_data)

    values = shap_values[0].values

    explanation_df = pd.DataFrame({
        "feature": feature_names,
        "shap_value": values
    })

    explanation_df["importance"] = (
        explanation_df["shap_value"].abs()
    )

    top_reasons = explanation_df.sort_values(
        by="importance",
        ascending=False
    ).head(top_n)

    reasons = []

    for _, row in top_reasons.iterrows():

        direction = (
            "increases"
            if row["shap_value"] > 0
            else "decreases"
        )

        reasons.append({
            "feature": row["feature"],
            "impact": round(float(row["shap_value"]), 3),
            "direction": direction
        })

    return reasons
