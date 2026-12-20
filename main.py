from fastapi import FastAPI, HTTPException, Query
import pandas as pd
from pathlib import Path

from app.model_loader import model
from app.explainability import explain_invoice


# 1. Create FastAPI application
app = FastAPI(
    title="InvoiceIQ - AR Prediction System",
    description="API for invoice payment prediction, customer risk, cash flow and SHAP explanations.",
    version="1.0.0"
)


# 2. Define project paths
BASE_DIR = Path(__file__).resolve().parent.parent.parent

DATA_PATH = (
    BASE_DIR
    / "Task_1_Data_Cleaning"
    / "cleaned_AR_dataset.csv"
)

RISK_PATH = (
    BASE_DIR
    / "Task_6_Risk_Scoring_Cash_Flow_Forecasting"
    / "customer_risk_table.csv"
)

CASHFLOW_PATH = (
    BASE_DIR
    / "Task_6_Risk_Scoring_Cash_Flow_Forecasting"
    / "cash_flow_forecast.csv"
)


# 3. Load invoice dataset
df = pd.read_csv(DATA_PATH)

df["invoice_id"] = df["invoice_id"].astype(str)

df["invoice_date"] = pd.to_datetime(df["invoice_date"])
df["due_date"] = pd.to_datetime(df["due_date"])


# 4. Feature engineering
df["payment_term_days"] = (
    df["due_date"] - df["invoice_date"]
).dt.days

df["invoice_month"] = df["invoice_date"].dt.month
df["invoice_quarter"] = df["invoice_date"].dt.quarter
df["invoice_weekday"] = df["invoice_date"].dt.weekday

df["is_month_end"] = (
    df["invoice_date"].dt.is_month_end.astype(int)
)


# 5. Select model features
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


# 6. Health check endpoint
@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "message": "InvoiceIQ API is running"
    }


# 7. Invoice payment prediction endpoint
@app.get("/invoice/{invoice_id}")
def get_invoice_prediction(invoice_id: str):

    invoice = df[
        df["invoice_id"] == str(invoice_id)
    ]

    if invoice.empty:
        raise HTTPException(
            status_code=404,
            detail="Invoice not found"
        )

    invoice_data = invoice[features]

    predicted_days = model.predict(invoice_data)[0]

    expected_date = (
        invoice.iloc[0]["invoice_date"]
        + pd.Timedelta(days=round(predicted_days))
    )

    return {
        "invoice_id": invoice_id,
        "predicted_days_to_pay": round(
            float(predicted_days), 2
        ),
        "expected_payment_date": expected_date.strftime(
            "%Y-%m-%d"
        )
    }


# 8. Load customer risk data
customer_risk_df = pd.read_csv(RISK_PATH)


# 9. Customer risk endpoint with pagination
@app.get("/customers/risk")
def get_customer_risk(
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=500)
):

    paginated_data = customer_risk_df.iloc[
        skip : skip + limit
    ]

    return paginated_data.to_dict(
        orient="records"
    )


# 10. Load cash flow forecast
cashflow_df = pd.read_csv(CASHFLOW_PATH)


# 11. Cash flow forecast endpoint
@app.get("/cashflow")
def get_cashflow_forecast():

    return cashflow_df.to_dict(
        orient="records"
    )


# 12. SHAP explanation endpoint
@app.get("/explain/{invoice_id}")
def get_invoice_explanation(invoice_id: str):

    invoice = df[
        df["invoice_id"] == str(invoice_id)
    ]

    if invoice.empty:
        raise HTTPException(
            status_code=404,
            detail="Invoice not found"
        )

    if invoice.iloc[0]["payment_status"] != "Paid":
        raise HTTPException(
            status_code=400,
            detail="SHAP explanation is available only for paid invoices."
        )

    invoice_data = invoice[features]

    reasons = explain_invoice(invoice_data)

    return {
        "invoice_id": invoice_id,
        "prediction_target": "days_to_pay",
        "explanation": reasons
    }