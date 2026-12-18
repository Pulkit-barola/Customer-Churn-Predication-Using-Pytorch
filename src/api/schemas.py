"""Pydantic request and response schemas for the Customer Churn FastAPI service."""

from typing import Literal, Optional

from pydantic import BaseModel, Field


class CustomerFeatures(BaseModel):
    """Input schema representing a single telecom customer's profile and usage."""

    customerID: Optional[str] = Field(default=None, description="Optional customer identifier")
    gender: Literal["Male", "Female"] = Field(default="Female")
    SeniorCitizen: int | Literal["Yes", "No"] = Field(default=0)
    Partner: Literal["Yes", "No"] = Field(default="Yes")
    Dependents: Literal["Yes", "No"] = Field(default="No")
    tenure: int = Field(ge=0, le=120, description="Months with the company")
    PhoneService: Literal["Yes", "No"] = Field(default="Yes")
    MultipleLines: Literal["Yes", "No", "No phone service"] = Field(default="No")
    InternetService: Literal["DSL", "Fiber optic", "No"] = Field(default="Fiber optic")
    OnlineSecurity: Literal["Yes", "No", "No internet service"] = Field(default="No")
    OnlineBackup: Literal["Yes", "No", "No internet service"] = Field(default="No")
    DeviceProtection: Literal["Yes", "No", "No internet service"] = Field(default="No")
    TechSupport: Literal["Yes", "No", "No internet service"] = Field(default="No")
    StreamingTV: Literal["Yes", "No", "No internet service"] = Field(default="Yes")
    StreamingMovies: Literal["Yes", "No", "No internet service"] = Field(default="Yes")
    Contract: Literal["Month-to-month", "One year", "Two year"] = Field(
        default="Month-to-month"
    )
    PaperlessBilling: Literal["Yes", "No"] = Field(default="Yes")
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ] = Field(default="Electronic check")
    MonthlyCharges: float = Field(ge=0.0, le=500.0, description="Monthly bill in USD")
    TotalCharges: Optional[float | str] = Field(
        default=None, description="Total charges billed to date"
    )


class PredictionRequest(BaseModel):
    """Single customer prediction request."""

    customer: CustomerFeatures
    model_name: Literal["pytorch", "logistic_regression", "random_forest"] = Field(
        default="pytorch"
    )
    threshold: float = Field(default=0.5, ge=0.05, le=0.95)


class BatchPredictionRequest(BaseModel):
    """Batch prediction request."""

    customers: list[CustomerFeatures] = Field(min_length=1, max_length=1000)
    model_name: Literal["pytorch", "logistic_regression", "random_forest"] = Field(
        default="pytorch"
    )
    threshold: float = Field(default=0.5, ge=0.05, le=0.95)


class PredictionResponse(BaseModel):
    """Prediction response for a single customer."""

    prediction_id: int
    customer_id: Optional[str]
    model_name: str
    churn_probability: float
    churn_prediction: int
    churn_label: Literal["Yes", "No"]
    risk_level: Literal["Low", "Medium", "High"]


class BatchPredictionResponse(BaseModel):
    """Batch prediction response."""

    count: int
    predictions: list[PredictionResponse]
