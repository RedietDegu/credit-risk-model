from pydantic import BaseModel
from typing import Optional

class PredictRequest(BaseModel):
    total_amount: float
    avg_amount: float
    tx_count: float
    std_amount: float
    total_value: float
    avg_value: float
    avg_tx_hour: float
    avg_tx_weekday: float

    CurrencyCode: Optional[str] = None
    CountryCode: Optional[float] = None
    ProviderId: Optional[str] = None
    ProductCategory: Optional[str] = None
    ChannelId: Optional[str] = None
    PricingStrategy: Optional[float] = None

class PredictResponse(BaseModel):
    risk_probability: float
    credit_score: int
    is_high_risk: int
