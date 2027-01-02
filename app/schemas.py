from typing import Annotated, List
from pydantic import BaseModel, Field, StringConstraints

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]


class PredictRequest(BaseModel):
    text: Text = Field(description="A customer's banking query")


class BatchRequest(BaseModel):
    texts: List[Text] = Field(min_length=1, max_length=64)


class IntentScore(BaseModel):
    intent: str
    confidence: float


class Prediction(BaseModel):
    intent: str
    confidence: float = Field(description="Calibrated probability of the top intent")
    needs_human_review: bool = Field(description="True when confidence is below the review threshold")
    top_intents: List[IntentScore]


class BatchResponse(BaseModel):
    predictions: List[Prediction]
