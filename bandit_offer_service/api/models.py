from typing import Dict, Any, List, Optional
from pydantic import BaseModel


class NextOfferRequest(BaseModel):
    user_id: str
    context: Dict[str, Any]
    eligible_actions: Optional[List[int]] = None
    policy_version: Optional[str] = None


class NextOfferResponse(BaseModel):
    user_id: str
    chosen_action: int
    scores: Optional[List[float]] = None
    policy_version: str


class FeedbackRequest(BaseModel):
    user_id: str
    action: int
    context: Dict[str, Any]
    reward: float
    policy_version: str
