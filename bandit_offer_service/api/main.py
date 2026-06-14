import numpy as np
from contextlib import asynccontextmanager
from fastapi import FastAPI, Depends, HTTPException
from pathlib import Path

from bandit_core import BanditPolicy, LinUCBPolicy
from api.models import NextOfferRequest, NextOfferResponse, FeedbackRequest
from api.dependencies import get_policy, STATE_DIR


def encode_context(raw_context: dict) -> np.ndarray:
    """
    Map raw context dict to a fixed-size feature vector.
    TODO: implement real encoding here.
    """
    n_features = 16
    return np.zeros(n_features, dtype=float)


@asynccontextmanager
async def bandit_lifespan(app: FastAPI):
    policy = LinUCBPolicy(n_actions=10, n_features=16, alpha=0.5)

    if STATE_DIR.exists() and any(STATE_DIR.glob("*")):
        policy.load_state(STATE_DIR)
        print(f"Loaded LinUCB policy from {STATE_DIR}")
    else:
        print(f"No existing policy state; starting fresh")

    app.state.policy = policy

    yield

    policy.save_state(STATE_DIR)
    print(f"Saved LinUCB policy to {STATE_DIR}")


app = FastAPI(lifespan=bandit_lifespan)


@app.post("/next-offer", response_model=NextOfferResponse)
def next_offer(req: NextOfferRequest, policy: BanditPolicy = Depends(lambda app=app: get_policy(app))):
    x = encode_context(req.context)
    action = policy.select_action(x, eligible_actions=req.eligible_actions)

    return NextOfferResponse(
        user_id=req.user_id,
        chosen_action=action,
        scores=None,
        policy_version=req.policy_version or "v1",
    )


@app.post("/feedback")
def feedback(req: FeedbackRequest, policy: BanditPolicy = Depends(lambda app=app: get_policy(app))):
    x = encode_context(req.context)
    policy.update(action=req.action, context=x, reward=req.reward)
    return {"status": "ok"}


@app.post("/admin/reload-policy")
def reload_policy(policy: BanditPolicy = Depends(lambda app=app: get_policy(app))):
    try:
        policy.load_state(STATE_DIR)
        return {"status": "ok", "message": "Policy reloaded from disk"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
