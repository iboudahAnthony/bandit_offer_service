#!/usr/bin/env bash
set -euo pipefail

REPO="bandit_offer_service"

# Create directory structure
mkdir -p "$REPO/bandit_core/algorithms"
mkdir -p "$REPO/api"
mkdir -p "$REPO/tests"
mkdir -p "$REPO/scripts"
mkdir -p "$REPO/notebooks"
mkdir -p "$REPO/policy_state"
mkdir -p "$REPO/.github/workflows"

# ----------------- bandit_core/interface.py -----------------
cat > "$REPO/bandit_core/interface.py" << 'EOF'
import numpy as np
from abc import ABC, abstractmethod
from typing import Optional, Sequence
from pathlib import Path


class BanditPolicy(ABC):
    """
    Base interface for contextual bandit policies.
    """

    def __init__(self, n_actions: int, n_features: int):
        self.n_actions = n_actions
        self.n_features = n_features

    @abstractmethod
    def select_action(
        self,
        context: np.ndarray,
        eligible_actions: Optional[Sequence[int]] = None,
    ) -> int:
        """
        Choose an action index given the current context.
        """
        pass

    @abstractmethod
    def update(
        self,
        action: int,
        context: np.ndarray,
        reward: float,
        **kwargs,
    ) -> None:
        """
        Update the policy from observed (action, context, reward).
        """
        pass

    @abstractmethod
    def save_state(self, path: Path) -> None:
        """
        Save policy state to a directory or file.
        """
        pass

    @abstractmethod
    def load_state(self, path: Path) -> None:
        """
        Load policy state from a directory or file.
        """
        pass

    def reset(self) -> None:
        """
        Optional: reset internal state (override if needed).
        """
        pass
EOF

# ----------------- bandit_core/algorithms/linucb.py -----------------
cat > "$REPO/bandit_core/algorithms/linucb.py" << 'EOF'
import numpy as np
from typing import Optional, Sequence
from pathlib import Path
import json

from bandit_core.interface import BanditPolicy


class LinUCBPolicy(BanditPolicy):
    def __init__(self, n_actions: int, n_features: int, alpha: float = 1.0):
        super().__init__(n_actions=n_actions, n_features=n_features)
        self.alpha = alpha

        self.A = np.array(
            [np.eye(n_features, dtype=float) for _ in range(n_actions)],
            dtype=float,
        )
        self.b = np.zeros((n_actions, n_features), dtype=float)

    def reset(self) -> None:
        self.A[:] = np.eye(self.n_features, dtype=float)
        self.b[:] = 0.0

    def _theta(self) -> np.ndarray:
        thetas = np.empty_like(self.b)
        for a in range(self.n_actions):
            A_a = self.A[a]
            b_a = self.b[a]
            thetas[a] = np.linalg.solve(A_a, b_a)
        return thetas

    def _ucb_scores(
        self,
        context: np.ndarray,
        eligible_actions: Optional[Sequence[int]] = None,
    ) -> np.ndarray:
        x = np.asarray(context, dtype=float).reshape(-1)
        thetas = self._theta()

        if eligible_actions is None:
            eligible_actions = range(self.n_actions)

        scores = np.full(self.n_actions, -np.inf, dtype=float)

        for a in eligible_actions:
            A_a = self.A[a]
            A_inv = np.linalg.inv(A_a)
            theta_a = thetas[a]

            mu_hat = float(theta_a @ x)
            s = float(np.sqrt(x.T @ A_inv @ x))
            scores[a] = mu_hat + self.alpha * s

        return scores

    def select_action(
        self,
        context: np.ndarray,
        eligible_actions: Optional[Sequence[int]] = None,
    ) -> int:
        scores = self._ucb_scores(context, eligible_actions)
        return int(np.argmax(scores))

    def update(
        self,
        action: int,
        context: np.ndarray,
        reward: float,
        **kwargs,
    ) -> None:
        x = np.asarray(context, dtype=float).reshape(-1)
        x_col = x.reshape(-1, 1)

        self.A[action] = self.A[action] + x_col @ x_col.T
        self.b[action] = self.b[action] + reward * x

    def save_state(self, path: Path) -> None:
        if not path.exists():
            path.mkdir(parents=True, exist_ok=True)

        np.save(path / "A.npy", self.A)
        np.save(path / "b.npy", self.b)

        meta = {
            "n_actions": self.n_actions,
            "n_features": self.n_features,
            "alpha": self.alpha,
        }
        with open(path / "meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f)

    def load_state(self, path: Path) -> None:
        if not path.exists():
            raise FileNotFoundError(f"Policy state not found at {path}")

        with open(path / "meta.json", "r", encoding="utf-8") as f:
            meta = json.load(f)

        if meta["n_actions"] != self.n_actions or meta["n_features"] != self.n_features:
            raise ValueError(
                f"Policy shape mismatch: loaded {meta['n_actions']}/{meta['n_features']}, "
                f"expected {self.n_actions}/{self.n_features}"
            )

        self.A = np.load(path / "A.npy").astype(float)
        self.b = np.load(path / "b.npy").astype(float)
EOF

# ----------------- bandit_core/__init__.py -----------------
cat > "$REPO/bandit_core/__init__.py" << 'EOF'
from bandit_core.interface import BanditPolicy
from bandit_core.algorithms.linucb import LinUCBPolicy

__all__ = ["BanditPolicy", "LinUCBPolicy"]
EOF

# ----------------- bandit_core/algorithms/__init__.py -----------------
cat > "$REPO/bandit_core/algorithms/__init__.py" << 'EOF'
from bandit_core.algorithms.linucb import LinUCBPolicy

__all__ = ["LinUCBPolicy"]
EOF

# ----------------- api/models.py -----------------
cat > "$REPO/api/models.py" << 'EOF'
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
EOF

# ----------------- api/dependencies.py -----------------
cat > "$REPO/api/dependencies.py" << 'EOF'
from pathlib import Path

STATE_DIR = Path("policy_state")


def get_policy(app):
    return app.state.policy
EOF

# ----------------- api/main.py -----------------
cat > "$REPO/api/main.py" << 'EOF'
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
EOF

# ----------------- tests/test_linucb.py -----------------
cat > "$REPO/tests/test_linucb.py" << 'EOF'
import numpy as np
from bandit_core import LinUCBPolicy
from pathlib import Path
import tempfile


def test_linucb_select_and_update():
    policy = LinUCBPolicy(n_actions=3, n_features=5, alpha=0.5)
    context = np.random.randn(5)

    action = policy.select_action(context)
    assert 0 <= action < 3

    policy.update(action, context, reward=1.0)
    assert policy.A[action].shape == (5, 5)
    assert policy.b[action].shape == (5,)


def test_linucb_save_load():
    policy = LinUCBPolicy(n_actions=3, n_features=5, alpha=0.7)
    context = np.random.randn(5)
    policy.update(0, context, reward=1.0)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir)
        policy.save_state(path)

        policy2 = LinUCBPolicy(n_actions=3, n_features=5, alpha=0.7)
        policy2.load_state(path)

        assert np.allclose(policy.A, policy2.A)
        assert np.allclose(policy.b, policy2.b)
EOF

# ----------------- scripts/train_demo.py -----------------
cat > "$REPO/scripts/train_demo.py" << 'EOF'
import numpy as np
from pathlib import Path
from bandit_core import LinUCBPolicy

STATE_DIR = Path("policy_state")

policy = LinUCBPolicy(n_actions=10, n_features=16, alpha=0.5)

for t in range(1000):
    context = np.random.randn(16)
    action = policy.select_action(context)
    # Fake reward: 1 if action == 0, else 0
    reward = 1.0 if action == 0 else 0.0
    policy.update(action, context, reward)

policy.save_state(STATE_DIR)
print(f"Saved trained policy to {STATE_DIR}")
EOF

# ----------------- .github/workflows/ci.yml -----------------
cat > "$REPO/.github/workflows/ci.yml" << 'EOF'
name: CI

on:
  push:
    branches: [main]
  pull_request:
    branches: [main]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - name: Set up Python
        uses: actions/setup-python@v5
        with:
          python-version: "3.11"
      - name: Install dependencies
        run: |
          pip install -r requirements.txt
      - name: Run tests
        run: |
          pytest tests/ -v
EOF

# ----------------- requirements.txt -----------------
cat > "$REPO/requirements.txt" << 'EOF'
numpy>=1.24
pydantic>=2.0
fastapi>=0.100
uvicorn>=0.23
pytest>=7.0
EOF

# ----------------- setup.py -----------------
cat > "$REPO/setup.py" << 'EOF'
from setuptools import setup, find_packages

setup(
    name="bandit_offer_service",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "numpy>=1.24",
        "pydantic>=2.0",
        "fastapi>=0.100",
        "uvicorn>=0.23",
    ],
)
EOF

# ----------------- README.md -----------------
cat > "$REPO/README.md" << 'EOF'
# Bandit Offer Service

A contextual bandit service for "next best offer" decisions using LinUCB.

## Features

- LinUCB policy implementation
- Persistence of policy state (A, b matrices)
- FastAPI endpoints:
  - `POST /next-offer`
  - `POST /feedback`
  - `POST /admin/reload-policy`

## Installation

```bash
pip install -e ".[dev]"
```

## Running locally

```bash
uvicorn api.main:app --reload
```

## Tests

```bash
pytest tests/ -v
```
EOF

# ----------------- LICENSE -----------------
cat > "$REPO/LICENSE" << 'EOF'
MIT License

Copyright (c) 2026 Ariel Iboudah

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
EOF

# ----------------- .gitignore -----------------
cat > "$REPO/.gitignore" << 'EOF'
__pycache__/
*.py[cod]
*.egg-info/
.env
.venv/
policy_state/
*.npy
*.json
EOF

# ----------------- notebooks/bandit_experiment.ipynb -----------------
cat > "$REPO/notebooks/bandit_experiment.ipynb" << 'EOF'
{
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# Bandit Experiment Notebook\n",
    "\n",
    "Use this notebook to experiment with LinUCB and other bandit policies."
   ]
  }
 ],
 "metadata": {},
 "nbformat": 4,
 "nbformat_minor": 5
}
EOF

echo "Repository created successfully: $REPO"
echo ""
echo "To push to GitHub:"
echo "  cd $REPO"
echo "  git init"
echo "  git add ."
echo "  git commit -m 'Initial commit: LinUCB contextual bandit service'"
echo "  git branch -M main"
echo "  git remote add origin https://github.com/YOUR_USERNAME/bandit-offer-service.git"
echo "  git push -u origin main"
