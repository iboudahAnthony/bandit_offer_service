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
