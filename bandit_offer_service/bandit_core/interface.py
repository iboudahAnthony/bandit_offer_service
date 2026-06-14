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
