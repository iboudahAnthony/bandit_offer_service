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
