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
