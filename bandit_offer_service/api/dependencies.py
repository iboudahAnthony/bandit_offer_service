from pathlib import Path

STATE_DIR = Path("policy_state")


def get_policy(app):
    return app.state.policy
