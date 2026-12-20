"""Evaluate a saved SB3 model on test_gateway.

Planned implementation:
- Mirror metrics from notebook: accuracy, F1, FPR, confusion matrix, count of "continue" actions.
- deterministic=True for policy.predict.
- Export JSON next to federated/ and baseline reports for thesis tables.
"""
