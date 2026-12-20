"""Cloud server: second-level aggregation over fog models.

Planned implementation:
- Receive fog model + sample count (sum of client n across that fog).
- Weighted FedAvg across fogs.
- Broadcast global_model to all fogs (then clients) each round.
- Optional: hold server-side test DataLoader; never train on it—eval only.
"""
