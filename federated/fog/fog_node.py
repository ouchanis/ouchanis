"""Fog node: aggregates client updates under its cluster.

Planned implementation:
- Attributes: fog_id, list of client_ids, aggregator (fedavg).
- Methods: receive_updates(), aggregate(), get_fog_model(), push_to_cloud().
- Optional: cache last global model, apply reputation weights later (thesis extension).
"""
