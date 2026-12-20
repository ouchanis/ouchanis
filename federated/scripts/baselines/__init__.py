"""Per-approach training and evaluation scripts for the thesis baseline matrix.

Each script in this folder maps row-for-row onto the baseline-table approaches
(centralized RF, centralized DRL, local-only DRL, FedAvg + DRL, standard HFL,
HFL + DRL) so they can be run independently from the same CLI surface and
write self-contained JSON + Markdown reports under ``reports/baselines/``.
"""
