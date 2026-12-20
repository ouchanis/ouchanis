"""Unattended, resumable runs of the revision experiments on one machine.

``python -m vm.runner run`` splits the revision schedule into one job per
(experiment, seed), runs several jobs at once, writes every finished result
to a campaign folder, copies that folder to a save location (OneDrive by
default on Windows) after each job and every few minutes, and rebuilds the
LaTeX tables and TikZ figures from whatever has finished. See vm/README.md.
"""
