"""Policy notes and optional helpers for encryption at rest / in transit.

Planned content:
- Table: what is encrypted (saved checkpoints on disk? wire blobs?).
- When **not** worth it: dev iteration; already using VPN/TLS.
- When **worth it**: public demo, stored artifacts on shared disk, compliance story.

Optional code later: encrypt_file(path, key), decrypt_file — only if students commit to key management story.
"""
