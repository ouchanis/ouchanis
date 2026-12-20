# Security & privacy layer (incremental)

## Minimum viable (thesis text)

- State threat model: honest-but-curious cloud/fog, clients trust their own device.  
- Document that **FL avoids shipping raw traces**; only model updates cross links.

## Code stubs

- `transport.py` — optional wrapping of bytes (TLS in real deploy; simulation may be no-op).  
- `crypto_policy.py` — document when to use AES-at-rest for saved updates vs full HE.

Heavy crypto (secure aggregation, homomorphic) belongs here only if scoped explicitly.
