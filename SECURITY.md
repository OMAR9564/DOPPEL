# Security Policy

## Reporting a Vulnerability

Report security vulnerabilities to [security@example.com](mailto:security@example.com).
Do not open public issues for security vulnerabilities.

## Scope

- Biometric data (face embeddings) stored as SQLite BLOBs
- Image uploads processed in memory, not persisted beyond enrollment
- No encryption at rest for SQLite database
- No TLS termination (use reverse proxy for production)

## Biometric Data Handling

- Embeddings stored as float32 binary blobs (2048 bytes per face)
- Original images are NOT persisted after processing
- Embedding vectors are NEVER returned in API responses
- Database file location: `data/faces.db` (configurable via `DOPPEL_DATA_DIR`)
- No built-in consent management — deployer responsibility

## Best Practices

1. Run behind a TLS-terminating reverse proxy (nginx, Caddy)
2. Restrict API access via firewall or VPN
3. Encrypt the data volume at rest
4. Implement authentication for production deployments
5. Regular database backups
6. Monitor access logs for abuse
