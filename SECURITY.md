# Security and responsible data handling

This is a private course research prototype, not a production service or clinical device.

- Use only consented recordings. Keep raw sensor uploads, individual prediction sequences and identifying metadata outside Git. Use approved private storage for data exchange.
- The recorder and monitor use a shared bearer token; anyone with the token may view, upload or delete sessions. Do not publish recorder/monitor URLs or share tokens with unauthorized users.
- A shared Gradio tunnel requires the main-page login but does not replace the recorder token. Run locally unless a temporary supervised phone session requires HTTPS access.
- Keep credentials in environment variables or a secure local mechanism. Do not commit logs with access links. Revoke/rotate tokens if accidentally exposed.
- Only load trusted model checkpoints from the verified repository; do not load untrusted pickle-based weights.
- Report potential vulnerabilities or accidentally exposed recordings privately to the project team. Do not post secrets or personal data in GitHub issues.

Before public deployment, review per-user permissions, authorization for deletion, rate limiting, HTTPS configuration, retention and deletion policy, and dependency vulnerability management. The project does not claim to be ready for production.
