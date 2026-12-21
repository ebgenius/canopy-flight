# Security

This project runs simulations only. It has no hardware deployment interface.

Use [private vulnerability reporting](https://github.com/ebgenius/canopy-flight/security/advisories/new) for security issues if enabled. Otherwise contact the maintainer privately using their [GitHub profile](https://github.com/ebgenius). Keep proof-of-concept details and credentials out of public issues.

Run experiments with unprivileged accounts. Use the locked environment and the verified checkpoint. The inference loader expects a specific SHA-256 and uses PyTorch's weights-only mode. The local adapter format uses numeric NumPy arrays with pickle disabled. Only load trusted experiment files.

Report simulation regressions through the flight issue form. Include a seed and an abbreviated log without personal paths.
