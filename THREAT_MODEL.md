# Pilot threat model and operating boundaries

## Intended use

This is a single-machine research demonstration with three cooperative clients. Keep both Flower listeners bound to 127.0.0.1. A single user account can read all folders, including credentials, summaries and data. There is no physical or OS-level separation between the organizations. Raw traffic, labels, checkpoints, fitted scalers, authentication keys and masking material are sensitive. Keep generated directories private.

## What each process receives

The main baseline sends client model parameters, sample counts, training loss, timing and validation metrics over local Flower gRPC. The server persists global checkpoints and per-client metrics. The local orchestration, preprocessing, split audit and cross-node evaluation utilities can read multiple nodes' files. They are offline utilities outside the Flower server. Run those duties separately at each organization before considering a distributed deployment.

## Protected demonstration

- An offline setup process creates a fresh local server certificate with one-day validity. Clients use this certificate as their trust root. The server verifies HMAC-SHA256 tags with distinct client keys over message type, round, count, metrics, and either masked tensors or evaluation loss. This authenticates replies at aggregation. It does not authenticate connections at admission. Mutual TLS is absent.
- The setup process acts as a trusted dealer. It generates new random 64-bit additive pads for every layer and round, summing to zero modulo 2^64. Clients multiply parameters by their training counts, round with a fixed scale of 2^24, check bounds and add their pads. Only the three-client sum is decoded. A client consumes its pad file once. The protected server refuses to restart with the same configuration. Generate a fresh configuration after any interruption.
- Every client is required. Missing clients, duplicate identities or invalid tags abort aggregation. A client can still misreport counts, metrics or parameters. The filter in the research simulation sees individual model changes and is incompatible with this masked mode.
- Timing, counts, metrics, aggregate weights and releases across rounds can reveal information. The demo assumes an honest server following the protocol, an honest dealer, no collusion, and no compromise of the common operating system. File deletion does not guarantee secure erasure. No differential privacy budget, malicious-server defense or dropout recovery is provided.
- SQLite stores an import history with checkpoint hashes. Anyone with local write access can change the database. The log is useful for experiment tracking and has no independent integrity authority.

## Before any external deployment

Keep this demo private. A real deployment would require isolated hosts and permissions, mutual authentication and admission control, managed key rotation, a reviewed secure aggregation protocol with a defined dropout threshold, protected storage and audit retention, and a data-owner decision on differential privacy and released metrics. Test availability, privacy and accuracy on appropriate data. The current experiment does not establish suitability for operational intrusion detection.
