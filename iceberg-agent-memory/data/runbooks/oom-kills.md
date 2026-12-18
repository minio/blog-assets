# Runbook: out-of-memory kills

A container that is killed for memory restarts with exit code 137. Confirm with the kernel log that the kill came from the memory limit and not from node pressure. Compare the working set over the last day with the limit. A slow climb points to a leak, and a sudden jump points to one large request or batch. For a leak, restart the service on a schedule as a stopgap and open a bug with a heap profile. For a jump, cap the batch size or the request body size. Raise the limit only when the working set is steady and close to the limit under normal load.
