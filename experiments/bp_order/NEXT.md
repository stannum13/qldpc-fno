# Prompts for a fresh terminal Codex session

Use these in order from this repository. A CPU is sufficient for the first two.

## 1. Establish the baseline

Read docs/bp-order-results.md, experiments/bp_order/README.md and the code and
evidence they link to. Work on a new branch off research/bp-order-screen.
Preserve local edits and frozen campaign inputs. Reproduce the smoke profiles
and focused tests with the pinned versions. Verify completed results against
the compressed ledgers. Treat all previous shots as spent for future claims.
Report any discrepancy before using this baseline.

## 2. Is keeping the earlier candidate worth its repair cost?

Implement a CPU experiment comparing the existing gated 48/96 selector,
single 48 and 96, a single-pass iteration budget chosen on development data
to match latency, and at least one intermediate checkpoint. Keep an
unchanged pinned serial BP-LSD comparator. Profile BP and LSD separately
on identical hardware, with warmup, fixed threads and batches, randomized
arm order, p50/p95/p99 latency and throughput. Include all transfers and
selection costs. Use fresh independent Z-error streams on lp(3,7)_16
at p=0.03, 0.0375 and 0.045. Predeclare one primary paired comparison,
new seeds, sample sizes and stopping rule before scoring. Count invalid
syndromes as failures and verify residuals modulo stabilizers. Save paired
rescues, harms, uncertainty intervals, per-shot traces and reproducible tests.
Keep changes on the new branch and commit them. Leave main unchanged.

## 3. Optional GPU parity and throughput

Only proceed on an available CUDA device. Port the gated BP state update
with explicit FP32 add order, fixed flooding semantics and no fast math.
Keep CPU LSD as a measured fallback. Use development fixtures to locate
the first CPU/GPU difference in messages or hard decisions. Validate
every final syndrome and logical residual. Benchmark end-to-end including
packing, device synchronization, compaction and repair transfers. Compare
against a single pass at equal latency. Keep any GPU performance claims
separate from CPU accuracy findings. Record GPU, driver, versions and flags.
