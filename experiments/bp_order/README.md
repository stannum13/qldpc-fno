# Does changing only the addition order help BP?

Exploratory CPU study on the repository's LP(3,7) seed, separate from all
planar and campaign inputs. No old scored shots, model checkpoints, or release
paths. Floating-point addition loses associativity under rounding. Permuting
its operands changes no exact sum. This is separate from noncommuting quantum
operators and from rescheduling graph updates, which changes message freshness.

## Protocol

* Use independent Z errors at p=0.0375. Check CSS invariants, k=744, and all
  paired syndromes. Sample 512 development and 2,048 evaluation shots from
  independent PCG64 streams (421906184, 421906185). The unit is one shot.
* Run synchronous normalized min-sum for 48 iterations with check scale 0.75,
  variable messages clipped to ±32 and hard bit 1 iff posterior LLR < 0.
  Record the first valid hard decision, continuing all lanes for measurement.
  On a miss use standalone LSD_E order 5 with final signed posterior LLRs.
  Check final syndrome separately. Invalid corrections fail. Among valid
  ones score the residual with the full logical X basis.
* Forward uses increasing check index within each column. Hold the prior first
  in every left fold. Reverse or independently permute each variable's edge
  order (one seeded schedule, reused across shots). Apply to posterior and
  recipient-excluded sums. Replay forward from scratch and abort on change.
  Include forward with Gaussian LLR noise (SD 0.001), forward at 96 steps,
  binary64 forward initialized with the same rounded prior, and the repo's
  serial BP-LSD as context. Binary64 is a sensitivity check, not exact BP.
* Compare two-pass ensembles with forward as incumbent. Choose a valid
  candidate of lower Hamming weight, retaining the incumbent on ties. Report
  paired rescues and harms, exact two-sided sign tests on discordant failures,
  oracle rescues, syndrome validity, raw versus logically distinct candidates,
  and BP misses rescued before LSD. Two passes match BP iterations, not
  measured runtime. Long BP has only one repair opportunity. Record actual
  repair counts and batch times separately.
* At step 12, predict forward post-repair failure from the relative L2 distance
  between forward and reverse posterior vectors. Compare AUROC and top-quarter
  recall to unsatisfied checks and smallest absolute LLR. Include an analysis
  restricted to shots still unresolved by step 12. Later divergence is
  diagnostic only. The probe itself requires a second trajectory.
* Train a small ridge policy on development outcomes. Given forward-only
  features (step-12 violations, margin, weak-bit count and BP nonconvergence),
  predict paired gain for adding reverse or random to forward. Spend a second
  pass on the highest predicted quarter, taking the predicted better action.
  Compare against random routing, violations routing, and the development-best
  fixed action at equal second-pass count. This is offline policy evaluation
  from complete potential outcomes, with no truth available at decision time.
* Separately enumerate a designed eight-qubit degeneracy example. Only this
  example has an exact cancellation reference. A BP rescue on a random LP shot
  alone does not identify a symmetry trap.

All endpoints are exploratory. A mechanism in the fixture, trajectory divergence,
an oracle gain, or a faster-looking batch time cannot establish a decoder advantage.
Require an independent, latency-matched replication before making that claim.

## Independent follow-up design

The first evaluation showed 18 rescues from a jittered candidate and no rescues
from order changes. Test the new hypothesis on separate PCG64 streams
901416772 (1,024 development) and 901416773 (4,096 evaluation). Keep all
numerics and selection rules unchanged. Omit canonical and binary64 context
arms. Repeat all forward replay checks.

Primary contrast is forward + jitter versus forward + reverse on paired
post-repair failures, two-sided exact binomial test on discordances at 0.05.
A key competitive control retains the weight-selected better candidate from
iterations 48 and 96 of forward BP. The 96-step trace is recomputed from
scratch for measurement. Its first 48 steps are identical to forward so a
shared-prefix implementation needs 96 steps and at most two repairs, as does
a two-pass ensemble. This is an iteration budget, not a latency claim.

Exploratory routing now chooses jitter versus continuation with the same
development-only ridge fit, regularization 10, same features and 25% budget.
Compare against a gate prioritizing BP nonconvergence, plus the previous
controls. Resolve score ties by the fixed independent random priority. Include
a simple policy that adds jitter only when BP misses, reporting its actual
pass count. Keep results separate from the first screen. Do not infer that
any perturbation rescue on LP was caused by stabilizer degeneracy.

## Reproduce from the repo root

Use Python 3.14 with the locked environment. For a minimal standalone environment
the study needs numpy==2.4.1, scipy==1.17.1, ldpc==2.4.1 and pytest==9.1.1.
Set PYTHONPATH as below if the project is not installed. Choose an unused
output parent for each run. Add --smoke to generate for 16 shots per split.

```bash
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1
python -m pytest -q tests/codes tests/decoders
python -m experiments.bp_order.degeneracy
run=artifacts/order-replay
python -m experiments.bp_order.generate "$run/screen" --workers 4
python -m experiments.bp_order.score "$run/screen" "$run/screen-score"
python -m experiments.bp_order.generate "$run/followup" --followup --workers 4
python -m experiments.bp_order.score "$run/followup" "$run/followup-score"
python -m experiments.bp_order.checkpoint "$run/followup" --workers 4
```

[Results](../../docs/bp-order-results.md) and [compressed shot ledgers](../../evidence/bp-order)
are committed. The screen and follow-up generators ran from 19f50bb and
f1021dc respectively. Their manifests describe the files present at generation
time, including the then-current scorer if present. Both profiles can be scored
with the final scorer. Timing, worker count and source hashes can differ on
replay. Compare scientific arrays and decompressed ledgers.

Each NPZ contains physical errors, syndromes, corrections by arm and convergence
flags. The manifest hashes uncompressed C-order bytes for every non-timing
array. The scorer replays the physical stream and checks array digests and
pairing. In shots.csv.gz, shot is zero-based in the evaluation split,
status 0/1/2 means success/logical failure/invalid, bp means BP solved before
repair, take means the alternate won selection, and distinct means a different
valid logical class. Loss is true on failure. Action 0 skips extra work,
1/2 mean reverse/random in the screen and jitter/continuation in the follow-up.
The fitted ridge coefficients follow columns violations, minimum absolute LLR,
number of absolute LLRs below one, and BP miss. The first three are step-12
features. The fourth uses all 48 steps. No labels enter the worker or the
policy at evaluation time.
