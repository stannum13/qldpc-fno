# qLDPC-FNO

> **Planar tensor-study erratum:** historical syndrome samples have the right
> marginal law under the symmetric depolarizing model, but are not generally
> paired with their original sampled physical errors. The locked class-agreement
> and estimated-work results below are not shot-level decoder accuracy results.
> See the [symplectic syndrome erratum](docs/symplectic-syndrome-erratum.md).

> **Planar physical-shot screen: FALSIFIED.** Row/column tolerance agreement is
> not a safe certificate of exact-reference outcome preservation in this frozen
> distance-5 screen. On 2,048 correctly paired physical shots per rate, the
> policy disagreed with the unrestricted tensor reference on 2 shots at p=0.10
> and 6 at p=0.15; all eight were accepted agreements and changed the logical
> outcome. Both strata fail the predeclared gate, with zero invalid references
> or final recoveries. Read the [results](docs/planar-shot-accuracy-results.md),
> [summary](evidence/planar-shot-accuracy/summary.json), and
> [public full-evidence manifest](evidence/planar-shot-accuracy/manifest.json).
> The [frozen contract](docs/planar-shot-accuracy-contract.md) and
> [erratum](docs/symplectic-syndrome-erratum.md) define the scope. Estimated
> arithmetic reductions are not accuracy-preserving savings or measured speed.

An accuracy-first research harness for testing learned priors and causal noise
forecasting with a fixed BP-LSD decoder on a cyclic qLDPC code.

The independent [BP addition-order experiment](docs/bp-order-results.md)
tests numerical divergence, stabilizer symmetry and candidate selection on
fresh LP shots. A two-checkpoint rule improved the experimental flooding
decoder at the cost of additional LSD repairs.

Quantum information is fragile: unwanted interactions can change a physical
qubit, while directly inspecting an unknown quantum state would destroy the
information one is trying to protect. Quantum error correction addresses this by
spreading logical information across many physical qubits and measuring
parity-like constraints instead of the logical state itself.

Those measurements produce a **syndrome**—a compact fingerprint of which
constraints were disturbed. Decoding is the classical task of turning that
fingerprint into a correction. The correction must reproduce the measured
syndrome and preserve the encoded logical information; merely resembling another
decoder's bit string is not enough.

For the frozen planar physical-shot screen, this is tested modulo stabilizers:
two raw correction strings may differ by a stabilizer and still be equally
correct. The scorer therefore combines the sampled error with a recovery and
checks the residual's commutation signature with the logical operators. A
nonzero residual logical signature is decisive because it means encoded
information changed; raw correction-string equality is never the criterion.

Surface-code architectures are the standard local-check reference point, but
their low encoding rate can make physical-qubit overhead important when many
logical qubits are needed. qLDPC codes explore a different tradeoff: sparse checks
with potentially higher encoding rate, usually at the cost of less local
connectivity. This project studies the cyclic lifted-product code `lp(3,7)_16`
from the [source-locked qLDPC paper](https://arxiv.org/abs/2603.28627v1), without
claiming that one code settles the broader architecture question.

The code's repeating length-45 structure makes a Fourier neural operator (FNO) a
plausible way to learn structured decoder priors. BP-LSD remains the conventional
decoder: belief propagation uses the sparse check graph, and localized-statistics
decoding supplies a fallback when message passing is insufficient. The
accuracy-first hypothesis is not that an FNO should replace those constraints,
but that it may help BP-LSD by supplying better soft priors or a proposal that
BP-LSD repairs.

The implemented campaign therefore compares:

1. BP-LSD with a uniform physical-error prior;
2. BP-LSD with per-qubit soft priors from a noise-conditioned Fourier neural
   operator (FNO); and
3. a thresholded FNO proposal followed by BP-LSD repair of the residual syndrome.

Development smoke runs exposed the central failure mode: high agreement with
BP-LSD's correction bits can coexist with failed syndrome checks. Those run
artifacts are not committed, so a fresh clone cannot audit a particular numeric
result. The durable lesson is encoded in the pipeline: teacher-bit accuracy is a
training diagnostic, syndrome validity is reported explicitly, and the held-out
comparison counts invalid corrections as block failures. Speed comes
only after accuracy and validity.

> **Status:** the fixed-shot disconfirming experiment is complete. At `p=0.0375`,
> uniform BP-LSD had 387 block failures in 2,048 held-out shots, compared with
> 835 for soft-prior BP-LSD and 819 for proposal-plus-residual BP-LSD. Both
> learned variants were classified as harmful under the predeclared paired rule.
> A separate reduced causal-forecasting screen also failed its progression
> rules and was stopped rather than scaled. This repository therefore makes no
> learned-decoder accuracy or latency improvement claim.

## Why this pairing?

Lifted-product checks repeat under cyclic shifts. The ring FNO applies the same
learned rule at each cyclic position and mixes long-range information through a
small set of Fourier modes. That structural match makes the model a reasonable
prior generator, but it does not make the model a decoder by itself: an
unconstrained thresholded output need not satisfy the syndrome.

BP-LSD supplies the missing algebraic discipline. It is a strong baseline, but it
performs iterative graph decoding and may invoke a localized fallback for each
shot. Whether an FNO prior improves accuracy, reduces decoder work, or only adds
overhead is an empirical question. This repository measures correctness before
making any timing comparison.

Read [Research background](docs/background.md) for the full motivation,
[Concepts](docs/concepts.md) for the vocabulary, and
[Experiment methodology](docs/experiment-methodology.md) for the exact implemented
study.

For the next research sequence, see [What Does the Next Unit of Computation
Buy?](docs/adaptive-computation-reader-plan.md), a staged reader and experiment
plan connecting the observed consensus failures to adaptive refinement, shared
recurrent models, memory tradeoffs, and learned inference dynamics. Its proposed
experiments are distinguished from the completed results above.

The first development audit in that sequence is now available. On the already
revealed 4,096-shot planar artifact, minimum cheap-view margin is the strongest
single diagnostic of the eight common-mode reference mismatches. A threshold
selected on those same labels would retrospectively escalate all eight while
accepting 3,581 shots cheaply, but this is a hypothesis for fresh confirmation,
not a safety result. Read the [diagnostic audit](docs/adaptive-computation-diagnostic-audit.md)
and its [compact derived evidence](evidence/adaptive-computation/diagnostic-audit-v1/diagnostic_audit.json).

The next [128-shot intervention pilot](docs/adaptive-computation-intervention-pilot.md)
found a more difficult boundary: different actions improve posterior total
variation on different escalated shots, but those improvements repair no
reference-class errors and can introduce logical failures. The frozen margin
gate plus fixed column `chi=8` fallback has zero development mismatches, yet a
post-hoc fixed row-tolerance `0.003` comparator uses less estimated arithmetic
work, and host timing reverses the composite policy's arithmetic advantage over
fixed column `chi=8`. Learned-controller work under the current TV objective does
not advance. Fresh confirmation must compare the simple fixed and gated
policies with class/outcome safety first. These development results establish
no safety, controller value, latency, qLDPC, FNO, or HiPPO benefit; the
[compact summary](evidence/adaptive-computation/intervention-pilot-v3/summary.json)
and [provenance manifest](evidence/adaptive-computation/intervention-pilot-v3/manifest.json)
preserve the evidence and its limits.

The [frozen simple-policy confirmation contract](docs/adaptive-computation-simple-confirmation-contract.md)
now specifies 2,048 fresh joined shots per rate and eight exact adjusted
class/outcome discrepancy gates. Its implementation and preregistration reviews
remain ahead; the confirmation domain is unopened.

## Causal forecasting extension

Repeated syndrome measurements raise a narrower question than direct neural
decoding: can earlier syndromes reveal a changing noise field before the next
round arrives? The causal forecaster sees only syndrome history through round
`t-1` and predicts a per-qubit error-probability field for round `t`. That field
becomes the prior for the same fixed canonical BP-LSD decoder, which then receives
the current syndrome and remains responsible for producing a valid correction.

The experiment crosses two spatial encoders—local CNN and ring FNO—with two
temporal memories—finite impulse response (FIR) and HiPPO. This isolates whether
Fourier structure helps spatial forecasting, whether HiPPO helps temporal memory,
and whether the two benefits interact instead of crediting a single combined
model.

The completed screen is labelled `reduced_non_scientific`. It used two validation
sequences per regime, reports no p-values, and cannot establish a scientific
effect. In all four nonstationary regimes, the selected non-neural history-aware
baseline, EWMA, failed the predeclared rule requiring it to improve validation
NLL over the stationary-field baseline. In the joint in-basis regime, the
descriptive crossed BLER interaction was `+0.03125`, opposite the proposed
negative direction. This exact formulation was therefore stopped instead of
scaled. See
[Causal FNO–HiPPO results](docs/causal-fno-hippo-results.md) for the full evidence
and interpretation.

## Current frontier hypothesis

The completed failures suggest a more disciplined role for learning: control a
strong decoder rather than replace it. An FNO-derived prior can be a poor final
answer while still steering BP-LSD to a different syndrome-valid candidate.
That diversity matters only when the added candidate belongs to the correct
logical class and a deployable rule can recognize it.

The next program starts with a faithful reconstruction of the source paper's
five-view BP-LSD ensemble and a tuned Relay-BP baseline. It asks three questions
in order:

1. Do the frozen FNO views add correct logical classes that the strong BP views
   miss?
2. Can a nonlearned minimum-cost or logical-coset vote select those classes?
3. Can an anytime controller stop on easy syndromes and reserve extra decoder
   views for the ambiguous tail without sacrificing logical accuracy?

The earlier 2,048-shot test is used only to motivate this question; it is not
reused for confirmation or selector training. FNO is retired if its incremental
candidate headroom disappears. HiPPO remains behind a separate oracle gate that
first requires spatially heterogeneous history to improve actual decoder work
or block error rate. The frozen contract is in the
[anytime logical-coset portfolio design](docs/superpowers/specs/2026-09-08-anytime-coset-portfolio-design.md).

### Exact decision gate

The first new gate is deliberately small enough to solve without approximation.
For the Steane `[[7,1,3]]` code, the repository enumerates all 128 Z-error
patterns and computes both the most likely physical error and the total posterior
mass of each logical class. This prevents a learned architecture from being
credited before there is a decision it can improve.

The frozen heterogeneous channel produces one syndrome where physical MAP and
logical-coset MAP disagree. Across the whole channel, exact spatial reliabilities
plus coset aggregation reduce expected logical failure from `0.298857` to
`0.255921`; replacing the nominal rate with only the correct global mean changes
nothing. The same exhaustive table finds zero oracle headroom for an
action-selection policy: one constant action is optimal for every observable
syndrome. Probability-mass approximation therefore advances to the next gate,
while RL does not.

Read the [exact results and claim boundary](docs/prediction-to-decision-exact-results.md)
or inspect the tracked [96-row action table](evidence/prediction-to-decision-exact/action_table.json).
The broader plan now treats GFlowNet sampling and adaptive tensor contraction as
competing mass-estimation engines. A hypergraph world model and RL controller are
opened only if later sequential contraction experiments demonstrate nonzero
state-dependent policy value.

The first mass-estimation baseline is also complete. See the
[rejection-versus-Metropolis results](docs/logical-mass-sampling-results.md) and
their [tracked evidence](evidence/mass-sampling-baselines/mass_sampling.json).
The study reports separate retained-sample and complete-proposal ladders, plus
noninterchangeable primitive counts, so it does not turn a sampling result into
an unsupported speed claim.

A first [trajectory-balance discovery run](docs/gflownet-mass-discovery-results.md)
then failed for a more basic reason: its learned terminal distribution remained
biased even as the number of generated samples increased. The run is published
as nonconfirmatory evidence, not rescued through post-hoc tuning. This narrows the
next useful control to direct autoregressive distillation or symmetry-aware
features before any larger-code GFlowNet experiment.

The competing tensor-network gate produced the first positive adaptive-compute
signal. On 96 paired distance-3/5 planar-code syndromes, an exact-reference
oracle chose contraction order and bond dimension per instance while preserving
the frozen logical-class and log-mass-ratio criterion. It used 30.25% fewer
estimated arithmetic FLOPs than the cheapest universally feasible fixed action.
The same run exposed eight invalid low-rank contractions and measurable
nonmonotonicity, so the result motivates a calibrated safe controller rather
than a naive low-to-high cascade. Read the
[adaptive tensor-network result and its claim boundary](docs/tensor-network-adaptive-results.md)
or inspect the [complete action table](evidence/tensor-network-reference/tensor_network_reference.json).

That oracle opportunity has now survived a locked policy test. A symbolic rule
uses `chi=4` directly at distance 3 and, at distance 5, accepts only when row and
column `chi=4` contractions agree; disagreement falls back to column `chi=8`.
On 960 untouched independent channel draws, the rule and fixed comparator each
made zero logical-class errors in every distance/rate stratum. The
familywise-adjusted one-sided upper bound is 4.169% per stratum. The rule saved
60.26% of estimated arithmetic work, with a paired-bootstrap one-sided 95% lower
bound of 59.44%, and invoked the fallback four times. This is a planar
code-capacity arithmetic result—not measured latency or an end-to-end decoder
comparison. Read the
[locked tensor-consensus result](docs/tensor-consensus-confirmation-results.md)
or inspect the [scored evidence](evidence/tensor-consensus-confirmation/tensor_consensus.json).

A subsequent discovery sweep tested qecsim's native local-spectrum tolerance
before introducing a learned bond controller. Tolerance-based truncation varied
the retained rank by bond and separated logical decisions from posterior
fidelity: row tolerance `0.01` kept the correct class on all 96 development
cases while failing the strict log-ratio criterion on 87. A post-hoc two-view
tolerance consensus retained zero development failures with a descriptive
90.88% arithmetic-work saving. It now requires a separately frozen confirmation
run. See the
[local-spectrum discovery result](docs/tensor-tolerance-discovery-results.md).

That stronger rule has now passed a separate locked confirmation. On 960 fresh
independent planar-code cases, a row/column tolerance-`0.01` vote with fixed
`chi=8` fallback made no exact-reference logical-class errors in any of six
strata. Its estimated arithmetic saving was 89.02%, with a preregistered
one-sided 95% paired-bootstrap lower bound of 87.46%; 22 cases escalated. The
adjusted one-sided unsafe-rate upper bound is 4.169% in each stratum. The rule
does *not* estimate calibrated posterior masses: 868 of 960 selected outputs
fail the strict log-ratio fidelity criterion. Read the
[locked local-spectrum confirmation](docs/tensor-tolerance-confirmation-results.md)
for the construction, evidence, and limits.

The subsequent correctly paired physical-shot screen **falsified** this
tolerance policy's exact-outcome preservation gate at distance 5: 2/2,048 and
6/2,048 held-out decisions disagreed with the certified reference at p=0.10 and
p=0.15, respectively. Exact/policy failure counts were 109/107 and 323/325;
calibrated CMWPM had 148 and 416 failures on the same strata. These observations
apply to the declared configuration and sample. The eight accepted agreements
that changed outcomes prevent an accuracy-preserving work-saving claim. See
the [physical-shot results](docs/planar-shot-accuracy-results.md) for paired
comparisons, intervals, complete evidence, and all nonclaims.

## Experiment flow

```mermaid
flowchart LR
    A[Published lifted-product seed] --> B[Validated Hx and Hz]
    B --> C[Independent-Z Stim DEM]
    C --> D[Selection publication: pilot or fixed]
    D --> E[Selected noise points]
    E --> F[Train / calibration / test shards]
    F --> G[Uniform-prior BP-LSD teacher]
    G --> H[Noise-conditioned ring FNO]
    H --> I[Calibration]
    I --> J[Soft-prior BP-LSD]
    I --> K[Hard proposal + residual BP-LSD]
    E -. baseline .-> L[Uniform-prior BP-LSD]
    J --> M[Paired held-out evaluation]
    K --> M
    L --> M
    M --> N[Accuracy gate before speed]
```

The code-capacity model applies independent physical Z errors with perfect
syndrome measurements. `Hx` maps a Z-error vector to its syndrome. The code's
`ell = 45` cyclic coordinate reshapes 945 syndrome bits into 21 channels and
2,610 correction bits into 58 channels. Campaign training adds the physical
error rate's log-odds, broadcast over the ring, as a 22nd input channel.

## Quickstart

### 1. Install and check the environment

The project requires Python `>=3.14,<3.15` and uses a committed `uv.lock`.
Install [`uv`](https://docs.astral.sh/uv/), then run:

```bash
uv sync --all-groups
uv run pytest -q
uv run ruff check .
```

### 2. Exercise the complete smoke pipeline

The canonical smoke run uses 512 shots and 600 optimization steps:

```bash
bash scripts/run_smoke.sh
```

For a quick CLI execution check, use a fresh output directory and explicitly
reduce the work:

```bash
SMOKE_OUTPUT=artifacts/quick \
SMOKE_SHOTS=16 \
SMOKE_STEPS=2 \
bash scripts/run_smoke.sh
```

Setting `SMOKE_STEPS` disables the canonical overfit gates. The reduced command
checks that every stage executes; its metrics are not scientific decoder results.
Without that override, the script enforces all training gates and stops before
held-out evaluation if any gate fails. The smoke orchestrator refuses to overwrite
an existing output directory.

### 3. Run the accuracy campaign locally

The campaign runner pins canonical work to the committed configuration and a
clean Git checkout. It refuses an existing output unless `--resume` is explicit.
Allow substantial local disk and CPU time; the canonical caps are 50,000 training
shots, 10,000 calibration shots, and 200,000 test shots per selected rate, with
60 training epochs. A single invocation is not expected to finish that work.

Preview the committed policy in `configs/accuracy_campaign.json`, then start a
fresh canonical campaign:

```bash
CAMPAIGN_OUTPUT=artifacts/accuracy-canonical \
bash scripts/run_accuracy_campaign.sh
```

When the runner reaches its work cutoff, it publishes a small partial summary
before attempting an optional verified stage snapshot. Continue the exact same
campaign and Git commit with:

```bash
CAMPAIGN_OUTPUT=artifacts/accuracy-canonical \
bash scripts/run_accuracy_campaign.sh --resume
```

For a fast end-to-end execution check, opt into reduced mode and declare every
reduction. Its outputs are labelled `reduced_non_scientific` and must not be
reported as decoder evidence:

```bash
CAMPAIGN_OUTPUT=artifacts/accuracy-reduced \
CAMPAIGN_REDUCED=1 \
CAMPAIGN_PILOT_SHOTS=8 \
CAMPAIGN_TRAIN_SHOTS=24 \
CAMPAIGN_CALIBRATION_SHOTS=8 \
CAMPAIGN_TEST_SHOTS=8 \
CAMPAIGN_EPOCHS=1 \
CAMPAIGN_CALIBRATION_CANDIDATES=1 \
bash scripts/run_accuracy_campaign.sh
```

### 4. Run the fixed-shot disconfirming experiment

The predeclared disconfirming profile evaluates its one selected rate, `p=0.0375`,
with fixed selection and a fixed 2,048-shot test cap. Start it with:

```bash
CAMPAIGN_OUTPUT=artifacts/accuracy-disconfirm-p0375 \
bash scripts/run_accuracy_campaign.sh --disconfirm
```

Resume the exact existing campaign with:

```bash
CAMPAIGN_OUTPUT=artifacts/accuracy-disconfirm-p0375 \
bash scripts/run_accuracy_campaign.sh --disconfirm --resume
```

A detected harm result falsifies this candidate at `p=0.0375`. An inconclusive or
benefit result only permits the next experiment; it is not a positive accuracy
claim. Baseline tuning, at least three training seeds, and a larger confirmatory
test remain required before any positive accuracy claim.

### 5. Reproduce the reduced causal forecasting screen

This run is intentionally `reduced_non_scientific`: it is an execution and
architecture screen, not a statistical test. Choose output directories that do
not already exist; generated artifacts are local and are not part of a fresh
clone.

Generate the five synthetic regimes and verify their manifests, payload hashes,
and regenerated samples:

```bash
uv run python experiments/19_generate_causal_sequences.py generate \
  --config configs/causal_fno_hippo_reduced.json \
  --out artifacts/causal-sequences-reduced

uv run python experiments/19_generate_causal_sequences.py verify \
  --config configs/causal_fno_hippo_reduced.json \
  --out artifacts/causal-sequences-reduced \
  --regenerate
```

Run the crossed CNN/FNO × FIR/HiPPO screen, then independently verify its input
bindings, stored evidence, and recomputed aggregates:

```bash
uv run python experiments/20_run_causal_factor_screen.py run \
  --config configs/causal_fno_hippo_reduced.json \
  --sequences artifacts/causal-sequences-reduced \
  --out artifacts/causal-screen-reduced

uv run python experiments/20_run_causal_factor_screen.py verify \
  --config configs/causal_fno_hippo_reduced.json \
  --sequences artifacts/causal-sequences-reduced \
  --out artifacts/causal-screen-reduced
```

The run can be computationally expensive despite its small sample count because
it trains four neural cells in each nonstationary regime and evaluates every
prior through BP-LSD. Do not report its output as confirmatory evidence.

### 6. Run the accuracy campaign on Google Cloud

Cloud execution requires `gcloud`, an authenticated account, an active project
with billing, and permission to use Cloud Build, Artifact Registry, Cloud Run,
Cloud Storage, IAM service accounts, and IAM policy bindings. Enable the required
APIs before launching. Start from the exact clean commit that should identify the
campaign and choose a stable, unique lowercase `CAMPAIGN_ID` and region.

Before any mutation, the launcher resolves and verifies the project's effective
default Cloud Build service account and prints it as `build_service_account`.
After creating the unique Artifact Registry repository, it grants that principal
`roles/artifactregistry.writer` on that repository only, before submitting the
build. It never grants writer at project scope or to the campaign runtime service
account. Deleting the unique repository also removes its repository-local IAM
binding.

The launcher is dry-run by default. It prints every resource, mutation, resume
command, and cleanup command without changing Google Cloud:

```bash
CAMPAIGN_ID=accuracy-20260901-a1b2 \
CLOUD_REGION=us-central1 \
bash scripts/launch_cloud_campaign.sh
```

Run the small, synchronous execution check with:

```bash
CAMPAIGN_ID=accuracy-check-20260901 \
CLOUD_REGION=us-central1 \
bash scripts/launch_cloud_campaign.sh --execute --reduced
```

Canonical Cloud execution is currently fail-closed. A hash-verified diagnostic
did not finish one real eight-shot candidate within 10 minutes 45 seconds, so no
safe bound exists for a 512-shot candidate work unit. The launcher refuses before
creating resources even when multi-execution is acknowledged:

```bash
CAMPAIGN_ID=accuracy-20260901-a1b2 \
CLOUD_REGION=us-central1 \
bash scripts/launch_cloud_campaign.sh --execute --multi-execution
```

Reopen this gate only in a reviewed code change after representative worst-case
hybrid decoding has a killable per-unit timeout policy and a conservative 8-vCPU
benchmark. Do not use the reduced check for scientific results.

Each execution uses one task, 8 vCPUs, 32 GiB memory, no GPU, no retries, and an
8-hour Cloud Run timeout. New work stops by 7 hours 15 minutes, leaving at least
45 minutes to publish a small partial summary and optional verified snapshots.
For a canonical job created by an older revision, the resume command still checks
the identical clean commit, project, region, campaign ID, immutable inputs, and
full job contract, but this revision refuses to submit another execution:

```bash
CAMPAIGN_ID=accuracy-20260901-a1b2 \
CLOUD_REGION=us-central1 \
bash scripts/launch_cloud_campaign.sh --execute --resume
```

Resume verification covers the existing repository, bucket, service account,
immutable input publication, digest-pinned image, command/arguments, literal
environment, CPU, memory, tasks, parallelism, retry policy, timeout, and the
generation-2 Cloud Run Jobs execution contract. It neither recreates resources
nor bypasses name collisions, and then fails closed at the benchmark gate.
Historical partial status may print the exact
`launch_cloud_campaign.sh --execute --resume` verification command; that command
does not bypass the gate.

Cloud Build, Artifact Registry, Cloud Run, and Cloud Storage can incur charges;
stored artifacts continue to incur charges after a job stops. The launcher only
prints cleanup commands. Inspect the campaign bucket and retain required results
before manually running them: object deletion is recursive and irreversible.
Delete the job, bucket objects, bucket, repository, and campaign service account
when they are no longer needed.

### 7. Run individual accuracy stages manually

The campaign is also exposed as individual, potentially resource-intensive
stages. The manual layout below differs deliberately from the campaign runner's
store layout described in [Reproducibility](docs/reproducibility.md). The optional
source-lock step records bibliography/software references for manual reporting;
the runner itself does not publish or verify `source-lock.json`.

The final evaluator additionally requires the verified `inputs/run-mode.json`
published for the exact config, code manifest, Git commit, campaign mode, and
execution controls. The placeholder below must point to that immutable runner
input; the preceding manual commands do not synthesize a run-mode publication.

```bash
uv run python experiments/00_lock_sources.py \
  --out artifacts/accuracy-campaign/source-lock.json
uv run python experiments/01_build_lp_codes.py \
  --out artifacts/accuracy-campaign/code
uv run python experiments/02_validate_lp_codes.py \
  --code artifacts/accuracy-campaign/code

uv run python experiments/13_pilot_noise_grid.py \
  --config configs/accuracy_campaign.json \
  --code artifacts/accuracy-campaign/code \
  --out artifacts/accuracy-campaign/pilot

uv run python experiments/14_generate_campaign_shards.py \
  --config configs/accuracy_campaign.json \
  --code artifacts/accuracy-campaign/code \
  --selection artifacts/accuracy-campaign/pilot/selection.json \
  --role train \
  --out artifacts/accuracy-campaign/train

uv run python experiments/14_generate_campaign_shards.py \
  --config configs/accuracy_campaign.json \
  --code artifacts/accuracy-campaign/code \
  --selection artifacts/accuracy-campaign/pilot/selection.json \
  --role calibration \
  --out artifacts/accuracy-campaign/calibration

uv run python experiments/15_train_conditional_fno.py \
  --config configs/accuracy_campaign.json \
  --code artifacts/accuracy-campaign/code \
  --train artifacts/accuracy-campaign/train \
  --out artifacts/accuracy-campaign/model

uv run python experiments/16_calibrate_hybrid_priors.py \
  --config configs/accuracy_campaign.json \
  --code artifacts/accuracy-campaign/code \
  --calibration artifacts/accuracy-campaign/calibration \
  --model artifacts/accuracy-campaign/model \
  --campaign-mode canonical \
  --out artifacts/accuracy-campaign/calibration

uv run python experiments/14_generate_campaign_shards.py \
  --config configs/accuracy_campaign.json \
  --code artifacts/accuracy-campaign/code \
  --selection artifacts/accuracy-campaign/pilot/selection.json \
  --role test \
  --out artifacts/accuracy-campaign/test

uv run python experiments/17_evaluate_hybrid_decoders.py \
  --config configs/accuracy_campaign.json \
  --code artifacts/accuracy-campaign/code \
  --run-mode /path/to/verified-runner-workspace/inputs/run-mode.json \
  --selection artifacts/accuracy-campaign/pilot/selection.json \
  --test artifacts/accuracy-campaign/test \
  --model artifacts/accuracy-campaign/model \
  --calibration artifacts/accuracy-campaign/calibration \
  --campaign-mode canonical \
  --out artifacts/accuracy-campaign/evaluation
```

The evaluator checkpoints immutable per-batch outcomes and can continue with
`--resume`; `--max-batches-this-run` provides a bounded execution slice. Review
[Reproducibility](docs/reproducibility.md) before starting a long run.

## Methods and success criteria

The campaign keeps the code, noise model, data selection, BP-LSD configuration,
and split provenance fixed while changing how the decoder receives its prior:

| Method | Prior or proposal | Syndrome enforcement |
| --- | --- | --- |
| Uniform BP-LSD | One physical Z-error rate for every qubit | BP-LSD |
| Soft-prior BP-LSD | Calibrated per-qubit FNO probabilities | BP-LSD |
| Proposal + residual BP-LSD | Thresholded FNO correction; uncertainty prior on the residual problem | BP-LSD repair |

The accuracy hierarchy used by learned smoke evaluation, hybrid calibration, and
held-out paired evaluation is:

1. **Syndrome validity:** does `Hx @ correction mod 2` equal the observed syndrome?
2. **Logical block-error rate:** does any predicted logical observable differ from
   the sampled one? Learned smoke evaluation and hybrid calibration include
   syndrome-invalid outputs among block failures; held-out evaluation applies
   that rule to every method.
3. **Uncertainty:** report error counts and a 95% Wilson interval where implemented.
4. **Paired inference:** exact discordant-pair statistics for held-out comparisons;
   adaptive or incomplete evaluations use them only as diagnostics.
5. **Diagnostics:** convergence, teacher-bit accuracy, negative log-likelihood,
   correction weights, and related intermediate measures.
6. **Timing:** report the measured batch and decoder components only after the
   accuracy comparison is valid; do not generalize one machine's timing.

In pilot mode, pilot rows are a preselection stage, not the final comparison. They
report syndrome validity and count either an invalid correction or an observable
mismatch as a block failure; they select a noise range and are not final
comparative evidence. In fixed mode, the predeclared selection is provenance only
and contains no pilot observations or shards.

See [Experiment methodology](docs/experiment-methodology.md) for the exact model,
decoder settings, data roles, and calibration rule.

## Scientific boundary

This repository studies one CSS sector of `lp(3,7)_16` under independent Z errors
and perfect syndrome measurement. It is a code-capacity study, not a reproduction
of the source paper's circuit-level neutral-atom noise, repeated measurement
rounds, leakage, surgery gadgets, or five-candidate decoder ensemble.

The suffix `16` is the source paper's **distance upper bound**. The repository
does not claim that the code's exact distance is 16. It also does not claim that
matching a BP-LSD teacher is equivalent to decoding successfully, that the FNO
generalizes outside the selected noise range, or that either hybrid wins before a
complete predeclared fixed-shot held-out campaign is run and its artifacts are
reported. An inconclusive result is neither equivalence nor noninferiority.

The Google Quantum AI Willow dataset is source-locked for future work but is not
mixed into this qLDPC experiment. It is surface-code hardware data and belongs in
a separate temporal-drift/generalization study with its own adapter, split policy,
and provenance chain.

## Repository map

| Path | Purpose |
| --- | --- |
| `configs/` | Pinned smoke, accuracy-campaign, and reduced causal-screen policies |
| `experiments/` | Numbered, single-stage command-line entry points |
| `scripts/run_smoke.sh` | End-to-end smoke orchestrator |
| `scripts/run_accuracy_campaign.sh` | Resumable local campaign runner |
| `scripts/launch_cloud_campaign.sh` | Dry-run-first Cloud Run launcher and verified resume |
| `scripts/benchmark_calibration_candidate.py` | Reproduction harness for the pre-policy capacity benchmark |
| `Dockerfile`, `.dockerignore` | Exact, default-deny cloud build context |
| `src/qldpc_fno/codes/` | Lifted-product construction and GF(2) operations |
| `src/qldpc_fno/stim/` | Detector-error-model and packed-sample utilities |
| `src/qldpc_fno/decoders/` | Uniform and hybrid BP-LSD implementations |
| `src/qldpc_fno/models/` | Ring FNO, HiPPO recurrence, and crossed causal forecasters |
| `src/qldpc_fno/temporal/` | Causal regime generation, observation-only baselines, evaluation, and artifact verification |
| `src/qldpc_fno/campaign/` | Configuration, seeds, shards, and provenance checks |
| `src/qldpc_fno/training/` | Smoke, conditional, and causal-sequence training/calibration logic |
| `src/qldpc_fno/metrics/` | Syndrome and logical block-level scoring |
| `tests/` | Unit and integration tests, including corruption/restart checks |
| `docs/` | Concepts, methodology, and reproducibility guides |

## Artifacts, provenance, and restart behavior

Every substantial array or binary artifact is accompanied by canonical JSON
metadata and SHA-256 hashes. Smoke stages verify their content and source hashes,
but their manifests do not record a Git commit. Campaign shard provenance binds
payload hashes to the config and code, role, and rate/seed coordinates; the role
completion manifest hashes every shard manifest. Shard publication does not record
Git identity.

Smoke stages are immutable and have no resume mode: choose a new output path.
Campaign training introduces Git-commit binding in addition to config, code, and
train-shard hashes. It generates BP-LSD teacher corrections in verified chunks,
writes atomic epoch checkpoints, and resumes only when `--resume` is explicit and
that training identity still matches. See
[Reproducibility](docs/reproducibility.md) for safe restart commands and the
artifact contract.

## Next experiments

- Run and report the canonical held-out campaign for uniform BP-LSD, soft-prior
  BP-LSD, and proposal + residual BP-LSD on identical test shards.
- Tune the baseline, train at least three independent seeds, and run a larger
  confirmatory test before any positive accuracy claim.
- Stress-test any candidate that survives the disconfirming run across additional
  noise ranges and code sizes before treating transfer as established.
- Report comparable timing components only for accuracy-eligible methods.
- Do not scale the stopped CNN/FNO × FIR/HiPPO formulation without first
  establishing observation-only forecasting headroom on a newly specified
  nonstationary regime.
- Treat Willow/temporal work as a separate study: add a hardware-data adapter,
  temporal splits, drift tests, and independent provenance without combining it
  with the qLDPC code-capacity campaign.

## Sources

The smoke orchestrator and optional manual `experiments/00_lock_sources.py` step
write these exact references to `source-lock.json`:

- [Primary qLDPC paper, arXiv:2603.28627v1](https://arxiv.org/abs/2603.28627v1)
- [Stim 1.16.0](https://github.com/quantumlib/Stim/tree/v1.16.0)
- [`ldpc` 2.4.1](https://pypi.org/project/ldpc/2.4.1/)
- [Google Quantum AI Willow dataset, Zenodo 10.5281/zenodo.13273331](https://zenodo.org/records/13273331)

When reporting results, cite the underlying paper and software or dataset sources
appropriate to the experiment. Retain a generated source lock when that optional
manual/smoke step was used; runner campaigns instead bind the exact clean Git
commit, effective configuration, code, stage manifests, and artifact hashes.
