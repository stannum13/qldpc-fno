# Keeping the first BP correction helped more than changing addition order

On 4,096 fresh LP(3,7) evaluation shots, 48-step synchronous min-sum with LSD
failed 482 times. Reversing addition order as a second attempt rescued zero.
Keeping the first correction and checking a second one after another 48 steps
rescued **51** shots and spoiled **one**. Failures fell from 11.77% to
10.55%, a 10.4% relative reduction in this sample.

This CPU study used the repository's [[2610,744]] cyclic code and independent Z
errors at p=0.0375. It changes no campaign defaults. It cannot explain the eight
earlier planar tensor disagreements. See the [protocol](../experiments/bp_order/README.md),
[first screen](../evidence/bp-order/screen) and [follow-up](../evidence/bp-order/followup).

## Four questions

1. **Does early numerical divergence predict failure?** At step 12, the relative
   L2 distance between forward and reverse posterior vectors had AUROC 0.614
   in the first screen and 0.626 in the follow-up. Among the 2,396 follow-up
   shots still unresolved, its AUROC fell to 0.512. Unsatisfied check count
   gave 0.686 on those same shots and minimum absolute LLR gave 0.604.
   All three target failure after repair. No hard decisions differed at step
   12. Only 11 shots had relative distance above 0.01 by step 48. Probes
   continue even if a candidate has already been recorded.
2. **Can order break a stabilizer symmetry?** In a deliberately tied eight-qubit
   example, the exact posterior LLR of the first pair is zero. FP32 rounding
   yields −2⁻²³ on one member if only the other member uses the reverse fold.
   This corrects both equivalent singleton errors. Reversing globally keeps
   pair symmetry and fails the syndrome. Both successful corrections belong
   to one logical class. The toy uses unscaled min-sum. The LP experiment
   uses scale 0.75 and showed zero previously missed BP solutions recovered
   by either order change. It does not diagnose the cause of LP trapping.
3. **Did different candidates help?** In the follow-up, reverse and seeded
   random folds found respectively six and seven different logical classes
   relative to forward, overlapping on five shots. On all eight affected
   shots both the incumbent and the changed candidate were wrong. A small
   independent Gaussian perturbation of the initial LLRs did better, and
   continuing the original trajectory did best when retaining both candidates.
4. **Did learning improve allocation?** Development gains were all zero for
   reverse and random, so the first ridge model was identically zero. The
   follow-up model learned from 1,024 different development shots. Given an
   extra 48-step budget on 1,024 of 4,096 shots it always selected continuation.
   It tied prioritizing nonconvergence on every logical outcome (432 failures).
   Prioritizing step-12 violations gave 449. A random gate with the development-best
   action gave 468. This comparison ranks batches after the first pass.
   The policies have different repair costs despite equal iteration allocations.

## Paired follow-up outcomes

The baseline and each alternative must reproduce the syndrome. For pairs,
select the lighter valid correction and keep the incumbent on equal weights.
No final syndrome was invalid. Rescues and harms are relative to forward 48.
A changed logical class can still leave a failure unchanged.

| Method | Failures | Rescues | Harms |
|---|---:|---:|---:|
| Forward 48 | 482 | 0 | 0 |
| Forward + reverse | 482 | 0 | 0 |
| Forward + randomized fold | 482 | 0 | 0 |
| Jitter alone | 477 | 23 | 18 |
| Forward + jitter | 459 | 23 | 0 |
| Forward 96 alone | 505 | 51 | 74 |
| Keep both 48 and 96 | 432 | 51 | 1 |

The first screen used 512 development and 2,048 evaluation shots. Forward,
reverse and random each failed 253 times. Forward + jitter reduced this to
235. The pinned serial BP-LSD comparator failed 368 times. It differs from
our baseline in several ways, including schedule, scaling and iteration
budget, so this gap cannot be attributed to arithmetic order.

The subsequent [design](https://github.com/stannum13/qldpc-fno/commit/f1021dca1074349eb59226c94b84d57b247766d2)
specified jitter versus reverse as the primary paired comparison. Jitter won
23 discordant shots and lost zero (exact two-sided binomial p=2.38×10⁻⁷).
The continuation pair beat the jitter pair 40 to 13 on discordant shots
(nominal p=0.000269). Other comparisons are exploratory. The 48/96 selection
gain over forward 48 is 1.22 percentage points, with a descriptive paired
95% bootstrap interval of 0.88 to 1.56 points. To reproduce, sample 100,000
multinomial draws of size 4,096 with counts proportional to (51,1,4044) using
NumPy default_rng(6012). Take the 2.5 and 97.5 percentiles of
100 × (rescues − harms) / 4096. No multiple-comparison adjustment was made.

## How much work did the simple rule need?

[Actual gated replay](../evidence/bp-order/followup/checkpoint.json) reproduced
every offline selected correction bit for bit. Keep the first BP-valid
candidate if available. Otherwise repair the step-48 estimate, retain it,
and resume BP from the saved variable messages. Repair again if the extra
steps still give no valid decision. Select by weight as above.

* 853 shots resumed (20.8%). The mean was 58.0 BP iterations versus 48.
* 809 extra repairs brought the total to 1,662 versus 853. This is nearly
  twice the number of LSD calls. A latency win remains unproven.
* The archived batch seconds sum concurrent worker timings including
  instrumentation, decoder setup and, for canonical BP-LSD, logical projection.
  Long was recomputed from scratch for offline comparisons. These times cannot
  establish service latency or GPU throughput.

The next useful experiment is a latency-matched comparison against a single
repair and a denser checkpoint sweep, with fresh rates and shots. Compare to
[Poulin and Chung](https://arxiv.org/abs/0801.1241) on degeneracy and
[Relay-BP](https://arxiv.org/abs/2506.01779) on trajectory diversity.
An arithmetic fold changes only finite-precision accumulation. A new
prior, message schedule or memory rule can change exact-arithmetic behavior.
