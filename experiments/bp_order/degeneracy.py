"""Designed stabilizer symmetry test for one flooding min-sum iteration.

Four qubit pairs have identical columns within each pair. A Z on either
member of pair 0 gives syndrome 111 and the two errors differ by a Z
stabilizer. Any pair-symmetric binary decision has syndrome 000. Each
weight-four X check compares the parity of pair 0 to one other pair.

The LLRs deliberately create an exact tie. This test isolates a possible
mechanism and says nothing about its frequency on random shots.
"""

import json

import numpy as np

HZ = np.repeat(np.eye(4, dtype=np.uint8), 2, axis=1)
HX = HZ[0] ^ HZ[1:]
# First four independent binary digits choose any of the 16 stabilizers.
STABILIZERS = ((np.arange(16)[:, None] >> np.arange(4)) & 1) @ HZ % 2
ERROR = np.eye(8, dtype=np.uint8)[0]
SYNDROME = HX @ ERROR % 2


def _step(prior, reverse):
    """Hold check messages and prior-first placement fixed, vary only add order."""
    terms = [[] for _ in range(8)]
    for check, bit in zip(HX, SYNDROME, strict=True):
        support = np.flatnonzero(check)
        for i in support:
            # All incoming LLRs are positive at initialization.
            magnitude = prior[support[support != i]].min()
            terms[i].append(-magnitude if bit else magnitude)
    posterior = prior.copy()
    for i, row in enumerate(terms):
        for message in reversed(row) if reverse[i] else row:
            posterior[i] += message
    return posterior


def _score(posterior):
    correction = (posterior < 0).astype(np.uint8)
    valid = np.array_equal(HX @ correction % 2, SYNDROME)
    # Exhaust both logical classes at this syndrome, without likelihood weights.
    logical_z = np.tile([1, 0], 4)
    good = ERROR ^ STABILIZERS
    errors = np.vstack((good, good ^ logical_z))
    if not np.all(errors @ HX.T % 2 == SYNDROME) or len(np.unique(errors, axis=0)) != 32:
        raise AssertionError("Expected two disjoint cosets of 16 errors each")
    matches = (errors[:, None] ^ correction) == STABILIZERS
    success = np.any(np.all(matches, axis=2), axis=1)
    return {
        "pair_0_llr": posterior[:2].tolist(),
        "correction": correction.tolist(),
        "invalid": 0 if valid else len(errors),
        "logical_failure": int((~success).sum()) if valid else 0,
        "success": int(success.sum()),
        "singleton_success": int(success[errors.sum(axis=1) == 1].sum()),
    }


def run():
    """Return deterministic diagnostic results as a JSON-compatible dictionary."""
    if np.any(HX @ HZ.T % 2):
        raise AssertionError("CSS checks do not commute")
    scale = np.float32(np.log(77 / 3))
    prior = np.repeat(np.array([1, 0.25, 0.25, 0.5], dtype=np.float32), 2) * scale
    odd = np.arange(8) % 2 == 1
    forward = np.zeros(8, dtype=bool)
    cases = {
        "forward": (prior, forward),
        "repeat": (prior, forward),
        "global_reverse": (prior, ~forward),
        "odd_reverse": (prior, odd),
        "even_reverse": (prior, ~odd),
        "fp64_odd_reverse": (prior.astype(np.float64), odd),
        "uniform_odd_reverse": (np.full_like(prior, scale), odd),
    }
    results = {name: _score(_step(*args)) for name, args in cases.items()}
    if results["forward"] != results["repeat"]:
        raise AssertionError("Nondeterministic forward pass")
    # These dyadic terms and all partial sums fit exactly in binary64.
    if results["fp64_odd_reverse"]["pair_0_llr"] != [0.0, 0.0]:
        raise AssertionError("Expected exact cancellation")
    if results["odd_reverse"]["pair_0_llr"] != [-(2.0**-23), 0.0]:
        raise AssertionError("Expected binary32 rounding residual")
    for name, result in results.items():
        if name in ("odd_reverse", "even_reverse"):
            expected = (0, 16, 16, 2)
        else:
            expected = (32, 0, 0, 0)
        keys = ("invalid", "logical_failure", "success", "singleton_success")
        if tuple(result[k] for k in keys) != expected:
            raise AssertionError(f"Unexpected classification for {name}")
    return results


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
