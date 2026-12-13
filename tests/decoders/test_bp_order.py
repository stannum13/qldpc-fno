"""Local arithmetic, physical scoring and leakage guards for the BP order pilot."""

from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

# This experiment deliberately lives outside the installed decoder package.
with pytest.MonkeyPatch.context() as patch:
    patch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    from experiments.bp_order import degeneracy
    from experiments.bp_order.checkpoint import choose, gated
    from experiments.bp_order.generate import FOLLOWUP, SPLITS, sample
    from experiments.bp_order.kernel import _checks, _variables, decode, layout, repair
    from experiments.bp_order.score import (
        ALTERNATIVES,
        ORDER,
        diagnostic,
        evaluate,
        paired,
        prefer,
        routes,
    )


def test_constructed_degeneracy():
    r = degeneracy.run()
    assert r["global_reverse"]["invalid"] == 32
    assert r["odd_reverse"]["singleton_success"] == 2
    assert r["fp64_odd_reverse"]["pair_0_llr"] == [0, 0]
    a = np.array(r["odd_reverse"]["correction"])
    b = np.array(r["even_reverse"]["correction"])
    np.testing.assert_array_equal(a ^ b, degeneracy.HZ[0])


def test_check_matches_direct_exclusion_with_ties_and_zeros():
    q = np.array([[-3, 1], [0, -1], [2, -2], [5, 4], [3, 0], [1, 0]], np.float32)
    syndromes = np.array([[1, 0], [0, 1]], np.uint8)
    result = _checks(q, syndromes)
    for i, row in enumerate(q.reshape(2, 3, 2)):
        for j in range(3):
            other = np.delete(row, j, axis=0)
            sign = ((other < 0).sum(axis=0) + syndromes[i]) % 2
            expected = (1 - 2 * sign) * np.abs(other).min(axis=0) * 0.75
            np.testing.assert_array_equal(result[3 * i + j], expected)


@pytest.mark.parametrize("order", ["forward", "reverse", "random"])
def test_variable_extrinsics_and_order(order):
    hx = sparse.csr_matrix(np.ones((4, 10), dtype=np.uint8))
    groups = layout(hx, order)
    variables, edges = groups[0]
    expected_ids = np.arange(40).reshape(4, 10)
    np.testing.assert_array_equal(np.sort(edges, axis=0), expected_ids)
    if order != "random":
        np.testing.assert_array_equal(
            edges, expected_ids if order == "forward" else expected_ids[::-1]
        )
    messages = np.repeat([1.0, 2**-25, -1.0, -9.0], 10).astype(np.float32)[:, None]
    prior = np.zeros((10, 1), np.float32)
    posterior, extrinsic = _variables(messages, groups, prior)
    for v in variables:
        for skip in [None, *edges[:, v]]:
            total = prior[v].copy()
            for e in edges[:, v]:
                if e != skip:
                    total += messages[e]
            np.testing.assert_array_equal(posterior[v] if skip is None else extrinsic[skip], total)


def test_zero_and_tied_syndrome():
    hx = sparse.csr_matrix(np.ones((1, 10), dtype=np.uint8))
    syndrome = np.array([[0], [1]], np.uint8)
    r = decode(hx, syndrome, np.ones((2, 10), np.float32), "forward")
    assert r.first_valid.tolist() == [1, 0]
    c = repair(hx, syndrome, r)
    np.testing.assert_array_equal((hx @ c.T).T % 2, syndrome)


def test_syndrome_and_logical_scoring_are_separate():
    # Hx=110, Hz=110. Flipping both first bits is a stabilizer.
    hx = sparse.csr_matrix([[1, 1, 0]], dtype=np.uint8)
    lx = sparse.csr_matrix([[0, 0, 1]], dtype=np.uint8)
    raw = np.array([[1, 1, 0], [0, 0, 1], [0, 1, 0]], np.uint8)
    data = {"errors": np.zeros_like(raw), "syndromes": np.zeros((3, 1), np.uint8)}
    for arm in ("forward", "repeat", "reverse"):
        data[arm] = np.zeros_like(raw) if arm == "reverse" else raw.copy()
        data[arm + "_bp"] = np.zeros(3, bool)
    members, pairs, ledger = evaluate(data, hx, lx, ("forward", "repeat", "reverse"))
    assert ledger["forward_status"].tolist() == [0, 1, 2]
    assert members["forward"]["invalid"] == 1
    assert pairs["reverse"]["different_valid_corrections"] == 2
    assert pairs["reverse"]["different_logical_classes"] == 1
    assert pairs["reverse"]["rescued"] == 2
    data["repeat"][:] = 0
    with pytest.raises(ValueError, match="repeat"):
        evaluate(data, hx, lx, ("forward", "repeat", "reverse"))


def test_budget_control_and_zero_gain():
    x = np.arange(64).reshape(16, 4).astype(float)
    x[:, 3] = np.arange(16) % 2
    for actions in (ORDER, ALTERNATIVES):
        policy, model = routes(x, np.zeros((16, 2)), x, actions)
        assert model["best_fixed"] == actions[0]
        for name, ids in policy.items():
            assert np.count_nonzero(ids) == (8 if name == "jitter_on_miss" else 4)
        assert np.max(policy["learned"]) == 1
    assert not prefer(True, 2, True, 2)
    assert not prefer(True, 3, False, 0)


def test_paired_and_rank_statistics():
    y = np.array([True, True, False, False])
    assert diagnostic(np.ones(4), y)["auc"] == 0.5
    assert diagnostic(y.astype(float), y)["auc"] == 1
    assert paired(y, ~y) == {"failures": 2, "rescued": 2, "harmed": 2, "p_two_sided": 1.0}
    assert paired(y, y)["rescued"] == 0


def test_separate_streams():
    seeds = [s for profile in (SPLITS, FOLLOWUP) for _, s in profile.values()]
    assert len(set(seeds)) == 4
    assert len({sample(16, s, 100).tobytes() for s in seeds}) == 4


def test_resume_skips_solved_lanes_and_matches_full_replay():
    hx = sparse.csr_matrix(np.ones((1, 10), dtype=np.uint8))
    s = np.array([[0], [1], [0]], np.uint8)
    c, resumed, extra = gated(hx, s)
    assert (resumed, extra) == (1, 1)
    assert gated(hx, s[[0, 2]])[1:] == (0, 0)
    p = np.full((3, 10), np.log(77 / 3), np.float32)
    short = decode(hx, s, p, "forward", keep_state=True)
    with pytest.raises(ValueError, match="continuation"):
        decode(hx, s, p, "forward", start=short.next_messages[:, :1])
    second = decode(hx, s, p, "forward", start=short.next_messages)
    full = decode(hx, s, p, "forward", steps=96)
    np.testing.assert_array_equal(second.posterior, full.posterior)
    np.testing.assert_array_equal(c, choose(hx, s, repair(hx, s, short), repair(hx, s, full)))
