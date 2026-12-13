"""Blind candidate selection and development-only fitting for the LP order screen."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, rankdata

from qldpc_fno.codes.gf2 import logical_x_basis
from qldpc_fno.codes.lifted_product import build_self_lifted_product
from qldpc_fno.codes.seeds import PAPER_LP_3_7_16

from .generate import ARMS, FOLLOWUP, FOLLOWUP_ARMS, SPLITS, sample, sha
from .kernel import PROBE

ORDER = ("reverse", "random")
ALTERNATIVES = ("jitter", "long")


def paired(base, other):
    rescued = int((base & ~other).sum())
    harmed = int((other & ~base).sum())
    n = rescued + harmed
    return {
        "failures": int(other.sum()),
        "rescued": rescued,
        "harmed": harmed,
        "p_two_sided": float(binomtest(rescued, n).pvalue) if n else 1.0,
    }


def prefer(valid, weight, other_valid, other_weight):
    return other_valid & (np.logical_not(valid) | (other_weight < weight))


def load(path, split, manifest, hx):
    with np.load(path / f"{split}.npz", allow_pickle=False) as f:
        data = dict(f)
    info = manifest[split]
    for k, digest in info["array_sha256"].items():
        if sha(data[k]) != digest:
            raise ValueError(f"array changed: {split}/{k}")
    splits = FOLLOWUP if manifest.get("followup") else SPLITS
    if not manifest["smoke"] and (info["n"], info["seed"]) != splits[split]:
        raise ValueError("unexpected split")
    errors = sample(info["n"], info["seed"], hx.shape[1])
    if not np.array_equal(data["errors"], errors) or not np.array_equal(
        data["syndromes"], (hx @ errors.T).T % 2
    ):
        raise ValueError("bad shot pairing")
    return data


def evaluate(data, hx, logical, arms):
    errors = data["errors"]
    valid, weight, failure, signature = {}, {}, {}, {}
    for arm in arms:
        c = data[arm]
        if c.shape != errors.shape or c.dtype != np.uint8 or c.max() > 1:
            raise ValueError(f"bad correction: {arm}")
        valid[arm] = ((hx @ c.T).T % 2 == data["syndromes"]).all(axis=1)
        weight[arm] = c.sum(axis=1)
        # Skip the expensive projection only for exactly zero residuals.
        diff = errors ^ c
        nz = diff.any(axis=1)
        sig = np.zeros((len(c), logical.shape[0]), np.uint8)
        sig[nz] = (logical @ diff[nz].T).T % 2
        signature[arm] = sig
        failure[arm] = ~valid[arm] | sig.any(axis=1)
    if not np.array_equal(data["repeat"], data["forward"]):
        raise ValueError("repeat mismatch")
    base = failure["forward"]
    members, pairs = {}, {}
    ledger = {"shot": np.arange(len(base))}
    for a in arms:
        bp = data[a + "_bp"]
        members[a] = {
            **paired(base, failure[a]),
            "invalid": int((~valid[a]).sum()),
            "bp_misses": int((~bp).sum()),
            "bp_miss_to_correct_bp": int((~data["forward_bp"] & bp & ~failure[a]).sum()),
        }
        ledger[a + "_status"] = np.where(valid[a], failure[a].astype(int), 2)
        ledger[a + "_bp"] = bp.astype(int)
        if a not in (*ORDER, "repeat", "jitter") and not (a == "long" and arms == FOLLOWUP_ARMS):
            continue
        take = prefer(valid["forward"], weight["forward"], valid[a], weight[a])
        loss = np.where(take, failure[a], base)
        both = valid[a] & valid["forward"]
        distinct = both & (signature[a] != signature["forward"]).any(axis=1)
        raw = both & (data[a] != data["forward"]).any(axis=1)
        pairs[a] = {
            **paired(base, loss),
            "oracle_rescues": int((base & ~failure[a]).sum()),
            "alternate_used": int(take.sum()),
            "different_valid_corrections": int(raw.sum()),
            "different_logical_classes": int(distinct.sum()),
        }
        ledger[a + "_take"] = take.astype(int)
        ledger[a + "_pair_loss"] = loss
        ledger[a + "_distinct"] = distinct.astype(int)
    return members, pairs, ledger


def top_quarter(score):
    # Random tie breaking, independent of outcomes and shared across predictors.
    priority = np.random.default_rng(9308).permutation(len(score))
    return np.lexsort((priority, -score.astype(float)))[: len(score) // 4]


def diagnostic(score, loss):
    k = top_quarter(score)
    pos, neg = int(loss.sum()), int((~loss).sum())
    auc = (rankdata(score)[loss].sum() - pos * (pos + 1) / 2) / (pos * neg) if pos * neg else None
    return {
        "auc": auc,
        "flagged": len(k),
        "failures_caught": int(loss[k].sum()),
        "recall": float(loss[k].sum() / pos) if pos else None,
    }


def features(data):
    return np.column_stack((data["violations"], data["margin"], data["weak"], ~data["forward_bp"]))


def routes(dev_x, dev_gains, x, actions):
    """Return action IDs for every shot. Zero means no extra pass."""
    center = dev_x.mean(axis=0)
    scale = np.maximum(dev_x.std(axis=0), 1e-8)
    z = (dev_x - center) / scale
    mean = dev_gains.mean(axis=0)
    beta = np.linalg.solve(z.T @ z + 10 * np.eye(z.shape[1]), z.T @ (dev_gains - mean))
    pred = mean + ((x - center) / scale) @ beta
    best = int(mean.argmax()) + 1
    rng = np.random.default_rng(77031)
    random_score = rng.random(len(x))
    policy = {}
    for name, score, action in (
        ("learned", pred.max(axis=1), 1 + pred.argmax(axis=1)),
        ("random_route", random_score, rng.integers(1, 3, len(x))),
        ("violations", x[:, 0], np.full(len(x), best)),
        ("fixed", random_score, np.full(len(x), best)),
        ("learned_gate_fixed_action", pred.max(axis=1), np.full(len(x), best)),
    ):
        ids = top_quarter(score)
        policy[name] = np.zeros(len(x), dtype=int)
        policy[name][ids] = action[ids]
    if actions == ALTERNATIVES:
        misses = x[:, 3].astype(bool)
        policy["nonconvergence"] = np.zeros(len(x), dtype=int)
        policy["nonconvergence"][top_quarter(misses)] = best
        policy["jitter_on_miss"] = misses.astype(int)
    model = {
        "center": center.tolist(),
        "scale": scale.tolist(),
        "beta": beta.tolist(),
        "mean_gain": mean.tolist(),
        "best_fixed": actions[best - 1],
    }
    return policy, model


def analyze(root, out):
    manifest = json.loads((root / "manifest.json").read_text())
    followup = manifest.get("followup", False)
    arms = FOLLOWUP_ARMS if followup else ARMS
    actions = ALTERNATIVES if followup else ORDER
    code = build_self_lifted_product(PAPER_LP_3_7_16)
    logical = logical_x_basis(code.hx, code.hz)
    dev = load(root, "dev", manifest, code.hx)
    _, _, train = evaluate(dev, code.hx, logical, arms)
    gains = np.column_stack(
        [(train["forward_status"] != 0).astype(int) - train[a + "_pair_loss"] for a in actions]
    )
    test = load(root, "test", manifest, code.hx)
    policy, model = routes(features(dev), gains, features(test), actions)
    members, pairs, ledger = evaluate(test, code.hx, logical, arms)
    base = ledger["forward_status"] != 0
    ledger.update(
        {
            k: test[k]
            for k in ("early", "late", "margin", "violations", "first_valid", "weak", "crossings")
        }
    )
    report = {
        "n": len(base),
        "smoke": manifest["smoke"],
        "members": members,
        "pairs": pairs,
        "model": model,
    }
    unresolved = (test["first_valid"] == 0) | (test["first_valid"] > PROBE)
    for label, mask in (("all", np.ones_like(base)), ("unresolved", unresolved)):
        report[label] = {"n": int(mask.sum()), "failures": int(base[mask].sum())}
        for key in ("early", "violations", "margin"):
            score = test[key][mask]
            report[label][key] = diagnostic(-score if key == "margin" else score, base[mask])
    report["trajectory"] = {
        "early_median": float(np.median(test["early"])),
        "late_median": float(np.median(test["late"])),
        "early_hard_disagreement": int((test["crossings"] > 0).sum()),
        "late_distance_above_0.01": int((test["late"] > 0.01).sum()),
    }
    losses = np.stack([base] + [ledger[a + "_pair_loss"] for a in actions])
    budgets = {}
    for name, ids in policy.items():
        chosen = losses[ids, np.arange(len(base))]
        ledger[name + "_action"] = ids
        ledger[name + "_loss"] = chosen
        budgets[name] = {
            **paired(base, chosen),
            actions[0]: int((ids == 1).sum()),
            actions[1]: int((ids == 2).sum()),
            "extra_repairs": sum(
                int(((ids == i) & ~test[a + "_bp"]).sum()) for i, a in enumerate(actions, 1)
            ),
        }
    report["policy"] = budgets
    report["learned_vs_violations"] = paired(ledger["violations_loss"], ledger["learned_loss"])
    report["reverse_vs_random"] = paired(ledger["random_pair_loss"], ledger["reverse_pair_loss"])
    if followup:
        report["jitter_vs_reverse"] = paired(
            ledger["reverse_pair_loss"], ledger["jitter_pair_loss"]
        )
        report["jitter_vs_continuation"] = paired(
            ledger["long_pair_loss"], ledger["jitter_pair_loss"]
        )
        report["learned_vs_nonconvergence"] = paired(
            ledger["nonconvergence_loss"], ledger["learned_loss"]
        )
    timings = {a: float(test[a + "_seconds"].sum()) for a in arms}
    out.mkdir(parents=True, exist_ok=False)
    with (out / "shots.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(ledger)
        writer.writerows(zip(*ledger.values(), strict=True))
    for name, obj in (("summary", report), ("batch_seconds", timings)):
        (out / f"{name}.json").write_text(
            json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    analyze(**vars(parser.parse_args()))
