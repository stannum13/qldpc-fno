"""Execute the simple two-checkpoint rule and compare with the offline pair."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from qldpc_fno.codes.lifted_product import build_self_lifted_product
from qldpc_fno.codes.seeds import PAPER_LP_3_7_16

from .generate import BATCH, sha
from .kernel import RATE, decode, repair
from .score import load, prefer


def choose(hx, syndrome, first, second):
    def valid(c):
        return ((hx @ c.T).T % 2 == syndrome).all(axis=1)

    use = prefer(valid(first), first.sum(axis=1), valid(second), second.sum(axis=1))
    return np.where(use[:, None], second, first)


def gated(hx, syndrome):
    """One batch. Resume only unsolved columns from their original BP state."""
    prior = np.full((len(syndrome), hx.shape[1]), np.log((1 - RATE) / RATE), np.float32)
    first = decode(hx, syndrome, prior, "forward", keep_state=True)
    c = repair(hx, syndrome, first)
    miss = first.first_valid == 0
    if not miss.any():
        return c, 0, 0
    second = decode(hx, syndrome[miss], prior[miss], "forward", start=first.next_messages[:, miss])
    candidate = repair(hx, syndrome[miss], second)
    c[miss] = choose(hx, syndrome[miss], c[miss], candidate)
    return c, int(miss.sum()), int((second.first_valid == 0).sum())


def verify(root, workers):
    manifest = json.loads((root / "manifest.json").read_text())
    hx = build_self_lifted_product(PAPER_LP_3_7_16).hx
    d = load(root, "test", manifest, hx)
    syndromes = d["syndromes"]
    expected = choose(hx, syndromes, d["forward"], d["long"])
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        rows = [
            pool.submit(gated, hx, syndromes[i : i + BATCH])
            for i in range(0, len(syndromes), BATCH)
        ]
        batches, misses, extra = zip(*(f.result() for f in rows), strict=True)
    actual = np.concatenate(batches)
    if not np.array_equal(actual, expected):
        raise ValueError("online corrections differ from the offline pair")
    if not np.array_equal((hx @ actual.T).T % 2, syndromes):
        raise ValueError("invalid final syndrome")
    return {
        "shots": len(actual),
        "resumed": sum(misses),
        "extra_repairs": sum(extra),
        "matches_offline": True,
        "correction_sha256": sha(actual),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    print(json.dumps(verify(**vars(parser.parse_args())), indent=2))
