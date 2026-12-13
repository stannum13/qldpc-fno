"""Fresh LP shots and paired decoder traces. No campaign inputs or trained models."""

import argparse
import hashlib
import json
import multiprocessing
import platform
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np

from qldpc_fno.codes.gf2 import logical_x_basis
from qldpc_fno.codes.lifted_product import build_self_lifted_product, validate_css
from qldpc_fno.codes.seeds import PAPER_LP_3_7_16
from qldpc_fno.decoders.bplsd import decode_bplsd_batch

from . import degeneracy
from .kernel import RATE, STEPS, decode, repair

BATCH = 16
SPLITS = {"dev": (512, 421906184), "test": (2048, 421906185)}
FOLLOWUP = {"dev": (1024, 901416772), "test": (4096, 901416773)}
FOLLOWUP_ARMS = ("forward", "repeat", "reverse", "random", "jitter", "long")
ARMS = ("forward", "repeat", "reverse", "random", "jitter", "long", "double", "canonical")


def sample(count, seed, n):
    return (np.random.default_rng(seed).random((count, n)) < RATE).astype(np.uint8)


def sha(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def distance(a, b):
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    return np.linalg.norm(a - b, axis=1) / np.maximum(np.linalg.norm(a, axis=1), 1e-20)


def block(hx, logical, syndrome, noise_seed, arms):
    """The worker has no physical errors or ground-truth logical labels."""
    prior = np.full((len(syndrome), hx.shape[1]), np.log((1 - RATE) / RATE), np.float32)
    jitter = np.random.default_rng(noise_seed).normal(0, 0.001, prior.shape)
    data = {}
    for name in arms:
        start = perf_counter()
        if name == "canonical":
            result = decode_bplsd_batch(hx, syndrome, logical, error_rate=RATE)
            correction = result.corrections
            solved = result.converged
        else:
            channel = prior
            if name == "jitter":
                channel = (channel + jitter).astype(np.float32)
            elif name == "double":
                channel = prior.astype(np.float64)
            order = name if name in ("reverse", "random") else "forward"
            trace = decode(hx, syndrome, channel, order, STEPS * (2 if name == "long" else 1))
            correction = repair(hx, syndrome, trace)
            solved = trace.first_valid > 0
            if name == "forward":
                base = trace
                data["violations"] = base.violations
                data["margin"] = np.min(np.abs(base.probe), axis=1)
                data["weak"] = (np.abs(base.probe) < 1).sum(axis=1)
                data["first_valid"] = base.first_valid
            elif name == "repeat":
                for key in vars(base):
                    if not np.array_equal(getattr(base, key), getattr(trace, key)):
                        raise RuntimeError(f"forward replay changed {key}")
                if not np.array_equal(correction, data["forward"]):
                    raise RuntimeError("nondeterministic LSD repair")
            elif name == "reverse":
                data["early"] = distance(base.probe, trace.probe)
                data["late"] = distance(base.posterior, trace.posterior)
                data["crossings"] = ((base.probe < 0) != (trace.probe < 0)).sum(axis=1)
        data[name + "_seconds"] = np.array([perf_counter() - start])
        data[name] = correction
        data[name + "_bp"] = solved
    return data


def generate(out, workers, smoke=False, followup=False):
    out.mkdir(parents=True, exist_ok=False)
    code = build_self_lifted_product(PAPER_LP_3_7_16)
    checks = validate_css(code)
    if not checks["valid"] or code.k != PAPER_LP_3_7_16.reported_k:
        raise ValueError(checks)
    logical = None if followup else logical_x_basis(code.hx, code.hz)
    arms = FOLLOWUP_ARMS if followup else ARMS
    manifest = {
        "python": platform.python_version(),
        "versions": {name: version(name) for name in ("numpy", "scipy", "ldpc")},
        "code": checks,
        "workers": workers,
        "batch": BATCH,
        "smoke": smoke,
        "followup": followup,
        "source_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(__file__).parent.glob("*.py"))
        },
        "control": degeneracy.run(),
    }
    splits = FOLLOWUP if followup else SPLITS
    if smoke:
        splits = {"dev": (16, 29370), "test": (16, 29371)}
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        for split, (n, seed) in splits.items():
            errors = sample(n, seed, code.n)
            syndromes = (code.hx @ errors.T).T % 2
            manifest[split] = {
                "n": n,
                "seed": seed,
                "errors_sha256": sha(errors),
                "syndrome_sha256": sha(syndromes),
            }
            print(split, manifest[split], flush=True)
            futures = [
                pool.submit(block, code.hx, logical, syndromes[i : i + BATCH], [seed, i, 872], arms)
                for i in range(0, n, BATCH)
            ]
            rows = []
            for j, future in enumerate(futures, 1):
                rows.append(future.result())
                if j % 16 == 0:
                    print(split, j * BATCH, "decoded", flush=True)
            data = {key: np.concatenate([row[key] for row in rows]) for key in rows[0]}
            data.update(errors=errors, syndromes=syndromes)
            np.savez_compressed(out / f"{split}.npz", **data)
            manifest[split]["array_sha256"] = {
                k: sha(v) for k, v in data.items() if not k.endswith("_seconds")
            }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--smoke", action="store_true")
    cli.add_argument("--followup", action="store_true")
    generate(**vars(cli.parse_args()))
