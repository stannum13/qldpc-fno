"""Synchronous normalized min-sum. The last axis is always the shot axis."""

from dataclasses import dataclass

import numpy as np
from ldpc.lsd_decoder import LsdDecoder

PROBE = 12
STEPS = 48
RATE = 0.0375


@dataclass
class Trace:
    probe: np.ndarray
    violations: np.ndarray
    first_valid: np.ndarray
    correction: np.ndarray
    posterior: np.ndarray
    next_messages: np.ndarray | None = None


def _checks(q, syndrome):
    # First and second minima, including equal minima. Exclude the recipient.
    x = q.reshape(len(syndrome), -1, q.shape[-1])
    sign = x < 0
    parity = np.logical_xor.reduce(sign, axis=1) ^ syndrome.astype(bool)
    magnitude = np.abs(x)
    low = magnitude.min(axis=1, keepdims=True)
    minimum = magnitude == low
    unique = minimum.sum(axis=1, keepdims=True) == 1
    magnitude[minimum] = np.inf
    second = magnitude.min(axis=1, keepdims=True)
    out = np.where(minimum & unique, second, low)
    out *= 0.75
    np.negative(out, out=out, where=sign ^ parity[:, None])
    return out.reshape(q.shape)


def layout(hx, order):
    """List CSR edge IDs in fold order for each group of equal-degree variables."""
    if not np.all(np.diff(hx.indptr) == 10):
        raise ValueError("expected the LP check degree")
    ids = np.argsort(hx.indices, kind="stable")
    degree = np.bincount(hx.indices, minlength=hx.shape[1])
    offsets = degree.cumsum() - degree
    rng = np.random.default_rng(37091)
    groups = []
    for d in np.unique(degree):
        variables = np.flatnonzero(degree == d)
        edges = ids[offsets[variables, None] + np.arange(d)]
        if order == "reverse":
            edges = edges[:, ::-1]
        elif order == "random":
            edges = rng.permuted(edges, axis=1)
        elif order != "forward":
            raise ValueError(order)
        groups.append((variables, edges.T))
    return groups


def _variables(messages, groups, prior):
    # Explicit left folds, including separate extrinsic sums. Never use a
    # posterior-minus-recipient shortcut, which changes the rounding path.
    posterior = prior.copy()
    q = np.empty_like(messages)
    for variables, edges in groups:
        incoming = messages[edges]
        channel = prior[variables]
        total = channel.copy()
        for term in incoming:
            total += term
        posterior[variables] = total
        for recipient, ids in enumerate(edges):
            value = channel.copy()
            for j, term in enumerate(incoming):
                if j != recipient:
                    value += term
            q[ids] = value
    np.clip(q, -32, 32, out=q)
    return posterior, q


def decode(hx, syndromes, prior, order, steps=STEPS, *, start=None, keep_state=False):
    """Keep the first syndrome-valid decision, but run the full iteration budget."""
    if steps < PROBE or prior.shape != (len(syndromes), hx.shape[1]):
        raise ValueError("bad step count or prior shape")
    groups = layout(hx, order)
    q = prior.T[hx.indices] if start is None else start
    if q.shape != (hx.nnz, len(syndromes)) or q.dtype != prior.dtype:
        raise ValueError("invalid continuation state")
    correction = np.zeros_like(prior, dtype=np.uint8)
    first = np.zeros(len(syndromes), dtype=np.int32)
    for t in range(1, steps + 1):
        posterior, q = _variables(_checks(q, syndromes.T), groups, prior.T)
        hard = (posterior < 0).astype(np.uint8)
        counts = ((hx @ hard) % 2 != syndromes.T).sum(axis=0)
        if t == PROBE:
            probe = posterior.T.copy()
            violations = counts
        new = (first == 0) & (counts == 0)
        correction[new] = hard.T[new]
        first[new] = t
    if not np.isfinite(posterior).all():
        raise ArithmeticError("nonfinite BP")
    return Trace(probe, violations, first, correction, posterior.T, q if keep_state else None)


def repair(hx, syndromes, trace):
    """Pass signed posterior LLRs to standalone LSD on BP misses only."""
    lsd = LsdDecoder(hx, lsd_method="LSD_E", lsd_order=5)
    out = trace.correction.copy()
    for i in np.flatnonzero(trace.first_valid == 0):
        if syndromes[i].any():
            out[i] = lsd.decode(syndromes[i], trace.posterior[i].astype(np.float64))
    return out
