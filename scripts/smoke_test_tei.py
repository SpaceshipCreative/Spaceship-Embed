#!/usr/bin/env python3
"""Smoke test and latency/sanity verification for Spaceship-Embed TEI endpoint."""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
import urllib.request


PROBES = [
    (
        "Entity ID discrimination",
        "What caused error ERR-9142 in settlement-bus?",
        "During the April 2026 rollout of settlement-bus, workers logged ERR-9142 due to expired OAuth keys.",
        "During the April 2026 rollout of settlement-bus, workers logged ERR-9147 due to expired OAuth keys.",
    ),
    (
        "Causal incident retrieval",
        "Why did checkout hit 504 gateway timeouts?",
        "Dropping the composite index on orders caused row-lock contention that exhausted PgBouncer pools and triggered 504 timeouts.",
        "Increased CDN cache TTL for static checkout assets to 24 hours during the spring release.",
    ),
    (
        "Temporal month discrimination",
        "What TLS certificate issue occurred in February 2026?",
        "In February 2026, staging ingress TLS certificates expired before automatic renewal ran.",
        "In August 2025, staging ingress TLS certificates were rotated cleanly with zero downtime.",
    ),
]


def http_get_json(url: str, timeout: float = 10.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def embed_tei(base_url: str, texts: list[str], timeout: float = 30.0) -> tuple[list[list[float]], float]:
    payload = json.dumps({"inputs": texts, "normalize": True, "truncate": True}).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/embed",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        vecs = json.loads(resp.read().decode("utf-8"))
    return vecs, (time.perf_counter() - t0) * 1000.0


def dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def main() -> None:
    p = argparse.ArgumentParser(description="Verify Spaceship-Embed TEI serving health, normalization, and margins")
    p.add_argument("--url", default="http://127.0.0.1:8002", help="Base TEI URL")
    p.add_argument("--repeats", type=int, default=10, help="Latency benchmark repeats")
    args = p.parse_args()

    info = http_get_json(f"{args.url.rstrip('/')}/info")
    print(f"[health] TEI model_id={info.get('model_id')} dtype={info.get('model_dtype')} "
          f"max_input_length={info.get('max_input_length')} version={info.get('version')}")

    for name, q, pos, neg in PROBES:
        vecs, ms = embed_tei(args.url, [q, pos, neg])
        dim = len(vecs[0])
        norms = [math.sqrt(dot(v, v)) for v in vecs]
        assert all(abs(n - 1.0) < 1e-3 for n in norms), f"Vectors not L2-normalized: {norms}"
        s_pos = dot(vecs[0], vecs[1])
        s_neg = dot(vecs[0], vecs[2])
        margin = s_pos - s_neg
        status = "PASS" if margin > 0.02 else "WARN"
        print(f"[{status}] {name:28s} | dim={dim} pos={s_pos:.4f} neg={s_neg:.4f} margin={margin:+.4f} ({ms:.1f} ms)")

    # Batch latency probe (32 short memory units)
    sample_batch = [f"Memory unit {i}: verified production deployment metric and configuration check." for i in range(32)]
    latencies = []
    for _ in range(args.repeats):
        _, ms = embed_tei(args.url, sample_batch)
        latencies.append(ms)
    latencies.sort()
    p50 = statistics.median(latencies)
    p95 = latencies[min(len(latencies) - 1, int(0.95 * len(latencies)))]
    print(f"[latency] batch=32 x {args.repeats} runs: p50={p50:.1f} ms, p95={p95:.1f} ms, min={latencies[0]:.1f} ms")


if __name__ == "__main__":
    main()
