# SPDX-License-Identifier: Apache-2.0
"""TP8 QSA rank comparison before the final collective."""

import argparse
import gzip
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental.layout import Format, Layout
from ml_dtypes import bfloat16, float8_e4m3fn

from vllm_torchtpu.kernels.qwen4_exp.pooled_qsa import pooled_qsa_step
from vllm_torchtpu.kernels.qwen4_exp.sparse_pipeline import Weights, qsa_layer

PAGE = 3328

CASES = {
    "prefill1k": (1024, 1024),
    "prefill2k": (2048, 2048),
    "prefill3k": (3072, 3072),
    "prefill4k": (4096, 4096),
    "prefill6k": (6144, 6144),
    "prefill8k": (8192, 8192),
    "prefill1k_2k": (2048, 3072),
    "prefill3k_2k": (2048, 5120),
    "history24k_8k": (8192, 32768),
}
ARMS = ("before", "after")


def _stock(x, w, rope, pool, main, compressed, ring, *, end):
    n = len(ring)
    width = len(x) // n
    pos = end - width + jnp.arange(len(x), dtype=jnp.int32) % width
    pool, heads, selected = pooled_qsa_step(
        x @ w.qg,
        x @ w.key,
        x @ w.value,
        x @ w.index,
        w.nq,
        w.nk,
        w.niq,
        w.nik,
        pos,
        rope,
        pool,
        jnp.arange(n + 1, dtype=jnp.int32) * width,
        jnp.full((n,), end - width, jnp.int32),
        ring,
        main,
        compressed,
        compress_ratio=4,
        token_topk=2048,
        norm_eps=1e-6,
        rotary_dim=64,
        max_query_len=4,
    )
    return pool, heads @ w.output, selected


def _inputs(t, end):
    rng = np.random.default_rng(842)
    n = 1
    pages = (end + PAGE - 1) // PAGE
    ids = rng.permutation(np.arange(1, 1 + n * (2 * pages + 1), dtype=np.int32))
    main, compressed = np.split(ids[:-n].reshape(2 * n, pages), 2)
    ring = ids[-n:]
    native = np.zeros((len(ids) + 1, PAGE, 1, 4, 256), float8_e4m3fn)
    for page in main.flat:
        native[page, :, 0] = rng.normal(size=(PAGE, 4, 256)).astype(float8_e4m3fn)
    for page in compressed.flat:
        keys = rng.normal(size=(PAGE // 4, 256)).astype(bfloat16)
        keys[:, 128:] = 0
        native[page, : PAGE // 8, 0] = (
            keys.reshape(-1, 2, 256)
            .view(np.uint8)
            .reshape(-1, 2, 256, 2)
            .transpose(0, 1, 3, 2)
            .reshape(-1, 4, 256)
            .view(float8_e4m3fn)
        )
    for page in ring:
        native[page, 2, 0, :, :16].view(np.uint8).fill(255)
    angles = np.arange(end, dtype="f")[:, None] * 1e7 ** (
        -np.arange(32, dtype="f") / 32
    )
    rope = np.pad(
        np.concatenate((np.cos(angles), np.sin(angles)), 1), ((0, 0), (0, 64))
    ).astype(bfloat16)
    x = rng.normal(0, 0.5, (t, 2560)).astype(bfloat16)
    return (x, rope, main, compressed, ring), native


def _main_planes(native, main):
    """Reorder main pages only, before timing. Preserve both allocator slots."""
    result = native.copy()
    size = native.shape[1]
    pages = np.asarray(main).ravel()
    fields = native[pages].reshape(-1, size // 4, 4, 4, 256)
    result[pages] = fields.transpose(0, 3, 1, 2, 4).reshape(-1, size, 1, 4, 256)
    return result


def _weights(seed):
    rng = np.random.default_rng(seed)

    def sample(*shape):
        return rng.normal(0, 0.02, shape).astype(bfloat16)

    qg = sample(1536, 2560)
    w = Weights(
        qg.T,
        sample(2560, 256),
        sample(2560, 256),
        sample(2560, 640),
        sample(768, 2560),
        sample(256),
        sample(256),
        sample(128),
        sample(128),
    )
    return jax.device_put(w)


def _merge(events):
    intervals = []
    for a, b in sorted(events):
        if intervals and a <= intervals[-1][1]:
            intervals[-1] = (intervals[-1][0], max(b, intervals[-1][1]))
        else:
            intervals.append((a, b))
    return intervals


def _events(trace, case):
    for file in trace.rglob("*.trace.json.gz"):
        with gzip.open(file) as f:
            events = json.load(f)["traceEvents"]
        procs = {
            e["pid"]: e["args"]["name"]
            for e in events
            if e.get("name") == "process_name"
        }
        tc = "/device:TPU:0"
        dev = [
            e
            for e in events
            if e.get("ph") == "X"
            and "dur" in e
            and procs.get(e["pid"], "").startswith(tc)
        ]
        for e in dev:
            arm = next(
                (m for m in ARMS if e["name"].startswith(f"jit_layer_{case}_{m}(")),
                None,
            )
            if not arm or procs[e["pid"]] != tc:
                continue
            start = e["ts"]
            inside = [
                s
                for s in dev
                if start <= s["ts"] and s["ts"] + s["dur"] <= start + e["dur"] + 0.001
            ]

            def intervals(prefix, sc, inside=inside, start=start, procs=procs, tc=tc):
                return _merge(
                    (s["ts"] - start, s["ts"] - start + s["dur"])
                    for s in inside
                    if prefix in s["name"]
                    and ".call-" not in s["name"]
                    and (
                        ("SparseCore" in procs[s["pid"]])
                        if sc
                        else procs[s["pid"]] == tc
                    )
                )

            sc = intervals("sc_stream_radix_topk", True)
            qg = intervals("qsa_tp8_qg", False)
            overlap = sum(max(0, min(b, d) - max(a, c)) for a, b in sc for c, d in qg)
            # Retain the longest nested events to audit the baseline route.
            longest = sorted(
                (
                    (s["dur"], s["name"])
                    for s in inside
                    if s["dur"] < e["dur"] and procs[s["pid"]] == tc
                ),
                reverse=True,
            )[:8]
            yield dict(
                arm=arm, us=e["dur"], overlap_us=overlap, sc=sc, qg=qg, longest=longest
            )


def _scheduled_together(hlo):
    """Check that Q/G was issued between the SC launch and its wait."""
    running = False
    for line in hlo.splitlines():
        if "sc_stream_radix_topk" in line and " call-update(" in line:
            running = True
        if "sc_stream_radix_topk" in line and " call-done(" in line:
            running = False
        if running and "qsa_tp8_qg" in line and " custom-call(" in line:
            return True
    return False


def _run(case, out, repeats):
    t, end = CASES[case]
    host, native = _inputs(t, end)
    weights = [_weights(i) for i in range(3)]
    x, rope, main, compressed, ring = jax.device_put(host)
    exes = {}
    args = {}
    shard = jax.sharding.SingleDeviceSharding(jax.devices()[0])
    for arm in ARMS:

        def layer(*args, arm=arm):
            if arm == "before":
                return _stock(*args, end=end)
            return qsa_layer(*args, end_position=end)

        layer.__name__ = f"layer_{case}_{arm}"
        print("Compiling", layer.__name__, flush=True)
        a = [
            x,
            weights[0],
            rope,
            jax.device_put(
                native.copy() if arm == "before" else _main_planes(native, host[2])
            ),
            main,
            compressed,
            ring,
        ]
        formats = [shard] * len(a)
        if arm != "before":
            formats[4] = formats[5] = Format(Layout((0, 1), tiling=()), shard)
            for i in (4, 5):
                a[i] = jax.device_put(host[i - 2], formats[i])
        exe = (
            jax.jit(
                layer,
                donate_argnums=(3,),
                in_shardings=tuple(formats),
                out_shardings=shard,
            )
            .lower(*a)
            .compile()
        )
        (out / "compiler" / f"{case}-{arm}.hlo").write_text(exe.as_text())
        a[3], y, ids = jax.block_until_ready(exe(*a))
        y = np.asarray(y).astype("f")
        assert np.isfinite(y).all()
        ids = np.asarray(ids)
        if arm == "before":
            ref_y, ref_ids = y, ids
        else:
            cosine = float(
                np.vdot(y, ref_y) / (np.linalg.norm(y) * np.linalg.norm(ref_y))
            )
            match = np.mean(np.sort(ids, axis=1) == np.sort(ref_ids, axis=1))
            print("CHECK", case, cosine, match, flush=True)
            assert cosine > 0.99, cosine
            assert match > 0.99, match
            (out / "benchmark" / f"{case}-validation.json").write_text(
                json.dumps(
                    dict(
                        cosine=cosine,
                        sorted_id_agreement=float(match),
                    )
                )
            )
        args[arm] = a
        exes[arm] = exe

    def call(arm, i):
        a = args[arm]
        a[1] = weights[i % 3]
        a[3], _, _ = jax.block_until_ready(exes[arm](*a))

    for i in range(3):
        for arm in ARMS:
            call(arm, i)
    results = []
    for rnd in range(3):
        trace = out / "profiling" / "xprof" / case / str(rnd)
        with jax.profiler.trace(str(trace)):
            for i in range(repeats):
                start = (rnd + i) % len(ARMS)
                for arm in ARMS[start:] + ARMS[:start]:
                    call(arm, rnd + i)
        results.extend(_events(trace, case))
    (out / "benchmark" / f"{case}-samples.json").write_text(json.dumps(results))
    for arm in ARMS:
        rows = [r for r in results if r["arm"] == arm]
        assert len(rows) == 3 * repeats, (case, arm, len(rows))
        us = float(np.median([r["us"] for r in rows]))
        overlap = float(np.median([r["overlap_us"] for r in rows]))
        if arm == "before":
            median_row = min(rows, key=lambda r: abs(r["us"] - us))
            print("BASE_TRACE", case, median_row["longest"], flush=True)
        result = dict(
            case=case,
            variant=arm,
            tokens=t,
            end=end,
            latency_ms=us / 1000,
            samples=len(rows),
            overlap_us=overlap,
            topk_gather_us=float(
                np.median([sum(b - a for a, b in r["sc"]) for r in rows])
            ),
            qg_us=float(np.median([sum(b - a for a, b in r["qg"]) for r in rows])),
            tokens_per_sec=t * 1e6 / us,
        )
        print("RESULT", json.dumps(result), flush=True)
        with (out / "benchmark/metrics.jsonl").open("a") as f:
            f.write(json.dumps(result) + "\n")
    # Short QG calls can retire before the first profiled SC compute
    # instruction. Preserve the actual measured intervals in the samples.
    return any(r["overlap_us"] > 0 for r in results if r["arm"] == "after")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--repeats", type=int, default=12)
    opts = parser.parse_args()
    for subdir in ("benchmark", "compiler", "profiling/xprof"):
        (opts.output / subdir).mkdir(parents=True, exist_ok=True)
    for case in opts.cases:
        measured = _run(case, opts.output, opts.repeats)
        if not measured:
            hlo = (opts.output / "compiler" / f"{case}-after.hlo").read_text()
            assert _scheduled_together(hlo), f"Serialized SC and Q/G for {case}"
            print(f"{case} has concurrent scheduling but no measured interval overlap.")
