# Qwen3.8 TP8 QSA prefill on v7x

Each rank projects three Q heads and one KV head. The Indexer scores four-token groups. Q/G projection on TensorCore overlaps selection on SparseCore. Both paths attend to the same selected groups and causal tail, then apply softmax, gate and the local O projection.

## Dense vs Sparse · 8,192 new tokens

TP8 on v7x with BF16 weights, FP8 KV and 3,328-token pages. Each path ran on the same inputs for 18 interleaved samples, including the output all-reduce. Dense won at 112K and Sparse at 116K. Automatic dispatch still switches after 104K.

| History | Dense P50 | Sparse P50 | Faster path | Speedup |
| ---: | ---: | ---: | ---: | ---: |
| 108K | 10.682 ms | 11.099 ms | **Dense** | 1.039× |
| 112K | 10.840 ms | 10.988 ms | **Dense** | 1.014× |
| 116K | 11.356 ms | 11.282 ms | **Sparse** | 1.007× |

Both paths selected the same rank-0 token IDs for all 15 cached-input checks. The minimum cosine similarity of the reduced outputs was 0.999880.

## KV projection + Indexer · Q/G projection

Operator P50s come from the same traces. The projection table uses Dense runs. Q/G overlaps TopK. Both QSA paths include gating and output projection.

| History | New tokens | KV + Indexer P50 | KV + Indexer MFU | Q/G P50 | Q/G MFU |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 4K | 52.81 µs | 43.19% | 34.32 µs | 81.37% |
| 0 | 8K | 74.55 µs | 66.17% | 63.43 µs | 88.05% |
| 24K | 8K | 173.23 µs | 54.27% | 60.88 µs | 91.75% |
| 112K | 8K | 998.63 µs | 25.82% | 61.18 µs | 91.29% |

## Standalone TopK512 on one v7x rank

Each P50 uses 24 interleaved XProf samples with random FP32 scores and causal lengths. Both output formats include token IDs. The layer measurements predate this TopK optimization.

| History | New tokens | Selection | TopK P50 | TopK MBU |
| ---: | ---: | --- | ---: | ---: |
| 0 | 4K | Group IDs | 123.72 µs | 10.57% |
| 0 | 8K | Group IDs | 339.99 µs | 9.20% |
| 0 | 8K | Bitmap | 326.70 µs | 8.36% |
| 8K | 8K | Bitmap | 1,026.38 µs | 4.54% |
| 24K | 8K | Bitmap | 1,246.32 µs | 6.75% |
| 56K | 8K | Bitmap | 1,647.78 µs | 9.66% |
| 104K | 8K | Bitmap | 2,232.12 µs | 12.17% |

Each score covers four KV tokens. The kernel prefetches the next short
row while selecting the current one. For bitmap output above 2,048
scores, it samples 512 scores to estimate the cutoff. It keeps rows of
up to 8,192 scores in VMEM and streams wider rows in tiles of 4,096.
If fewer than 512 or more than 2,048 candidates survive, an exact
radix pass selects from the full row. Equal scores keep index order.

## TopK → Dense QSA · in-layer measurements

| History | New tokens | TopK P50 | TopK MBU | Dense QSA P50 | Dense QSA MFU |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 4K | 139.05 µs | 9.41% | 78.75 µs | 49.65% |
| 0 | 8K | 474.17 µs | 6.60% | 284.93 µs | 43.12% |
| 24K | 8K | 3,049.94 µs | 2.76% | 1,331.95 µs | 50.74% |
| 112K | 8K | 4,035.20 µs | 7.20% | 5,094.85 µs | 51.85% |
| 116K | 8K | 4,145.39 µs | 7.23% | 5,264.87 µs | 51.87% |

## TopK + Gather → Sparse QSA · 8,192 new tokens

| History | TopK + Gather P50 | TopK + Gather MBU | Sparse QSA P50 | Sparse QSA MBU |
| ---: | ---: | ---: | ---: | ---: |
| 24K | 6,073.64 µs | 78.00% | 2,563.60 µs | 91.60% |
| 108K | 6,751.18 µs | 73.00% | 2,562.67 µs | 91.63% |
| 112K | 6,804.96 µs | 72.56% | 2,562.36 µs | 91.65% |
| 116K | 6,834.68 µs | 72.38% | 2,563.36 µs | 91.61% |

## Enable prefill

Set `VLLM_TPU_QSA_TP8=1` with TP8, a unified FP8 cache, main-KV DCP disabled and the native megakernel off. Use a fresh cache when switching layouts. The default configuration is unchanged.

## Dispatch and measurement details

With BF16 output weights, a fresh aligned request through 8K uses Dense.
Packed batches of 512-token multiples use the same pipeline if every live
request fits. If all requests fit in 4K, one pass handles all three heads.
A full 8K prompt processes the heads in two passes. Cached prefixes and
partial tiles use request-local masks on the shorter packed path.

For fresh prefill, the Dense kernel starts the first Q and gate reads
alongside page metadata. It packs the first eight mask words during
output projection and shares the resulting mask across the three heads.
A final 512-token tile needs four bitmap words. The kernel clears the
other four words in the aligned store without scanning TopK IDs again.

For one full 8K chunk with a contiguous RoPE span and BF16 output weights,
the dispatcher uses streamed Dense for 8K through 104K cached tokens
at 2K-aligned offsets on pages divisible by 256. The measured lead switched from
Dense at 112K to Sparse at 116K on the tested inputs.
Other aligned long chunks use the paged path. When the pool exceeds
the 16 GiB SparseCore operand limit, TensorCore reads pages from group IDs.

Packed and padded requests retain their own page tables, offsets and
causal positions. Long packed batches score up to 8K new rows per pass.
The maximum supported total length is 262,144 tokens per request.

The layer traces used commit `7f07cc974` on eight v7x devices. K denotes 1,024 tokens.
Each fixed-length path used 18 device samples across three BF16 weight
sets. Stage times are medians of XProf intervals within each layer call.
The timed programs specialize on the sequence length. A framework batch
with dynamic offsets can use a different projection and scoring schedule.

- TopK MBU divides the logical bytes of visible FP32 scores, public
  token IDs and the mask by time and 3.69 TB/s. Fresh requests return
  group IDs in place of the mask and skip score reads when every group
  fits. TopK + Gather counts selected KV reads and packed KV writes in
  place of the mask. The payload excludes padding and page metadata.
- Dense MFU uses the QK and PV matmuls over 512 × 512 tiles for
  fresh prefill or 1,024 × 2,048 tiles for cached prefill
  plus the local 768 × 2,560 O projection at 1,153.5 BF16 TFLOP/s.
  Masked positions inside those tiles count toward the work.
- Sparse QSA reads packed KV, Q/G, the tail, page metadata and the local
  projection weights, then writes the output. Its transfer model uses
  8,665,170,432 bytes per rank and 3.69 TB/s. These bandwidth ratios
  are derived from the kernel data flow, without HBM hardware counters.
- Projection MFU uses a BF16 peak of 1,153.5 TFLOP/s per rank and counts
  two FLOPs per multiply-add. KV + Indexer includes the 2,560 × 1,152
  projection and four 128-wide index queries per token scored against
  each visible four-token group. Q/G counts the 2,560 × 1,536 projection.

## Weight and cache layout

The target uses BF16 activations and BF16 weights by default. With
`VLLM_TPU_QSA_TP8_FP8=1`, the loader packs E4M3 shards once. The
per-output-channel scale is applied to FP32 accumulators. Each rank stores its projection shards in input-major order.

| Local weight | Shape | Rank r loads |
| --- | --- | --- |
| Q/G | 2560 × 1536 | Three interleaved Q/G pairs from head 3r |
| K and V | 2560 × 256 each | KV head floor(r / 4) |
| Indexer | 2560 × 640 | Four index queries and one key, replicated |
| O | 768 × 2560 | Input channels for the three local Q heads |

Use a fresh cache when changing layouts. Each page in the native
`[pages, P, 1, 4, 256]` pool contains a K plane followed by a V plane
for each layer slot. Each plane has P/4 rows. Lane t % 4 in row t // 4
stores page-local token t. Partial writes preserve adjacent lanes and the
other layer slot. Compressed keys and the speculative ring keep the
framework layout.

## Run the single-rank framework comparison

Use a TPU7x host and an empty output directory.

```bash
python scripts/benchmark_qsa_layer.py \
  --cases prefill2k prefill4k prefill8k --repeats 4 --output /tmp/qsa-prefill
```
