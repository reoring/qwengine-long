# qwengine-long

![Median decode speed across six input lengths, from 8K to 1M. At 1M, qwengine-long reaches 963 tokens/s versus 611 for Turbo, a 57.7% gain.](benchmarks/media/context-scaling.gif)

**963 tokens/s at 1M context on one RTX PRO 6000 Blackwell 96 GB.** This CUDA fork of [qwengine](https://github.com/satellitedown/qwengine) speeds up sparse attention block selection for Qwen4-35B-A3B without pruning experts or lowering KV precision.

## Python generation at 1× speed

![Real-time replay of Qwen4 generating an async TTL cache and tests: 2,659 output tokens in 2.34 seconds after the first token.](benchmarks/media/python-stream.gif)

A separate run of the [32K prompt](benchmarks/context.py) with a 4,096-token output limit. The replay follows the arrival times of 467 streamed text chunks, starting at the first token **after 1.90 s of initial latency**. The server measured **1,139 tokens/s** over the full decode. The pause between loops is for readability.

## Context scaling

We compared against the pinned [Turbo baseline](https://github.com/reoring/qwengine-long/tree/turbo-baseline), not current upstream `main`. **All 18 output hashes matched.**

| Input tokens | Turbo tok/s | Long tok/s | Change | First token, uncached (Turbo → Long) |
| ---: | ---: | ---: | ---: | ---: |
| 8,192 | 1,160 | 1,172 | +1.1% | 0.48 → 0.47 s |
| 32,768 | 1,207 | 1,217 | +0.8% | 1.93 → 1.98 s |
| 131,072 | 1,120 | 1,161 | +3.7% | 7.89 → 7.76 s |
| 262,144 | 914 | 1,069 | +17.0% | 16.39 → 15.93 s |
| 524,288 | 786 | 1,033 | +31.5% | 36.16 → 33.54 s |
| 1,048,064 | 611 | 963 | +57.7% | 87.84 → 73.83 s |

One stream, greedy decoding, thinking off, 512 generated tokens. Each length uses synthetic event records and the same Japanese instruction to implement a Python async TTL/LRU cache. We ran one cold prompt and two immediate repeats per length, after a discarded 4K warmup. Decode is the median of the three server-reported `predicted_per_second` values (511 intervals, excludes prefill). The first-token column is **one cold measurement** per length, not the median. At 1M the input leaves exactly 512 tokens for output. Repeats reused 1,044,480 tokens there.

[Baseline CSV](benchmarks/results/turbo.csv) · [Optimized CSV](benchmarks/results/long.csv) · [CUDA microbenchmark](benchmarks/results/kernel-us.csv)

The baseline and optimized runs were sequential, not randomized. Speculative decoding depends on the generated text. These results do not establish general chat speed, full-context recall, or quality equivalence on other tasks. Output hashes cover generated text, not logits.

## What changed

The QSA indexer scores one block per four input tokens and selects up to 512 blocks. The baseline's 65,536-block bitmap forced a full radix selection above 256K tokens. This fork backports [upstream indexer work](https://github.com/satellitedown/qwengine/blob/40c0f48d412d5ba582bab9be8947e54bb14d8a61/src/kernels/qsa/indexer.cu) including windowed emission and the small-query verification kernel.

- Stripe live score tiles across the GPU even when a CUDA graph was captured for a much larger context.
- Increase the threshold sample for long rows and parallelize candidate collection across SMs for decode and verification. Reuse spare prefill workspace rather than reserving a new buffer.
- Preserve Turbo's FP32 division before tie-breaking, order ties by lower block ID, and use exact full-row selection if the candidate set is too small or overflows. The attention reduction order is unchanged.

In an isolated CUDA-event test (eight verification queries, synthetic BF16 inputs, median of five batches), scoring plus selection at 1,048,064 tokens took 363.26 µs before and 74.80 µs after. This measures one indexer call, not an entire model step. The checked-in CUDA test compares block IDs with a CPU reference, including ties, window boundaries and a minimal workspace.

## Build

Tested on Linux, RTX PRO 6000 Blackwell Workstation Edition (188 SMs), driver 620.73.04, CUDA 13.5, GCC 16.2, CMake 4.4. Requires CMake 3.28+, C++20, CUDA with `sm_120a` support, and Python 3.10+ for the benchmark. The launch profile used about **53.5 GiB VRAM**. It is not a 32 GB RTX 5090 profile.

```sh
git clone https://github.com/reoring/qwengine-long.git
cd qwengine-long
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DQWENGINE_BUILD_TESTS=ON
cmake --build build -j 6 --target qwengine-serve test_qsa_long
ctest --test-dir build -R '^qsa_long$' --output-on-failure
```

Use these source-build instructions rather than the upstream `get.sh` or `setup.sh`, which target a different distribution and model.

## Weights and local serving

Weights are not included. The tested [W4A8](https://huggingface.co/ProCreations/Qwen4-35B-A3B-NVFP4-W4A8) and [DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) revisions require about 48 GB of downloads. With the Hugging Face `hf` CLI installed:

```sh
hf download ProCreations/Qwen4-35B-A3B-NVFP4-W4A8 \
  --revision 46080b0aa249db3ae9d78f2a16626a2e06db943f --exclude '*.py' --local-dir models/w4a8
hf download RadixArk/Qwen4-35B-A3B-Dflash2 \
  --revision cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7 --local-dir models/dflash2
(cd models && sha256sum -c ../benchmarks/weights.sha256)
./scripts/serve-long.sh
```

Alternatively, set `MODEL_DIR` and `DFLASH_DIR` to existing local checkpoint directories. The launcher binds to loopback without authentication, with K8V8 KV, FP8 dense weights, GPU-resident PLE, DFlash2 and a 4,096-token prefill chunk. Wait for `/health` to respond before sending requests. In another terminal:

```sh
curl -fsS http://127.0.0.1:30067/health
curl -fsS http://127.0.0.1:30067/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b-qwengine","messages":[{"role":"user","content":"What is 17 times 23?"}],"chat_template_kwargs":{"enable_thinking":false},"max_tokens":64}'
```

### 512K with the full DFlash2 vocabulary

```sh
QWENGINE_DFLASH_DRAFT_TEMP_SCALE=0.70 ./scripts/serve-long.sh --ctx 524288 --dflash-full-head
```

This scales the draft temperature, not the target model's sampling temperature. The benchmark below uses the launcher's original 1M defaults.

With DFlash2, `--spec auto` chooses how many proposed tokens to verify (0–7) from recent acceptance by position and measured step times. It can skip the next draft pass during plain decoding, periodically retry the full block, or use prompt lookup. The draft pass itself still produces seven candidates when enabled. Use `--spec dflash` to keep verifying the full available block. Changing widths can change seeded text.

### Prefill and session snapshots

Pass `--prefill-chunk 8192 --gpu-snapshots` to `serve-long.sh` to process up to 8,192 tokens per prefill step and keep the six session snapshots in VRAM. `--snapshots N` controls the number of slots. GPU storage is reserved at startup; omit `--gpu-snapshots` to allocate pinned host buffers on demand.

Progress and cancellation are checked after each chunk. Intermediate snapshots use completed chunk boundaries at least 4,096 tokens apart. A larger chunk can increase the work repeated on a prefix hit. This remains a single-sequence cache, not independent KV storage for multiple sessions.

With a fresh server and the default slot count, run `python3 tests/test_prefill.py --chunk 8192` to check the actual chunk widths and greedy replay after eviction. Use the same chunk size when comparing host and GPU snapshots; changing the chunk size can change floating-point rounding.

## Reproduce the comparison

```sh
# Summarize the saved results offline. No GPU or third-party Python packages required.
python3 benchmarks/context.py

# Quick live run against the local server; output paths must be new.
python3 benchmarks/context.py --targets 8192 --run benchmarks/local/quick.csv
```

For a paired run, build the tagged baseline in a separate worktree. Stop any running server before launching the next one. Run the benchmark from this checkout in a second terminal with the GPU otherwise idle.

```sh
git worktree add --detach ../qwengine-turbo-base turbo-baseline
cmake -S ../qwengine-turbo-base -B ../qwengine-turbo-base/build -DCMAKE_BUILD_TYPE=Release
cmake --build ../qwengine-turbo-base/build -j 6 --target qwengine-serve
QWENGINE_BIN=../qwengine-turbo-base/build/apps/qwengine-serve ./scripts/serve-long.sh
# Second terminal:
python3 benchmarks/context.py --run benchmarks/local/base.csv

# Stop the baseline, then start the optimized server:
./scripts/serve-long.sh
# Second terminal:
python3 benchmarks/context.py --baseline benchmarks/local/base.csv --run benchmarks/local/long.csv
```

The script exits nonzero on output hash or cached-token count mismatches. Different hardware or toolchains may produce different outputs from the published reference; compare both builds on your own system. Use `--compare FILE` instead of `--run FILE` to read an existing run.

## Provenance and license

The baseline is [satellitedown/qwengine at 29f025d](https://github.com/satellitedown/qwengine/tree/29f025d7979e5d34be6633a7d46e139c4736cc11) with [SSHdotCodes' PRO 6000 Turbo patch](https://github.com/SSHdotCodes/qwen4-35b-a3b-pro6000/blob/ab8028491672c910465941caa90b29a7d4072f6e/patches/qwengine-pro6000-turbo.patch) and attribution notices. [Compare the long-context changes](https://github.com/reoring/qwengine-long/compare/turbo-baseline...main).

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for attribution and third-party notices. Model weights and the drafter are governed by their respective licenses.
