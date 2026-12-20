# lkv: lossy KV-cache compression for LMCache

lkv stores the KV cache that LMCache offloads in a compressed, fixed-size form. Every 256-token chunk of a
supported object group becomes one byte buffer of `raw size / ratio` bytes: encoded on the GPU before it leaves the
device, decoded on the GPU after it comes back. L1 (CPU memory) and every tier below it hold `ratio` times as many
tokens, and each load or store moves `ratio` times fewer bytes over PCIe.

The compression is lossy. Higher ratios keep more tokens but change the model's outputs more; validate the ratio
you pick on your own workload. Measured quality (six benchmarks, 2–16×), transfer cost and an end-to-end agentic
benchmark are in [RESULTS.md](RESULTS.md).

## Contents

| File | Where | What it is |
|---|---|---|
| `lkv-<version>-cp312-abi3-linux_x86_64.whl` | [release v0.1.0](https://github.com/BoJiang03/lossy-kv-poc/releases/tag/v0.1.0) | The codec (compiled) and the hooks LMCache calls |
| `<model>.lkv` | release v0.1.0 | Per-model codec tables. The codec needs the table of the model it serves |
| `lmcache-patches/*.patch` | this repository | The LMCache change that calls the hooks. Applies to one exact LMCache commit (see below) |
| `SHA256SUMS` | this repository | Checksums of the release files and the patches |
| `RESULTS.md` | this repository | Quality and performance measurements |
| `AGENTS.md` | this repository | Guide for coding agents: how the hooks fit together, checks, common failures |

Tables are included for:

| Table | Model |
|---|---|
| `gemma4.lkv` | `google/gemma-4-31B-it` |
| `muse.lkv` | `meta-models/Muse-Glimmer-30B` |

## Requirements

- NVIDIA Blackwell data-center GPUs (sm_100a / sm_103a: B200, B300, GB200, GB300).
- CUDA 13 runtime with `libcublas.so.13` (the vLLM CUDA 13 images have it).
- Python 3.12 or newer.
- vLLM with LMCache in multiprocess (MP) mode, `LMCacheMPConnector`, LMCache chunk size 256, bf16 KV cache.
  Developed against vLLM `0.36.0rc1.dev224+g971619a1c`.
- Object groups whose head size is 128, 256 or 512. Other groups stay in LMCache's own format.

## LMCache version

The patches apply to exactly this LMCache commit, and lkv was developed and measured on it:

| | |
|---|---|
| Repository | https://github.com/LMCache/LMCache, branch `dev` |
| Commit | `7f8fc0548ba7218db9d7b8cdaf58fcc45c81e3a8` (2026-12-17, "[Bugfix][MP] Skip locked keys in NativeConnectorL2Adapter.delete (#7235)") |
| `git describe` | `v0.6.0rc2-13-g7f8fc054`, 13 commits after the `v0.6.0rc2` tag |

- Released LMCache packages (`pip install lmcache`) and the LMCache bundled in vLLM images do not contain the
  hooks. Install LMCache from this commit with the patches, as below, so that it replaces any LMCache already
  installed in the environment.
- On another LMCache commit, the patches may not apply. Even when they apply, the MP internals they hook into
  (layout description, per-object-group transfer) may have changed. Porting them is possible: the change is three
  call sites plus block pinning, 47 lines. Verify a port as described in AGENTS.md.

## Install

```bash
# this repository, the wheel and the table of your model
git clone https://github.com/BoJiang03/lossy-kv-poc.git && cd lossy-kv-poc
R=https://github.com/BoJiang03/lossy-kv-poc/releases/download/v0.1.0
curl -LO $R/lkv-0.1.0-cp312-abi3-linux_x86_64.whl
mkdir -p tables && curl -L -o tables/gemma4.lkv $R/gemma4.lkv   # or muse.lkv
sha256sum -c --ignore-missing SHA256SUMS
cd ..

# LMCache with the hooks
git clone https://github.com/LMCache/LMCache.git && cd LMCache
git checkout 7f8fc0548ba7218db9d7b8cdaf58fcc45c81e3a8
git am ../lossy-kv-poc/lmcache-patches/*.patch
pip install -e . --no-build-isolation
python -c "import lmcache; print(lmcache.__file__)"   # must point into this clone

# lkv, in the same environment as the LMCache server and vLLM
pip install ../lossy-kv-poc/lkv-0.1.0-cp312-abi3-linux_x86_64.whl
```

## Run

Set these for both the LMCache server and vLLM:

| Variable | Value |
|---|---|
| `LKV_MODE` | `on` enables the codec. Unset or `off`: LMCache behaves as without lkv |
| `LKV_TAB` | Path to the served model's table, e.g. `/path/to/lossy-kv-poc/tables/gemma4.lkv` |
| `LKV_RATIO` | Compression ratio, default `4`. One value, or one per object group (`4,8`) |
| `LKV_MEM_MB` | GPU memory for the codec's work buffers, default `2048` |
| `LKV_LOG` | `1` logs every store and load |

```bash
export LKV_MODE=on LKV_TAB=/path/to/lossy-kv-poc/tables/gemma4.lkv LKV_RATIO=4

lmcache server --port 6555 --chunk-size 256 --l1-size-gb 200 --eviction-policy LRU &

vllm serve google/gemma-4-31B-it --gpu-memory-utilization 0.85 \
  --kv-transfer-config '{"kv_connector":"LMCacheMPConnector","kv_role":"kv_both",
                         "kv_connector_extra_config":{"lmcache.mp.port":6555}}'
```

The codec allocates its GPU buffers in the LMCache server process after vLLM has sized its KV cache. If vLLM
takes nearly the whole GPU, lower `--gpu-memory-utilization` a little or lower `LKV_MEM_MB`.

On startup the server logs one line per object group the codec took, for example
`[lkv] g0: S=... raw=... batch store 8 load 16 (~... MB)`. A group without such a line stays uncompressed.

## Notes

- Containers: give each vLLM + LMCache server pair its own IPC namespace (Docker's default, not `--ipc host`).
  CUDA IPC handles are named by process id, and containers that share the host IPC namespace and have equal
  process ids can open each other's handles.
- A table belongs to one model. Serving a model with another model's table runs, but the outputs degrade.
