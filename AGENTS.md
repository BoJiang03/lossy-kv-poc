# AGENTS.md: guide for coding agents working with this package

This file is for an AI agent that helps a user install, run, debug or evaluate lkv. Read it before you change
anything. [README.md](README.md) covers installation and usage for people, and [RESULTS.md](RESULTS.md) has the
measurements.

## What this package is, and what it is not

- lkv is a **lossy** KV-cache codec for LMCache's multiprocess (MP) server. Each 256-token chunk of a supported
  object group is encoded on the GPU into one fixed-size byte buffer (`raw bytes / LKV_RATIO`). It is decoded on
  the GPU when the chunk is loaded back into vLLM's paged KV cache.
- The package ships compiled code, plus a little Python glue and an LMCache patch:

  | Path | Content | Can you change it? |
  |---|---|---|
  | `lkv-*.whl` → `lkv/_lkv.so` | The codec (Rust + CUDA, compiled) | No. Source is not included; do not patch or rebuild it. |
  | `lkv-*.whl` → `lkv/__init__.py` | Hooks LMCache calls; reads the KV geometry from LMCache and sizes the work buffers | Yes, it is plain Python, but keep the hook signatures. |
  | `tables/<model>.lkv` | Per-model codec tables, encrypted; only the codec reads them | No. |
  | `lmcache-patches/*.patch` | Two commits on LMCache `dev` at `7f8fc0548ba7218db9d7b8cdaf58fcc45c81e3a8` (`v0.6.0rc2-13`): a pure-attention bugfix and the lkv hooks (+47 lines) | Yes, rebasing onto another LMCache version is normal work. |

- **Tables for other models cannot be made with this package.** A model without a
  table here (see README) is not supported. Do not use another model's table: it runs, but it corrupts the
  outputs silently.

## How it plugs in

Two processes are involved: the vLLM engine, and the LMCache MP server that vLLM's `LMCacheMPConnector` talks to.
The codec runs **inside the LMCache server process**. It reads and writes vLLM's KV cache directly through the CUDA
IPC pointers that LMCache already holds.

| Hook (in `lkv/__init__.py`) | Called from (patched LMCache file) | What it does |
|---|---|---|
| `layout(cache_context, num_tokens, group)` | `v1/multiprocess/modules/lmcache_driven_transfer.py`, `get_layout_desc` | Returns the fixed object size `S` for supported groups, so LMCache allocates one flat `uint8` buffer per chunk. Returns `None` to keep LMCache's own layout. |
| `set_pos0(start)` | same file, store and retrieve paths | Passes the chunk's first token position, which the codec needs. |
| `xfer(cache_context, block_ids, objs, group, skip, h2d, ...)` | `v1/multiprocess/object_group_transfer/dispatch.py`, `transfer_kv_per_object_group` | Does the whole transfer for a supported group: store = gather + encode + D2H; load = H2D + decode + scatter. Returns `False` to fall back to LMCache's native transfer. |
| (none, env check) | `integration/vllm/lmcache_mp_connector.py` | With `LKV_MODE=on`, vLLM keeps every block a store reads pinned until the store ends. Sliding-window groups would otherwise free out-of-window blocks while the slower lossy encode is still reading them. |

Consequences:

- The patched LMCache works unchanged when `lkv` is not installed, or when `LKV_MODE` is not `on`.
- The wheel must be installed **in the LMCache server's Python environment**. `LKV_MODE=on` must be set for **both**
  processes: the server needs it to run the codec, and vLLM needs it for the block pinning.
- A group is taken by the codec only if all of these hold: chunk size 256, bf16 KV, head size 128, 256 or 512, and
  a KV memory format the glue recognizes. Every other group stays in LMCache's format. In hybrid models, the
  codec usually takes some groups and leaves others in LMCache's format, which is fine.
- Sliding-window groups: on load, only the chunks inside the window are decoded.
- Objects are a fixed size, so LMCache's L1 accounting, eviction and lower tiers work unchanged; they just see
  smaller objects.

## LMCache version

The patches target one exact commit: `7f8fc0548ba7218db9d7b8cdaf58fcc45c81e3a8` on LMCache `dev`
(`v0.6.0rc2-13-g7f8fc054`, 2026-12-17). A released `lmcache` wheel, or the LMCache inside a vLLM image, has no
hooks: with it, lkv is imported but never called, and no `[lkv] g...` startup line appears. First check which
LMCache the server imports (`python -c "import lmcache; print(lmcache.__file__)"`).

To port the patches to another LMCache commit:

1. Run `git am`. If it fails, re-apply the hunks by hand at the equivalent places:
   - the start of `get_layout_desc`;
   - the start of the store and retrieve loops over object groups;
   - the start of `transfer_kv_per_object_group`;
   - the block-pinning step in the connector's store path.
2. Check the startup lines.
3. Run the quality A/B (see "Checking that it works").

## Environment variables

Documented (README): `LKV_MODE`, `LKV_TAB`, `LKV_RATIO`, `LKV_MEM_MB`, `LKV_LOG`.

Advanced, read by `lkv/__init__.py`; leave them unset unless you know why:

| Variable | Default | Meaning |
|---|---|---|
| `LKV_BATCH_S` / `LKV_BATCH_R` | 8 / 16 | Max chunks encoded / decoded per GPU batch. They are halved automatically until the buffers fit `LKV_MEM_MB`. |
| `LKV_MAXPOS` | 262144 | Largest token position the codec supports. Raise it for longer contexts. |
| `LKV_HD`, `LKV_KBS`, `LKV_MERGED` | 512, 64, `hnd` | Geometry of LMCache's subpaged view of Gemma 4's global layers under FlashInfer. Only for a backend whose layout differs. |

## Cache compatibility

A stored object can be decoded only with the **same table, the same ratio and the same model**. The object size
depends on the ratio, and the payload depends on the table. If you change `LKV_MODE`, `LKV_RATIO` or `LKV_TAB`, start
from an empty cache: restart the LMCache server, which empties L1, and use a fresh path or bucket for any
persistent tier. Do not share one persistent tier between servers with different settings.

## Checking that it works

1. **Startup.** The LMCache server log has one line per group the codec took, for example
   `[lkv] g0: S=52428800 raw=209715200 batch store 2 load 4 (~1440 MB)`. `S` should be about
   `raw / LKV_RATIO`. A supported group with no such line means lkv is not active for it:
   - `python -c "import lkv, lkv._lkv"` fails in the server's environment;
   - `LKV_MODE` is not `on`, or `LKV_TAB` is wrong;
   - the chunk size is not 256, the KV dtype is not bf16, or the head size is unsupported.
2. **Traffic.** With `LKV_LOG=1`, every transfer logs `[lkv] g<group> S|R n=<chunks> ... dead=<n> ovf=<n> ...
   <ms>ms` (S = store, R = retrieve). `ovf` counts chunks the codec could not fit into the fixed size.
   It should stay at 0: a growing `ovf` points to the wrong table for the model. `LKV_LOG` slows serving;
   turn it off for performance runs.
3. **Quality, on the user's own workload.** Run the same prompts twice through one server setup: once with
   `LKV_MODE=off`, which is lossless LMCache and the reference, and once with `LKV_MODE=on`. Use greedy decoding.
   Disable vLLM's GPU prefix cache (`--no-enable-prefix-caching`) and send each prompt once to fill the cache
   before the measured request; otherwise the second pass may hit the GPU cache and never decode anything.
   Compare task scores, not exact strings: greedy outputs also diverge between two lossless runs. RESULTS.md shows
   the method we used and what to expect per ratio.

## Common failures

| Symptom | Likely cause |
|---|---|
| `ImportError: libcublas.so.13` | CUDA 13 runtime missing. Use a CUDA 13 vLLM image or install the CUDA 13 cuBLAS. |
| `no kernel image is available` / invalid device function | Not a Blackwell data-center GPU. Only sm_100a and sm_103a are compiled in. |
| CUDA OOM when the first chunk is stored | vLLM took the GPU before the codec allocated its buffers. Lower `--gpu-memory-utilization` or `LKV_MEM_MB`. |
| Garbage or degraded outputs only under concurrency, with several servers on one host | Containers share `--ipc host` and have equal process ids, so CUDA IPC handles collide. Give each server pair its own IPC namespace. |
| Degraded outputs from the start | Wrong table for the model, or a ratio too high for the workload (see RESULTS.md). |
| Stale or wrong outputs after changing settings | The cache still holds objects from the old table or ratio (see Cache compatibility). |

## Scope that was tested

- Hardware and stack: NVIDIA B300, one GPU per vLLM instance (TP 1), vLLM `0.36.0rc1.dev224+g971619a1c`, LMCache
  `dev` at `7f8fc0548ba7218db9d7b8cdaf58fcc45c81e3a8` with the patches, L1 in CPU memory. Speculative decoding on and off.
- Not tested: tensor or pipeline parallelism above 1, P/D disaggregation, P2P transfer between LMCache servers,
  non-CPU tiers, other GPU architectures. Treat these as unsupported until verified on the user's setup with the
  quality check above.

## Rules for agents

- Do not present lkv output as lossless. Any comparison should use lossless LMCache (`LKV_MODE=off`) as the
  reference.
- Do not modify, disassemble or rebuild `_lkv.so` or the tables. If something is wrong inside the codec, report it
  with the server log, using `LKV_LOG=1` for a short repro.
- When porting the LMCache patch to a newer LMCache, keep the three call sites (layout, pos0, transfer) and the
  block pinning. Then check the startup lines and run the quality A/B again.
