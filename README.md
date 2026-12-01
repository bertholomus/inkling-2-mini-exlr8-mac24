# Inkling-2-Mini EXLR8 (`bit225`) on a Stock 24 GB Apple Silicon Mac

Run [Thinking Machines Lab Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (`26.4B-A3.4B` looped MoE, 24 physical / 48 virtual layers) natively on a **24 GB Apple M4 Mac mini** (or any 24 GB+ Apple Silicon Mac) with [Tessera](https://github.com/kindlingai/tessera) Metal:

- **`262,144`-token FP8 paged KV pool** and **`4` concurrent request slots**, all inside the stock `19.07 GB` Metal working set (no `iogpu.wired_limit_mb` change)
- **EXLR8 `bit225`** weights by KindlingAI ([kindlingai/inkling-2-mini-exlr8-bit225](https://huggingface.co/kindlingai/inkling-2-mini-exlr8-bit225)): `2.25` avg routed bpw, **KL `0.03658`**, **`93.24%` top-1** vs BF16, **`93.10%`** on a 1,362-task eval
- **Lossless melded DFlash2 speculative decoding** (`279 MB` drafter bundled in the weights repo): **`25.4 tok/s`** code, **`27.1 tok/s`** math, **`20.0 tok/s`** prose for one chat; **`33.9 tok/s`** total with 4 chats
- **Multi-turn prefix reuse**: warm turn TTFT **`22.60 s → 0.42 s`** on a 4,116-token conversation

Text-only today. The vision tower ships in the weights; Tessera does not wire `inkling2_vision` yet.

---

## Weights & Engine

| Artifact | Link | Pin / Status |
|---|---|---|
| Weights (KindlingAI) | [kindlingai/inkling-2-mini-exlr8-bit225](https://huggingface.co/kindlingai/inkling-2-mini-exlr8-bit225) | `13a7cf934dfa21be1c3bc897c76a3bc967bee98f` |
| Tessera engine (this recipe) | [bertholomus/tessera `inkling2-mac24`](https://github.com/bertholomus/tessera/tree/inkling2-mac24) | `661c3b40463b38a6264b6b25b8f8a7884402b758` |
| Upstream engine PRs | [#1536](https://github.com/kindlingai/tessera/pull/1536), [#1537](https://github.com/kindlingai/tessera/pull/1537), [#1538](https://github.com/kindlingai/tessera/pull/1538), [#1539](https://github.com/kindlingai/tessera/pull/1539), [#1540](https://github.com/kindlingai/tessera/pull/1540) | open |
| KindlingAI recipes | [kindlingai/recipes#56](https://github.com/kindlingai/recipes/pull/56) | `inkling-2-mini/mac-mini-m4/1x/exlr8-tessera` |
| Tessera model catalog | [kindlingai/tessera-models#3](https://github.com/kindlingai/tessera-models/pull/3) | `bit225` pick for 24 GB Apple Silicon |

The engine pin is the exact tree these numbers were measured on. The same changes are split into the five upstream PRs above. When they land in a Tessera release, this recipe re-pins to that release.

---

## Quickstart

### 1. Build Tessera (`tesserax`)

Apple Silicon, Rust toolchain from `rust-toolchain.toml` (Metal is the default backend on macOS):

```bash
git clone --branch inkling2-mac24 https://github.com/bertholomus/tessera.git
cd tessera
git checkout 661c3b40463b38a6264b6b25b8f8a7884402b758
cargo build --release --bin tesserax
export TESSERAX="$PWD/target/release/tesserax"
cd ..
```

### 2. Download weights (`15.81 GB`, drafter included)

```bash
hf download kindlingai/inkling-2-mini-exlr8-bit225 \
  --revision 13a7cf934dfa21be1c3bc897c76a3bc967bee98f \
  --local-dir ./inkling-2-mini-exlr8-bit225
```

### 3. Serve (OpenAI-compatible, port `8100`)

```bash
./serve.sh            # or: ./serve.sh --model-dir ./inkling-2-mini-exlr8-bit225 --port 8100
```

`serve.sh` runs:

```bash
"$TESSERAX" --model ./inkling-2-mini-exlr8-bit225 serve \
  --host 0.0.0.0 --port 8100 \
  --served-model-name inkling-2-mini \
  --head-dtype q4_0 \
  --kv-dtype fp8 \
  --max-model-len 262144 \
  --kv-cache-tokens 262144 \
  --slots 4 \
  --max-batch-rows 512 \
  --reuse-prefix \
  --draft ./inkling-2-mini-exlr8-bit225 --spec-adaptive
```

Test it:

```bash
curl -s http://127.0.0.1:8100/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"inkling-2-mini","messages":[{"role":"user","content":"Write a haiku about a Mac mini."}],"max_tokens":256}'
```

---

## Results (stock 24 GB Mac mini M4, `120 GB/s`)

Decode values are streaming pure-decode tok/s (excluding TTFT), quiet `n = 5` medians, on the pinned engine commit with the published weights (`95/95` `SHA256SUMS` verified).

| Row | Result |
|---|---|
| Decode, 1 chat: code | **`25.4 tok/s`** (`21.1–27.9`, `3.91` accepted/step) |
| Decode, 1 chat: math | **`27.1 tok/s`** (`25.5–29.1`, `4.38` accepted/step) |
| Decode, 1 chat: structured JSON | **`20.9 tok/s`** (`19.8–21.6`) |
| Decode, 1 chat: prose | **`20.0 tok/s`** (`18.7–20.7`) |
| Decode, 1 chat: CJK | **`18.4 tok/s`** (`17.6–21.0`) |
| No-draft baseline (same FP8 KV) | `13.0–14.2 tok/s` (DFlash2 = `1.47×–1.92×`, lossless) |
| Concurrency, total tok/s | `27.9` (C=1) · `22.8` (C=2) · **`33.9`** (C=4) · `33.3` (6 requests on 4 slots, 6/6 OK) |
| Cold prefill | `157.1 tok/s` @ 4,715 · `155.8` @ 9,395 · `134.3` @ 36,976 tokens |
| Long context | 37K needle recall **PASS** |
| Prefix reuse | `100%` hit on a 4,116-token continuation, TTFT `22.60 s → 0.42 s` |
| Known-answer QA | **`10/10`** (math, facts, code executed in Python, strict JSON) |
| Tool calling | `2/2` (`finish_reason="tool_calls"`); dialect probe `3/3` (clean chat, forced tool call, clean SSE) |
| Soak | `16/16` OK at C=2 over 100 s, `0` errors |
| Memory fit (`tesserax size`) | weights `9.56 GB` + KV `5.32 GB` + scratch `1.07 GB` = **`16.88 / 19.07 GB`** (`fits: true`) + `279 MB` drafter |
| Boot | `24.0–27.5 s` target + drafter (`10.5 s` weight load) |

Quality of the weights (from the [weights card](https://huggingface.co/kindlingai/inkling-2-mini-exlr8-bit225)): full-vocab KL `0.03658` (mean), `0.00998` (median), top-1 `93.24%`, PPL `5.4099`; 1,362 tasks pooled `93.10%` (HumanEval+ `92.68%`, GPQA-Diamond `73.23%`, MATH-500 `97.20%`, GSM8K `97.00%`).

### Re-check on the published build (2026-12-01)

Fresh `cargo build --release --bin tesserax` of `661c3b40`, same Mac, same weights, same flags (`tesserax --version`: `commit=661c3b40...`):

- Known-answer QA **`10/10`**, tool calls `2/2`, soak `18/18` OK with `0` errors
- Decode, 1 chat (code `n = 5`, prose `n = 5`, others `n = 3`): code `26.2`, prose `20.3`, JSON `22.1`, math `26.5`, CJK `20.3` tok/s
- Total tok/s: `23.9` (C=1) · `20.7` (C=2) · `32.9` (C=4) · `32.0` (6 on 4 slots, 6/6 OK)
- Cold prefill: `155.9` @ 4,715 · `176.9` @ 9,395 · `154.7` @ 36,976 tokens; 37K needle recalled
- Prefix reuse on a real multi-turn chat: turn 2 reused `3,394 / 3,409` tokens, TTFT `25.54 s → 0.57 s`
- `tesserax size`: `16.88 / 19.07 GB`, `fits: true`

Raw receipts live in [`receipts/`](receipts/) (`measured-*` = the table above, `recheck-661c3b40-*` = this re-check).

---

## Settings

| Flag | Value | Why |
|---|---|---|
| `--head-dtype` | `q4_0` | Group-32 Q4_0 unembed head (`259 MB` vs `922 MB` BF16) |
| `--kv-dtype` | `fp8` | Native Metal FP8 E4M3 paged KV (`flash_sunk_metal`, `sunk_dec_metal`) |
| `--max-model-len` / `--kv-cache-tokens` | `262144` / `262144` | 256K paged pool shared by the slots (`5.32 GB`) |
| `--slots` / `--max-batch-rows` | `4` / `512` | 4 concurrent streams, FP16 MMA trellis prefill |
| `--reuse-prefix` | on | Multi-turn prefix cache |
| `--draft` / `--spec-adaptive` | weights dir / on | Melded DFlash2 drafter (`dflash2-melded.safetensors`) with adaptive draft length |

Run `./serve.sh --no-draft` to serve without speculative decoding.

## What you need

- Apple Silicon Mac with **24 GB+** unified memory (measured on a stock Mac mini M4 24 GB)
- **16 GB** free disk for the weights, plus the Tessera build
- Rust toolchain (pinned by Tessera's `rust-toolchain.toml`) and Xcode Command Line Tools

---

## Credits

- **Model:** [Thinking Machines Lab](https://huggingface.co/thinkingmachines), Inkling-2-Mini (Apache-2.0).
- **Engine, EXLR8 format and `bit225` weights:** [KindlingAI](https://github.com/kindlingai) — Matt (@mmastrac), Chuck (@ck2084), Steve (@coffeedev).
- **Metal work for this recipe** (FP8 + paged KV in the sunk attention kernels, melded DFlash2 loader, uniform PMCGX FP16 MMA trellis, coalesced Q4_0 decode, Inkling2 mixed widths): BertholomusAI, sent upstream as the PRs listed above.

Not affiliated with or endorsed by Thinking Machines Lab.

## License

Recipe scripts and documentation: [Apache-2.0](LICENSE). Model weights: Apache-2.0 per [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini). Tessera: see its own license.
