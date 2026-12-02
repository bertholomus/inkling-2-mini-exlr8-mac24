# Inkling-2-Mini EXLR8 (`bit225`) on a Stock 24 GB Apple Silicon Mac

Run [Thinking Machines Lab Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (`26.4B-A3.4B` looped MoE, 24 physical / 48 virtual layers) natively on a **24 GB Apple M4 Mac mini** (or any 24 GB+ Apple Silicon Mac) with [Tessera](https://github.com/kindlingai/tessera) Metal:

- **Text + vision**: the bundled `inkling2_vision` ViT tower reads images (OpenAI `image_url`), no extra download
- **`262,144`-token FP8 paged KV pool** and **`4` concurrent request slots** inside the stock `19.07 GB` Metal working set (no `iogpu.wired_limit_mb` change)
- **EXLR8 `bit225`** weights ([kindlingai/inkling-2-mini-exlr8-bit225](https://huggingface.co/kindlingai/inkling-2-mini-exlr8-bit225)): `2.25` avg routed bpw, **KL `0.03658`**, **`93.24%` top-1** vs BF16, **`93.10%`** on a 1,362-task eval
- **Lossless melded DFlash2 speculative decoding** (`279 MB` drafter bundled in the weights repo): **`35.2 tok/s`** code, **`36.5 tok/s`** math, **`26.2 tok/s`** prose for one chat; **`40.9 tok/s`** total with 4 chats
- **Multi-turn prefix reuse**: warm turn TTFT **`18.16 s → 0.32 s`**

---

## v0.2 (2026-12-01): vision + faster Metal, measured against v0.1

| Row | v0.1 | v0.2 | Change |
|---|---|---|---|
| Decode, 1 chat: code | `25.4` | **`35.2`** tok/s | +39% |
| Decode, 1 chat: math | `27.1` | **`36.5`** tok/s | +35% |
| Decode, 1 chat: JSON | `20.9` | **`30.8`** tok/s | +47% |
| Decode, 1 chat: prose | `20.0` | **`26.2`** tok/s | +31% |
| Decode, 1 chat: CJK | `18.4` | **`26.4`** tok/s | +43% |
| 4 chats, total | `33.9` | **`40.9`** tok/s | +21% |
| Cold prefill, 4.7K / 9.4K / 37K tokens | `157.1` / `155.8` / `134.3` | **`194.2`** / **`172.6`** / **`166.7`** tok/s | +24% / +11% / +24% |
| Vision | text only | **image input** | new |

What changed:
- `inkling2_vision` ViT tower wired in Tessera ([#1586](https://github.com/kindlingai/tessera/pull/1586)).
- 64x64 tiled prefill for wide rows on Apple M4 ([#1588](https://github.com/kindlingai/tessera/pull/1588)).
- 64-column `M=3..8` FP32 MMA in `block_metal` ([#1540](https://github.com/kindlingai/tessera/pull/1540)).
- Higher M4 occupancy for the `bf16` projections: `--shape lanes_metal:mrow_simds=2 --shape lanes_metal:wide_simds=4`.

---

## Weights & Engine

| Artifact | Link | Pin / Status |
|---|---|---|
| Weights | [kindlingai/inkling-2-mini-exlr8-bit225](https://huggingface.co/kindlingai/inkling-2-mini-exlr8-bit225) | `13a7cf934dfa21be1c3bc897c76a3bc967bee98f` |
| Tessera engine (this recipe) | [bertholomus/tessera `inkling2-mac24-v2`](https://github.com/bertholomus/tessera/tree/inkling2-mac24-v2) | `8d12f587201803f4e781a16d22d82ab839ebae7f` |
| Upstream engine PRs | [#1536](https://github.com/kindlingai/tessera/pull/1536), [#1537](https://github.com/kindlingai/tessera/pull/1537), [#1538](https://github.com/kindlingai/tessera/pull/1538), [#1539](https://github.com/kindlingai/tessera/pull/1539), [#1540](https://github.com/kindlingai/tessera/pull/1540), [#1588](https://github.com/kindlingai/tessera/pull/1588) merged; [#1586](https://github.com/kindlingai/tessera/pull/1586) (vision) open | |
| KindlingAI recipes | [kindlingai/recipes#56](https://github.com/kindlingai/recipes/pull/56) | `inkling-2-mini/mac-mini-m4/1x/exlr8-tessera` |
| Tessera model catalog | [kindlingai/tessera-models#3](https://github.com/kindlingai/tessera-models/pull/3) | `bit225` pick for 24 GB Apple Silicon |

The engine pin is Tessera `main` at `88e4475d` (all merged PRs above) plus #1586 (vision), merged as one commit. When #1586 lands in a Tessera release, this recipe re-pins to that release.

---

## Quickstart

### 1. Build Tessera (`tesserax`)

Apple Silicon, Rust toolchain from `rust-toolchain.toml` (Metal is the default backend on macOS):

```bash
git clone --branch inkling2-mac24-v2 https://github.com/bertholomus/tessera.git
cd tessera
git checkout 8d12f587201803f4e781a16d22d82ab839ebae7f
cargo build --release --bin tesserax
export TESSERAX="$PWD/target/release/tesserax"
cd ..
```

### 2. Download weights (`15.81 GB`, drafter and vision tower included)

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
  --shape lanes_metal:mrow_simds=2 \
  --shape lanes_metal:wide_simds=4 \
  --draft ./inkling-2-mini-exlr8-bit225 --spec-adaptive
```

Test it:

```bash
curl -s http://127.0.0.1:8100/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"inkling-2-mini","messages":[{"role":"user","content":"Write a haiku about a Mac mini."}],"max_tokens":256}'
```

Ask about an image:

```bash
IMG=$(base64 -i photo.png)
curl -s http://127.0.0.1:8100/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"inkling-2-mini","max_tokens":400,"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,'"$IMG"'"}},{"type":"text","text":"What is in this picture?"}]}]}'
```

---

## Results (stock 24 GB Mac mini M4, `120 GB/s`)

Full `262K` KV + `4` slots, decode values are streaming pure-decode tok/s (excluding TTFT), `n = 5/3` medians.

| Row | Result |
|---|---|
| Decode, 1 chat: code | **`35.2 tok/s`** (`33.43–40.14`, `4.10` accepted/step) |
| Decode, 1 chat: math | **`36.5 tok/s`** (`36.40–38.80`, `4.03` accepted/step) |
| Decode, 1 chat: structured JSON | **`30.8 tok/s`** (`30.66–31.86`, `3.14` accepted/step) |
| Decode, 1 chat: prose | **`26.2 tok/s`** (`25.49–28.86`, `2.59` accepted/step) |
| Decode, 1 chat: CJK | **`26.4 tok/s`** (`26.27–28.78`, `2.54` accepted/step) |
| Concurrency, total tok/s | `34.0` (C=1) · `30.8` (C=2) · **`40.9`** (C=4) · `42.3` (6 requests on 4 slots, 6/6 OK) |
| Cold prefill | `194.2 tok/s` @ 4,715 · `172.6` @ 9,395 · `166.7` @ 36,976 tokens |
| Long context | 37K needle recall **PASS** |
| Vision | shapes `2.85 s`, RGBA checkerboard `3.64 s`, two-image compare `3.90 s`, recipe-card OCR `10.83 s`, 1920×1080 photo `17.38 s` (`1,329` prompt tokens); no OOM, no swap spike |
| Prefix reuse | `100%` hit on a 3,395-token continuation, TTFT `18.16 s → 0.51 s → 0.32 s` |
| Known-answer QA | **`10/10`** (math, facts, code executed in Python, strict JSON) |
| Tool calling | `2/2` (`finish_reason="tool_calls"`); dialect probe `3/3` (clean chat, forced tool call, clean SSE) |
| Soak | `20/20` OK at C=2 over 90 s, `0` errors |
| Memory fit (`tesserax size`, target + drafter + vision loaded) | weights + drafter + vision `11.39 GB` + KV `5.48 GB` + scratch `1.18 GB` + load copy `0.93 GB` = **`18.99 / 19.07 GB`** (`fits: true`) |

Quality of the weights (from the [weights card](https://huggingface.co/kindlingai/inkling-2-mini-exlr8-bit225)): full-vocab KL `0.03658` (mean), `0.00998` (median), top-1 `93.24%`, PPL `5.4099`; 1,362 tasks pooled `93.10%` (HumanEval+ `92.68%`, GPQA-Diamond `73.23%`, MATH-500 `97.20%`, GSM8K `97.00%`).

### Re-check on the published engine commit (2026-12-01, 10:30-11:15 PM PT)

Fresh `cargo build --release --bin tesserax` of `8d12f587` (`tesserax --version`: `commit=8d12f587...`), same Mac, same weights, the `serve.sh` flags above:

- Known-answer QA **`10/10`** (`32.5–48.3 tok/s`), tool calls `2/2`, soak `19/19` OK with `0` errors
- Decode, 1 chat: code `41.0`, math `39.4`, JSON `32.1`, CJK `27.3`, prose `26.5` tok/s
- Total tok/s: `37.0` (C=1) · `32.4` (C=2) · `42.7` (C=4) · `42.9` (6 on 4 slots, 6/6 OK)
- Cold prefill: `208.7` @ 4,715 · `204.7` @ 9,395 · `172.2` @ 36,976 tokens; 37K needle recalled
- Prefix reuse: turn 2 reused `4,391 / 4,459` tokens, TTFT `23.76 s → 0.92 s → 0.65 s`
- Vision: read this repo's recipe card (model name and `35.2 tok/s`) in `17.5 s`; named three units from an app screenshot in `15.7 s`
- `tesserax size` (text weights): `16.89 / 19.07 GB`, `fits: true`

Raw receipts live in [`receipts/`](receipts/). `v02-recheck-8d12f587-*` = this re-check; v0.1 receipts (`measured-*`, `recheck-661c3b40-*`) stay there for comparison.

---

## Settings

| Flag | Value | Why |
|---|---|---|
| `--head-dtype` | `q4_0` | Group-32 Q4_0 unembed head (`259 MB` vs `922 MB` BF16; 64-col `M=3..8` MMA) |
| `--kv-dtype` | `fp8` | Native Metal FP8 E4M3 paged KV (`flash_sunk_metal`, `sunk_dec_metal`) |
| `--max-model-len` / `--kv-cache-tokens` | `262144` / `262144` | 256K paged pool shared by the slots |
| `--slots` / `--max-batch-rows` | `4` / `512` | 4 concurrent streams, `tiled_64x64` + MMA trellis prefill |
| `--reuse-prefix` | on | Multi-turn prefix cache |
| `--shape` | `lanes_metal:mrow_simds=2`, `lanes_metal:wide_simds=4` | Higher M4 occupancy for `bf16` projections |
| `--draft` / `--spec-adaptive` | weights dir / on | Melded DFlash2 drafter (`dflash2-melded.safetensors`) with adaptive draft length |

Run `./serve.sh --no-draft` to serve without speculative decoding.

## What you need

- Apple Silicon Mac with **24 GB+** unified memory (measured on a stock Mac mini M4 24 GB)
- **16 GB** free disk for the weights, plus the Tessera build
- Rust toolchain (pinned by Tessera's `rust-toolchain.toml`) and Xcode Command Line Tools

---

## Credits

- **Model:** [Thinking Machines Lab](https://huggingface.co/thinkingmachines), Inkling-2-Mini (Apache-2.0).
- **Engine, EXLR8 format and `bit225` weights:** [KindlingAI](https://github.com/kindlingai), Matt (@mmastrac), Chuck (@ck2084), Steve (@coffeedev).
- **Metal and vision work for this recipe:** Tessera PRs #1536–#1540, #1586 and #1588 (FP8 + paged KV in the sunk attention kernels, melded DFlash2 loader, uniform PMCGX FP16 MMA trellis, coalesced Q4_0 decode, Inkling2 mixed widths, the `inkling2_vision` tower, 64x64 tiled prefill).

Not affiliated with or endorsed by Thinking Machines Lab.

## License

Recipe scripts and documentation: [Apache-2.0](LICENSE). Model weights: Apache-2.0 per [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini). Tessera: see its own license.
