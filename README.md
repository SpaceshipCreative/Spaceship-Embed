# Spaceship-Embed

Production **Hugging Face Text Embeddings Inference (TEI)** deployment stack, LoRA training pipeline, evaluation harness, and technical documentation for **[`SpaceshipCreative/Spaceship-Embed`](https://huggingface.co/SpaceshipCreative/Spaceship-Embed)** — a `596M`-parameter English embedding model specifically tuned for **agentic memory retrieval performance** in **[Hindsight](https://hindsight.ai)** ([`hindsightai/hindsight`](https://github.com/hindsightai/hindsight)) and **[Honcho](https://honcho.dev)** ([`plastic-labs/honcho`](https://github.com/plastic-labs/honcho)). Built on `microsoft/harrier-oss-v1-0.6b` (`Qwen3-0.6B`, `1,024` dims, `32K` context, MIT license).

Unlike general query-prompted embedders, **`Spaceship-Embed`** is distilled for **unprefixed (prompt-free) retrieval** — matching [Hindsight](https://github.com/hindsightai/hindsight) and [Honcho](https://github.com/plastic-labs/honcho)'s default TEI `/embed` production call pattern with **~1.8 GiB VRAM** and **no custom CUDA kernels required** (runs natively on stock upstream Hugging Face TEI or optional vLLM pooling).

---

## Architecture & Serving Footprint

| Property | Value |
| :--- | :--- |
| **Base Architecture** | `microsoft/harrier-oss-v1-0.6b` (`Qwen3Model`, 28 layers, width `1,024`, last-token pooling, L2-normalized) |
| **Parameters** | `596M` (`~1.19 GB` fp16/bf16 weights) |
| **Context Length** | Up to `32,768` tokens (`16,384` default batch token budget in TEI) |
| **Prompting Mode** | **Unprefixed (prompt-free)** — raw queries and documents directly |
| **Primary Runtime** | **Hugging Face TEI (`1.9.4`)** — Rust + FlashAttention, ~`1.8 GiB` VRAM, `/embed` + `/v1/embeddings` |
| **Optional Runtime** | **vLLM (`v0.34.0+`)** via `--runner pooling` (`/v1/embeddings`) |
| **License** | MIT |
| **Hugging Face Weights** | **[`SpaceshipCreative/Spaceship-Embed`](https://huggingface.co/SpaceshipCreative/Spaceship-Embed)** (`v2e`, `α = 0.75`) *(v1 archive: [`harrier-oss-v1-0.6b-hindsight-v1`](https://huggingface.co/SpaceshipCreative/harrier-oss-v1-0.6b-hindsight-v1))* |

---

## Quick Start (Docker Compose + TEI)

### 1. Choose Your GPU Image Tag

Copy `.env.example` to `.env` and select the `TEI_IMAGE_TAG` matching your GPU architecture:

| Hardware | CUDA Arch | `TEI_IMAGE_TAG` |
| :--- | :---: | :--- |
| **Blackwell** (`RTX PRO 6000`, `RTX 5090`, `B200`) | `sm_120` | `120-1.9.4` *(default)* |
| **Hopper** (`H100`, `H200`) | `sm_90` | `hopper-1.9.4` |
| **Ada Lovelace** (`L4`, `L40S`, `RTX 4090`) | `sm_89` | `89-1.9.4` |
| **Ampere** (`RTX 3090`, `A10`, `A100`) | `sm_86` / `sm_80` | `86-1.9.4` *(or `1.9.4` for A100)* |
| **CPU-only** | — | `cpu-1.9.4` |

### 2. Start the TEI Server

```bash
cp .env.example .env
docker compose up -d
```

To serve a **local merged checkpoint** directory (mounted read-only to `/model`):

```bash
LOCAL_MODEL_DIR=/path/to/spaceship-embed docker compose --profile local up -d
```

To serve via **vLLM** (`/v1/embeddings`) instead of TEI:

```bash
docker compose --profile vllm up -d
```

### 3. Verify Serving Health, Normalization & Semantic Margins

```bash
python3 scripts/smoke_test_tei.py --url http://127.0.0.1:8002
```

### 4. Hindsight / Honcho Integration

Hindsight connects directly to TEI's `/embed` endpoint with unprefixed queries:

```bash
HINDSIGHT_API_EMBEDDINGS_PROVIDER=tei
HINDSIGHT_API_EMBEDDINGS_TEI_URL=http://127.0.0.1:8002
```

---

## Benchmark Summary (Unprefixed / Prompt-Free Retrieval)

All evaluations run strictly **unprefixed** (`--prompt-mode none`) via our unified harness (`benchmarks/eval_embed_mteb.py`, `benchmarks/eval_embed_long_memory.py`, `benchmarks/eval_hindsight_native.py`, `benchmarks/eval_honcho_native.py`). See [`docs/HARRIER_V2_TECHNICAL_REPORT.md`](docs/HARRIER_V2_TECHNICAL_REPORT.md) and [`benchmarks/results/`](benchmarks/results) for complete phase-0 baselines, ablations, and cosine-calibration diagnostics.

### Dev & Agent-Memory Progression (`v1` → `v2e`)

| Model (`unprefixed`, single harness) | `NanoBEIR` *(nDCG@10)* | `SCIDOCS` *(nDCG@10)* | `BEAM 100K` *(R@1 / R@10 / R@50)* | Native Hindsight Eval *(R@1 / R@10 / R@50 / nDCG@10)* | Native Honcho Eval *(R@1 / R@10 / R@50 / nDCG@10)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `hindsight-ai/hs-embed-1` *(112M, CPU)* | `61.3` | `19.67` | `26.5 / 57.5 / 80.3` | — | — |
| Base `harrier-oss-v1-0.6b` *(unprefixed)* | `54.7` | `7.93` | `31.8 / 71.0 / 91.5` | — | — |
| Base `harrier-oss-v1-0.6b` *(prompted)* | `66.3` | `23.19` | `38.9 / 78.9 / 95.8` | — | — |
| **`Spaceship-Embed v1`** *(published HF)* | `63.1` | `8.13` | `27.9 / 70.1 / 92.4` | — | — |
| **`Spaceship-Embed v2a`** *(`α = 0.50`)* | `64.9` | `26.04` | `39.4 / 78.0 / 95.8` | — | — |
| **`Spaceship-Embed v2e`** *(`ep1, α = 0.75`, published HF)* | **`66.4`** | **`25.71`** | **`36.6 / 80.6 / 94.9`** | **`56.59 / 90.43 / 98.40 / 72.73`** | **`56.52 / 84.32 / 99.17 / 70.14`** |
| **`Spaceship-Embed v2e`** *(`ep1, α = 1.0`)* | **`66.4`** | `25.04` | `33.2 / 79.4 / 94.9` | `56.04 / 90.16 / 99.40 / 72.50` | `57.76 / 85.51 / 99.38 / 71.08` |

*Note: Published **`SpaceshipCreative/Spaceship-Embed`** (`v2e, ep1, α = 0.75`) eliminates `v1`'s unprefixed `SCIDOCS` collapse (`8.13 → 25.71`, surpassing prompted base `23.19`) and recovers full unprefixed `NanoBEIR` (`66.4`, matching prompted base `66.3` with zero query prompts) while reaching `80.6%` R@10 on `BEAM 100K`, `90.4%` R@10 (`98.4%` R@50) on native Hindsight eval, and `84.3%` R@10 (`99.2%` R@50) on native Honcho eval.*

---

## Repository Structure

```text
Spaceship-Embed/
├── docker-compose.yml              # Production TEI service (+ local & vLLM profiles)
├── .env.example                    # Architecture tags (sm_120/90/89/86/CPU) & batching flags
├── scripts/
│   └── smoke_test_tei.py           # Live TEI health, L2-norm, latency & margin verifier
├── training/                       # Full LoRA + GradCache training & WiSE-FT merge pipeline
│   ├── train_harrier_lora.py       # Multi-task GradCache + prompt-free anchor distillation trainer
│   ├── merge_harrier.py            # WiSE-FT LoRA merger + SentenceTransformers parity check
│   ├── build_eval_blocklist.py     # Strict decontamination blocklist builder
│   ├── build_v2_public_english.py  # Public English contrastive retrieval builder
│   ├── build_public_hindsight_banks.py
│   ├── build_v2d_hindsight_data.py
│   ├── build_v2e_diverse_timelines.py
│   ├── build_v2e_unified_data.py
│   ├── generate_synthetic_retrieval.py
│   ├── combine_retrieval.py
│   ├── mine_and_score_teacher.py   # Multi-GPU Qwen3-Embedding-8B teacher encoding & FN mining
│   ├── encode_vllm_teacher2.py     # Secondary teacher encoding helper
│   └── configs/                    # Recorded v2b–v2e train configs & eval histories
├── benchmarks/                     # Unified single-harness evaluation suite
│   ├── eval_embed_mteb.py          # NanoBEIR, MTEB(eng, v2), SCIDOCS hubness diag, MIRACL/Belebele
│   ├── eval_embed_long_memory.py   # BEAM 100K/1M, LongEmbed (32K), scene-scoped LMEB
│   ├── eval_hindsight_native.py    # Native Hindsight bank recall & similarity-graph diagnostics
│   ├── eval_honcho_native.py       # Native Honcho peer conclusion & message recall
│   ├── eval_memory_diagnostics.py  # Cosine calibration, length bias & superseded-link diagnostics
│   ├── compare_embed_runs.py       # Paired bootstrap CIs across runs
│   └── results/                    # Archived JSON outputs across phase0, ablations, and v1–v2e
└── docs/
    ├── HARRIER_V2_TECHNICAL_REPORT.md
    ├── HARRIER_V2_HANDOFF.md
    ├── EVALUATION_PROTOCOL.md
    └── HF_MODEL_CARD.md
```

---

## Training & Evaluation Quickstart

### Reproduce LoRA Merge & Parity Verification

```bash
python3 training/merge_harrier.py \
  --base-model microsoft/harrier-oss-v1-0.6b \
  --adapter-dir /path/to/best_adapter \
  --wise-alpha 0.75 \
  --out-dir /path/to/merged_spaceship_embed
```

### Run Unprefixed Dev Evaluation

```bash
# General English & SCIDOCS hubness diagnostic (strictly unprefixed)
python3 benchmarks/eval_embed_mteb.py \
  --model SpaceshipCreative/Spaceship-Embed \
  --prompt-mode none \
  --dev-only --scidocs-diag \
  --out-json benchmarks/results/my_mteb_dev.json

# Long-context agent memory (BEAM 100K + LongEmbed Needle/Passkey)
python3 benchmarks/eval_embed_long_memory.py \
  --model SpaceshipCreative/Spaceship-Embed \
  --prompt-mode none \
  --out-json benchmarks/results/my_long_dev.json
```

---

## SpaceshipCreative Agent-Memory Suite & Related Repositories

Tuned specifically for agentic memory retrieval and reasoning in **[Hindsight](https://hindsight.ai)** ([GitHub](https://github.com/hindsightai/hindsight)) and **[Honcho](https://honcho.dev)** ([GitHub](https://github.com/plastic-labs/honcho)):

| Role | Hugging Face Model | Serving Runtime | Repository |
| :--- | :--- | :--- | :--- |
| **Decision Engine** (`:8001`) | [`SpaceshipCreative/AMMiE-2B`](https://huggingface.co/SpaceshipCreative/AMMiE-2B) · [`FP8`](https://huggingface.co/SpaceshipCreative/AMMiE-2B-FP8) · [`NVFP4-QAD`](https://huggingface.co/SpaceshipCreative/AMMiE-2B-NVFP4-QAD) | Custom `FastGlide` Triton/CUDA Engine (`3.62 ms`) | [`SpaceshipCreative/AMMiE-2B-Inference-Engine`](https://github.com/SpaceshipCreative/AMMiE-2B-Inference-Engine) |
| **Embedding Engine** (`:8002`, *this repo*) | **[`SpaceshipCreative/Spaceship-Embed`](https://huggingface.co/SpaceshipCreative/Spaceship-Embed)** | Stock Hugging Face TEI (`1.9.4`, `~1.8 GiB`) or vLLM | [`SpaceshipCreative/Spaceship-Embed`](https://github.com/SpaceshipCreative/Spaceship-Embed) |
| **Reranker Engine** (`:8003`) | [`SpaceshipCreative/Vetti-Rerank-1.5B`](https://huggingface.co/SpaceshipCreative/Vetti-Rerank-1.5B) | Native `vllm serve` (`/v1/rerank`, `66 ms` @ N=50) | [`SpaceshipCreative/hindsight-models`](https://github.com/SpaceshipCreative/hindsight-models) |

## License

MIT License — see [`LICENSE`](LICENSE).
