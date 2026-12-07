---
base_model: microsoft/harrier-oss-v1-0.6b
base_model_relation: finetune
library_name: sentence-transformers
pipeline_tag: feature-extraction
license: mit
language:
- en
- pt
- zh
- es
- fr
- de
- ja
- ko
tags:
- sentence-transformers
- feature-extraction
- embeddings
- hindsight
- agent-memory
- lora
- peft
- text-embeddings-inference
- long-context
- multilingual
---

# harrier-oss-v1-0.6b-hindsight-v1

A Hindsight-specialized LoRA fine-tune of [`microsoft/harrier-oss-v1-0.6b`](https://huggingface.co/microsoft/harrier-oss-v1-0.6b) (Qwen3-0.6B backbone, 1,024-dim last-token pooling, 32,768-token context) optimized for [Hindsight](https://github.com/hindsightai/hindsight) agent memory retrieval and drop-in serving with HuggingFace Text Embeddings Inference (TEI).

- **Serving recipes, Dockerfiles, benchmarks & training code:** [github.com/SpaceshipCreative/hindsight-models](https://github.com/SpaceshipCreative/hindsight-models)
- **Companion decision model:** [`SpaceshipCreative/GLiDE-2B-hindsight-v2`](https://huggingface.co/SpaceshipCreative/GLiDE-2B-hindsight-v2) *(previous release: [`GLiDE-2B-hindsight-v1`](https://huggingface.co/SpaceshipCreative/GLiDE-2B-hindsight-v1))*

> **What is included in this repository:**
> - **Repository root:** Drop-in merged `bfloat16` SentenceTransformers / TEI checkpoint (`model.safetensors`, `1_Pooling/`, `modules.json`, `config.json`, tokenizer). Mount or pass directly to `text-embeddings-inference` or `SentenceTransformer(...)`.
> - **`lora/` subfolder:** Lightweight PEFT LoRA adapter (`adapter_model.safetensors`, `adapter_config.json`, ~20 MB) + full `eval_history.json`.

---

## Why This Fine-Tune Exists

Base `microsoft/harrier-oss-v1-0.6b` is a strong general multilingual embedder (69.0 MTEB v2), but evaluating it in Hindsight's TEI recall pipeline and against [`benchmarks.hindsight.ai/models/embeddings`](https://benchmarks.hindsight.ai/models/embeddings) exposed concrete retrieval gaps:

1. **Prompt-free TEI penalty:** Hindsight sends raw unprefixed queries to `/embed` by default (matching `hs-embed-1`), whereas base Harrier expects an asymmetric query instruction prefix—costing `-5.0` pts R@1 (`-3.6` pts nDCG@10) out of the box.
2. **Exact alphanumeric identifiers & rare proper nouns (`error-code`, `rare-surname`):** Subword smoothing caused 1-character mutated error codes (`ERR-9142` vs `ERR-9147`) and rare multi-subword surnames to collapse to nearly identical vectors (`+0.0026` cosine margin!).
3. **Multi-hop causal chains & temporal anchors (`cause-chain`, `temporal_memory`):** Root-cause facts without surface overlap to the symptom query and month/date-specific memories scored poorly in first-stage recall.
4. **Long-context needle/passkey & 3,000-character Hindsight chunks (`LongEmbed`, `BEAM`):** Despite a native 32K RoPE window, base Harrier scored just `4.5%` R@1 on 3K-token needle-in-haystack retrieval.

---

## Training Recipe

- **Architecture:** `Qwen3Model` (`hidden_size=1024`, 28 layers, last-token pooling, L2 normalization).
- **LoRA config (`r=16`, `lora_alpha=32`, `dropout=0.05`, `10.1M` / `1.67%` trainable params):** Targets `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` across all 28 layers.
- **GradCache Contrastive Objective (2× RTX 3090 DDP):**
  - Cross-GPU all-gathered `CachedMultipleNegativesRankingLoss` (`64` queries × `256` docs per step, temperature $\tau = 0.05$, scale `20.0`, `max_len=3072`) plus explicit `0.35×` local hard-negative margin cross-entropy.
  - **Dual-mode query training (50% unprefixed / 50% Harrier `web_search_query` prefix):** Eliminates the prompt mismatch so the model performs identically whether called raw via TEI or with Harrier's query instruction.
  - **Base-Harrier representation anchor (`0.25×` cosine preservation via `disable_adapter()`):** Preserves general English and multilingual geometry (MTEB v2, NanoBEIR, MIRACL, Belebele PT & ZH-TW).
- **Training data (8,793 train / 1,083 val — zero private/personal data, zero benchmark test leakage):**
  - **Public `train`-split-only data (`5,909` train / `691` val):** `hotpotqa/hotpot_qa` multi-hop hard distractors, `rajpurkar/squad_v2` same-article hard distractors, and programmatic 1.5K–3.5K token needle/passkey haystacks built from public train texts.
  - **Fictional synthetic Hindsight data (`2,884` train / `392` val):** Programmatic `error_code` (1-char mutated hard negatives), `rare_surname` (disjoint train/val surname sets), plus 400 fictional scenarios covering `cause_chain`, `temporal_memory`, 3,000-char Hindsight `beam_chunks` / `beam_turns`, and multilingual retrieval across `pt`, `zh-Hant`, `zh-Hans`, `es`, `fr`, `de`, `ja`, and `ko`.
- **Selection:** Best checkpoint selected at End of Epoch 1 (step 137, `lr=1.5e-4`, peak dual nDCG@10 = `85.98`).

---

## Benchmarks

### Hindsight Models Embedding Suite (`benchmarks.hindsight.ai/models/embeddings`, Unprefixed)

Evaluated strictly **unprefixed** (matching Hindsight's default TEI `/embed` behavior and `hs-embed-1`) using [`eval_embed_mteb.py`](https://github.com/SpaceshipCreative/hindsight-models/blob/main/benchmarks/eval_embed_mteb.py) and [`eval_embed_long_memory.py`](https://github.com/SpaceshipCreative/hindsight-models/blob/main/benchmarks/eval_embed_long_memory.py):

| Benchmark Column | Metric | `hs-embed-1` (112M) | **`harrier-oss-v1-0.6b-hindsight-v1`** | Delta |
| :--- | :---: | :---: | :---: | :---: |
| **NanoBEIR** (13 tasks) | nDCG@10 | `61.3` | **`63.1`** | **+1.8** |
| **MTEB English v2 retrieval** (10 tasks) | nDCG@10 | `50.8` | **`52.0`** | **+1.2** |
| **MIRACL** (7 langs: de, en, es, fr, ja, ko, zh) | nDCG@10 | `52.0` | **`54.2`** | **+2.2** |
| **Belebele, Portuguese** | nDCG@10 | `91.6` | **`94.6`** | **+3.0** |
| **Belebele, Traditional Chinese** | nDCG@10 | `91.5` | **`95.0`** | **+3.5** |
| **LongEmbed, long documents** (4 tasks, 32K) | nDCG@10 | `58.6` | **`67.7`** | **+9.1** |
| **LongEmbed, needle & passkey** (256–32K) | nDCG@1 | `75.1` | **`79.6`** | **+4.5** |
| **Standard 7-Column Mean (MTEB / LongEmbed / MIRACL / Belebele)** | — | `68.7` | **`72.3`** | **+3.6 (7/7 wins)** |
| **BEAM 100K, Hindsight-sized chunks** (355 Qs) | R@10 | `46.5` | **`76.9`**\* | `+30.4`\* |
| **BEAM 1M, Hindsight-sized chunks** (625 Qs) | R@10 | `32.7` | **`64.3`**\* | `+31.6`\* |
| **BEAM 1M, turn-level** (625 Qs) | R@10 | `37.5` | **`63.7`**\* | `+26.2`\* |
| **LMEB** (all 22 families vs Hindsight's 17-dataset subset) | nDCG@10 | **`52.3`** | `44.9`\* | `−7.4`\* |
| **BEAM 10M** | R@10 | `31.4` | *N/A*\*\* | — |
| **Overall 11-Column Mean (measured cols)** | — | `59.1` | **`68.7`** | **+9.6** |

*\*Methodology notes: Our BEAM harness scores hit-any-gold-turn in top 10 over per-conversation pools from `Mohammadta/BEAM` (Hindsight's harness may use stricter all-evidence recall or different chunking). Our LMEB run evaluates all 22 families in `KaLM-Embedding/LMEB` strictly unprefixed (e.g. `EPBench` 91.0, `MemGovern` 82.8, `MLDR` 77.9, `SciFact` 73.5, `Dialogue/LongMemEval` 11.3).*
*\*\*`BEAM 10M` turn-level `source_chat_ids` are not published in `Mohammadta/BEAM` on HuggingFace.*

### Full-Corpus Held-Out Retrieval (1,083 Queries × 4,776 Shared Docs — Unprefixed TEI Mode)

| Task / Metric | Base `harrier-oss-v1-0.6b` | `harrier-oss-v1-0.6b-hindsight-v1` | Delta |
| :--- | :---: | :---: | :---: |
| **Overall nDCG@10** | `68.10%` | **`86.00%`** | **+17.90 pts** |
| **Overall R@1 / R@10** | `54.85%` / `81.16%` | **`77.47%` / `94.28%`** | **+22.62 / +13.12 pts** |
| **Overall HN_R@1** (1 vs hard negatives) | `75.35%` | **`95.57%`** | **+20.22 pts** |
| **Prefixed vs. Unprefixed nDCG@10 gap** | `−3.56` pts (`71.66` vs `68.10`) | **`+0.03` pts** (`85.97` vs `86.00`) | **Eliminated** |
| **`error_code`** (`R@1` / `HN_R@1`) | `46.4%` / `57.9%` | **`100.0%` / `100.0%`** | **+53.6 / +42.1 pts** |
| **`long_needle`** (3K-token needle/passkey, `R@1` / `nDCG@10`) | `4.5%` / `4.5%` | **`92.9%` / `94.9%`** | **+88.4 / +90.4 pts** |
| **`temporal_memory`** (`R@1` / `nDCG@10`) | `31.6%` / `65.7%` | **`100.0%` / `100.0%`** | **+68.4 / +34.3 pts** |
| **`cause_chain`** (`R@10` / `HN_R@1`) | `73.7%` / `43.9%` | **`93.0%` / `96.5%`** | **+19.3 / +52.6 pts** |
| **`beam_chunks`** (3,000-char chunks, `R@10` / `nDCG@10`) | `94.4%` / `47.3%` | **`100.0%` / `59.8%`** | **+5.6 / +12.5 pts** |
| **`rare_surname`** (`HN_R@1` / `nDCG@10`) | `93.8%` / `33.2%` | **`100.0%` / `41.1%`** | **+6.2 / +7.9 pts** |
| **`hotpot_multihop`** (`nDCG@10`) | `84.28%` | **`90.79%`** | **+6.51 pts** |
| **`general_en_replay`** (`nDCG@10`, MTEB guard) | `90.90%` | **`91.55%`** | **+0.65 pts (no forgetting)** |
| **`multilingual_pt` / `zh-Hant` / `de/es/fr/ja/ko`** | `92.6%` / `100%` / `63.1–100%` | **All `100.0%` R@1 & nDCG@10** | **+3.7 to +36.9 pts** |

### Out-of-Distribution Cosine Margin Stress Test (Unprefixed)

Reloaded via `SentenceTransformer(...)` (`min_cos_parity = 0.9997` vs unmerged PEFT adapter):

| Unseen Edge Case | Base `harrier-oss-v1-0.6b` Margin | `harrier-oss-v1-0.6b-hindsight-v1` Margin | Lift |
| :--- | :---: | :---: | :---: |
| **1-char error code (`ERR-9142` vs `ERR-9147`)** | `+0.0026` (`0.703` vs `0.700`) | **`+0.2231`** (`0.848` vs `0.625`) | **86×** |
| **Unseen rare surname (`Szymankiewicz` vs `Szymanski`)** | `+0.0158` (`0.768` vs `0.752`) | **`+0.0989`** (`0.704` vs `0.605`) | **6.3×** |
| **Causal chain (504 timeouts → dropped DB index)** | `+0.1098` (`0.584` vs `0.474`) | **`+0.2509`** (`0.367` vs `0.116`) | **2.3×** |
| **Temporal month (Feb 2026 expiry vs Aug 2025 renewal)** | `+0.0376` (`0.594` vs `0.556`) | **`+0.1583`** (`0.417` vs `0.258`) | **4.2×** |

---

## Usage

### 1. HuggingFace Text Embeddings Inference (TEI — Recommended for Hindsight)

```bash
docker run --gpus all -p 8002:80 \
  ghcr.io/huggingface/text-embeddings-inference:120-1.9.4 \
  --model-id SpaceshipCreative/harrier-oss-v1-0.6b-hindsight-v1 \
  --auto-truncate \
  --max-concurrent-requests 512 \
  --max-batch-tokens 16384 \
  --max-client-batch-size 64
```

*(Use image tag `89-1.9.4` for Ada/L4, `1.9.4` for A100/H100, or `120-1.9.4` for Blackwell `sm_120`.)*

Full multi-container Hindsight serving recipes (`docker-compose.yml` + Dockerfiles + training scripts) are in:
**[github.com/SpaceshipCreative/hindsight-models](https://github.com/SpaceshipCreative/hindsight-models)**

### 2. Sentence Transformers (Works Prompt-Free or Prefixed)

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer(
    "SpaceshipCreative/harrier-oss-v1-0.6b-hindsight-v1",
    model_kwargs={"dtype": "bfloat16"},
)

# Works directly without query prompts (matching Hindsight / TEI default):
q = model.encode(["What caused error ERR-9142 in settlement-bus?"], normalize_embeddings=True)
docs = model.encode([
    "During the April 2026 rollout of settlement-bus, workers logged ERR-9142 due to expired OAuth keys.",
    "During the April 2026 rollout of settlement-bus, workers logged ERR-9147 due to expired OAuth keys.",
], normalize_embeddings=True)
print((q @ docs.T).tolist())
```

### 3. Loading Only the PEFT LoRA Adapter (`lora/`)

```python
from peft import PeftModel
from transformers import AutoModel

base = AutoModel.from_pretrained("microsoft/harrier-oss-v1-0.6b", dtype="bfloat16")
model = PeftModel.from_pretrained(
    base,
    "SpaceshipCreative/harrier-oss-v1-0.6b-hindsight-v1",
    subfolder="lora",
)
```

---

## License

MIT License (inherited from [`microsoft/harrier-oss-v1-0.6b`](https://huggingface.co/microsoft/harrier-oss-v1-0.6b)).
