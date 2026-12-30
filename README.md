# The Physics of Tokens: How Silicon Bottlenecks Built the Modern LLM

<p align="center">
  <img src="docs/assets/cover.jpg" alt="The Physics of Tokens Book Cover" width="300" />
</p>

A first-principles, systems-first book on modern large language model design and implementation—from raw silicon memory hierarchies and tokenization up through FlashAttention, MLA, Hybrid Attention, MoE, cluster-scale training, FP8/NVFP4 quantization, RLVR reasoning, PagedAttention, disaggregated serving, and speculative decoding.

- **Start Here (15-Min Overview):** [`docs/tutorial.md`](docs/tutorial.md) — Standalone end-to-end intro covering inference, modern upgrades, pre-training, post-training (SFT/DPO/RLVR), and serving
- **Manuscript Size:** 14 chapters (Chapter 0 + Chapters 1–13), ~37,000 words
- **EPUB Edition:** [`epub/the-physics-of-tokens.epub`](epub/the-physics-of-tokens.epub) (EPUB3 with cover art, Table of Contents, and universal HTML5/CSS math)
- **MkDocs Material Site:** Configured via [`mkdocs.yml`](mkdocs.yml) with MathJax, Mermaid diagrams, dark/light mode, and automated GitHub Pages deployment (`.github/workflows/docs.yml`)
- **Master Blueprint:** [`docs/OUTLINE.md`](docs/OUTLINE.md)

---

## Building Locally

### Preview the MkDocs Material Site
```bash
pip install mkdocs-material pymdown-extensions markdown-callouts
mkdocs serve
# Or verify a strict production build:
mkdocs build --strict
```

### Rebuild the EPUB
```bash
# Requires pandoc 3+
python3 scripts/build_epub.py
```

---

## Table of Contents

### Part I: The Machine Room (Hardware Physics & the Anatomy of a Token)
- **Chapter 0:** [The Life of a Token](docs/chapters/00_the_life_of_a_token.md) — *What physically happens inside GPU RAM between pressing Enter and seeing `" Paris"`, and which 128 kilobytes actually change.*
- **Chapter 1:** [The Bandwidth Wall](docs/chapters/01_the_bandwidth_wall.md) — *Why a 989-TFLOPS H100 sits 99.7% idle during single-user decode, and the Roofline Law that governs every chip.*
- **Chapter 2:** [The Tax on Every Word (Tokenization & Embeddings)](docs/chapters/02_tokenization_and_embeddings.md) — *BPE shipping crates, why models struggle to spell `"strawberry"`, `SolidGoldMagikarp`, and pricing `lm_head` at 32K vs. 256K vocab.*
- **Chapter 3:** [The Transformer's Quiet Makeover](docs/chapters/03_the_transformers_quiet_makeover.md) — *Why a 2026 decoder block replaced Post-Norm, LayerNorm, ReLU, and biases with Pre-Norm, fused RMSNorm, SwiGLU, and QK-Norm.*

### Part II: Taming Attention & Long Memory
- **Chapter 4:** [Attention Meets SRAM (The FlashAttention Revolution)](docs/chapters/04_flash_attention.md) — *How IO-aware SRAM tiling, Online Softmax, and backward recomputation do more math to run 2–4× faster in linear memory.*
- **Chapter 5:** [The KV Cache Crisis (MHA → MQA → GQA → MLA)](docs/chapters/05_the_kv_cache_crisis.md) — *Why conversation notes outweigh a 70B model at 128K context, and how GQA and DeepSeek's MLA matrix absorption shrink them by >93%.*
- **Chapter 6:** [Time, Distance, and the End of Quadratic Attention (RoPE, Context Extension & Hybrids)](docs/chapters/06_rope_and_hybrid_attention.md) — *RoPE clock hands, YaRN scaling, attention sinks, and why 2025–2026 models interleave Gated DeltaNet / Mamba-2 with periodic full-attention anchors.*

### Part III: Scale, Sparsity, and Thinking Time
- **Chapter 7:** [The Sparse Bet (Mixture of Experts)](docs/chapters/07_mixture_of_experts.md) — *Fine-grained + shared experts, auxiliary-loss-free bias balancing, node-limited routing, and why MoE trades FLOPs for VRAM.*
- **Chapter 8:** [Training at Cluster Scale (Parallelism, Scaling Laws & Hardware Survival)](docs/chapters/08_cluster_scale_training.md) — *Chinchilla vs. 15T-token over-training, 16-byte AdamW math, 5D parallelism across Four Speed Zones, DualPipe, and surviving 419 crashes in 54 days.*
- **Chapter 9:** [The Art of Losing Precision (BF16, FP8, and the 4-Bit Frontier)](docs/chapters/09_quantization_and_precision.md) — *Floating-point bit anatomy, emergent >6.7B activation outliers, DeepSeek-V3's FP8 recipe, and Blackwell's MXFP4 / NVFP4 two-level microscaling.*
- **Chapter 10:** [From Next-Token Predictor to Reasoner (Post-Training, RLVR & Test-Time Compute)](docs/chapters/10_post_training_and_reasoning.md) — *SFT → RLHF/PPO & DPO → RLVR and critic-free GRPO, DeepSeek-R1-Zero's self-verification, and why reasoning shifts the bottleneck to inference.*

### Part IV: Production Inference Engines (Where Every Microsecond Costs Money)
- **Chapter 11:** [Virtual Memory for Tokens (PagedAttention, Continuous Batching & Prefix Caching)](docs/chapters/11_paged_attention_and_batching.md) — *Killing 60–80% KV memory waste with Orca continuous batching, vLLM's 1962-style paging, and SGLang's RadixAttention prefix tree.*
- **Chapter 12:** [Splitting the Brain (Chunked Prefill & Disaggregated Serving)](docs/chapters/12_chunked_prefill_and_disaggregation.md) — *Eliminating prefill-decode freezes via Sarathi-Serve chunked prefill and DistServe / Mooncake / vLLM disaggregated GPU pools over RDMA.*
- **Chapter 13:** [Cheating Serial Time (Speculative Decoding, MTP & The Co-Designed Stack)](docs/chapters/13_speculative_decoding_and_finale.md) — *Exact lossless rejection sampling, EAGLE-3, native Multi-Token Prediction, when speculation hurts at high batch, and the Master Stack Cheat Sheet.*
