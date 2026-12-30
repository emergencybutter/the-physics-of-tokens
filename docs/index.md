# The Physics of Tokens

**How Silicon Bottlenecks Built the Modern LLM**

<p align="center">
  <img src="assets/cover.jpg" alt="The Physics of Tokens Book Cover" width="320" style="border-radius: 8px; box-shadow: 0 12px 32px rgba(0,0,0,0.35);" />
</p>

Almost every major breakthrough in modern LLM design—FlashAttention, Grouped-Query Attention, Multi-head Latent Attention, Hybrid Recurrence, Mixture of Experts, FP8 & NVFP4 microscaling, PagedAttention, disaggregated serving, and speculative decoding—was not invented to make the math prettier. It was invented to stop a 700-watt chip from staring at the ceiling waiting for bytes to arrive.

This 14-chapter (~36,700-word) book walks through the modern LLM stack from first principles, anchored in real hardware specs (H100 / H200 / B200), verified research papers, back-of-the-envelope calculations, and concrete mental models.

[Read 15-Min End-to-End Tutorial](tutorial.md){ .md-button .md-button--primary }
[Download EPUB](assets/the-physics-of-tokens.epub){ .md-button }
[Start Book: Chapter 0](chapters/00_the_life_of_a_token.md){ .md-button }

---

## Inside the Book

### Part I: The Machine Room
- [**Chapter 0: The Life of a Token**](chapters/00_the_life_of_a_token.md) — Follow five words through Llama 3 8B in GPU RAM and watch which 128 kilobytes actually change.
- [**Chapter 1: The Bandwidth Wall**](chapters/01_the_bandwidth_wall.md) — Why a 989-TFLOPS GPU spends 99.7% of decode idle, and the Roofline Law that explains every chip.
- [**Chapter 2: The Tax on Every Word**](chapters/02_tokenization_and_embeddings.md) — BPE shipping crates, `"strawberry"`, `SolidGoldMagikarp`, and pricing `lm_head` at 32K vs. 256K vocab.
- [**Chapter 3: The Transformer's Quiet Makeover**](chapters/03_the_transformers_quiet_makeover.md) — Pre-Norm, fused RMSNorm, SwiGLU, QK-Norm, and auditing a 2026 decoder block against 2017.

### Part II: Taming Attention & Long Memory
- [**Chapter 4: Attention Meets SRAM**](chapters/04_flash_attention.md) — FlashAttention-1 through 3/4, SRAM tiling, Online Softmax, and why doing *more* math runs 2–4× faster.
- [**Chapter 5: The KV Cache Crisis**](chapters/05_the_kv_cache_crisis.md) — MHA → MQA → GQA → DeepSeek's MLA matrix absorption (>93% KV reduction).
- [**Chapter 6: Time, Distance & the End of Quadratic Attention**](chapters/06_rope_and_hybrid_attention.md) — RoPE clock hands, YaRN, attention sinks, and 3:1 / 7:1 Hybrid Attention stacks.

### Part III: Scale, Sparsity & Thinking Time
- [**Chapter 7: The Sparse Bet (Mixture of Experts)**](chapters/07_mixture_of_experts.md) — Fine-grained + shared experts, auxiliary-loss-free balancing, node-limited routing, and the VRAM trade-off.
- [**Chapter 8: Training at Cluster Scale**](chapters/08_cluster_scale_training.md) — Chinchilla vs. 15T over-training, 16-byte AdamW math, 5D parallelism, DualPipe, and surviving 419 crashes in 54 days.
- [**Chapter 9: The Art of Losing Precision**](chapters/09_quantization_and_precision.md) — Floating-point anatomy, >6.7B activation outliers, DeepSeek-V3's FP8 recipe, and Blackwell MXFP4 / NVFP4.
- [**Chapter 10: From Next-Token Predictor to Reasoner**](chapters/10_post_training_and_reasoning.md) — SFT → RLHF/PPO & DPO → RLVR & critic-free GRPO, DeepSeek-R1-Zero, and test-time compute scaling.

### Part IV: Production Inference Engines
- [**Chapter 11: Virtual Memory for Tokens**](chapters/11_paged_attention_and_batching.md) — Orca continuous batching, vLLM's PagedAttention (<4% KV waste), and SGLang's RadixAttention prefix cache.
- [**Chapter 12: Splitting the Brain**](chapters/12_chunked_prefill_and_disaggregation.md) — Sarathi-Serve chunked prefill, DistServe / Mooncake / vLLM disaggregated pools, and RDMA KV transfer.
- [**Chapter 13: Cheating Serial Time**](chapters/13_speculative_decoding_and_finale.md) — Exact modified rejection sampling, EAGLE-3, native MTP, the high-batch trap, and the Master Stack Cheat Sheet.
