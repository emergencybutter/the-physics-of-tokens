# Chapter 5: The KV Cache Crisis (MHA → MQA → GQA → MLA)

> *"Memory bandwidth, not arithmetic, limits incremental Transformer decoding—and the keys and values are eating the bus alive."*
> — The quiet panic inside every inference team circa 2023

*In which a model's short-term conversation notes silently outweigh the model itself, a forgotten 2019 Google paper saves the industry, and DeepSeek pulls off a linear-algebra magic trick that shrinks the KV cache by over 93%.*

---

## When One Conversation Weighs More Than a 70B Model

FlashAttention (Chapter 4) just saved you from blowing up GPU RAM during prefill. Take a breath—and now walk over to the **decode** loop.

Suppose you take a classic **70-billion-parameter** model built with original 2017 **Multi-Head Attention (MHA)** (`80` layers, `64` attention heads, `head_dim = 128`, $d_{\text{model}} = 8{,}192$) in BF16 (2 bytes/number).

Now a single user pastes an entire software repository into the prompt: **128,000 tokens**.

How big is that **one user's** filing cabinet of saved Key and Value notes (the **KV cache**) in GPU RAM? Let's multiply it out:

$$\text{KV bytes per token} = 2\;(\text{K \& V}) \times 80\text{ layers} \times 64\text{ heads} \times 128\text{ dims} \times 2\text{ bytes} = \mathbf{2.62 \text{ MB per token}}$$

Multiply by 128,000 tokens:

$$128{,}000 \times 2.62 \text{ MB} = \mathbf{335.5 \text{ gigabytes}}$$

Stop and let that number sink in.

The entire 70-billion-parameter model itself—every scrap of knowledge trained on trillions of tokens—weighs **140 GB** in BF16. Yet the temporary short-term notes for **one single 128K-token chat** weigh **335.5 GB**—more than **twice the size of the model**, swallowing **four full 80 GB H100 GPUs** just to hold one user's conversation history!

Try to batch 32 concurrent users (remember Chapter 1: you *need* large batches to climb the roofline and make GPU economics work!) and you would need **10.7 terabytes** of HBM—an entire datacenter pod of 135 H100s just for KV caches.

And capacity isn't even the only disaster. Remember Chapter 0: during decode, generating **one** new token for that user forces the GPU to read **not just the 140 GB of static weights, but all 335.5 GB of that user's KV cache** out of HBM too! Even worse, while static weights are shared across all $B$ users in a batch, **every user has their own private KV cache**. Batching *does not share* KV cache reads. Once KV cache reads grow larger than weight reads, batching stops helping you climb the roofline at all—every extra user adds a full brand-new bandwidth tax!

This is **the KV Cache Crisis**. Solving it produced one of the cleanest four-step architectural progressions in modern ML: **MHA → MQA → GQA → MLA**.

---

## Step 1 & Step 2: Why Were We Filing 64 Copies in the First Place? (MHA → MQA → GQA)

First, a quick physical check on what **attention heads** actually are (remember our first-contact rule!).

In Chapter 0, we showed one Query vector matching one Key vector to blend one Value vector. In a real Transformer, instead of running one giant 8,192-wide search, each layer slices that 8,192-wide vector into **64 parallel mini-searches** of width `128` each (`64 × 128 = 8,192`), called **heads**. Head #1 might track pronouns (*"who does `it` refer to?"*); Head #2 might track closing parentheses in Python; Head #3 might link adjectives to nouns. All 64 heads run in parallel and stitch their 64 tiny 128-wide answers back into an 8,192-wide row.

In classic **Multi-Head Attention (MHA)**, every single one of those 64 Query heads has its **own private Key head and its own private Value head**. That means every token files **64 separate Keys and 64 separate Values** into HBM at every layer!

In November 2019—years before ChatGPT existed—**Noam Shazeer** (yes, the same engineer behind SwiGLU in Chapter 3!) wrote a short, prophetic paper titled *"Fast Transformer Decoding: One Write-Head Is All You Need."*

Shazeer looked at the decode bandwidth bottleneck and asked a wonderfully blunt question: **do all 64 Query heads really need 64 separate Key/Value drawers, or can all 64 Query heads share ONE single Key head and ONE single Value head?**

That is **Multi-Query Attention (MQA)**:
- Keep all **64 Query heads** (so the model still asks 64 different questions per layer!).
- Shrink Keys and Values down to **1 shared Key head and 1 shared Value head** (`num_key_value_heads = 1`).
- **Result:** KV cache size and KV bandwidth plummet by **64×**! Our catastrophic **335.5 GB** KV cache drops overnight to **5.24 GB**!

For three years, almost nobody used MQA—because people were focused on training perplexity, not inference bills, and MQA came with two nagging side effects:
1. **Slight quality degradation & training instability** on some models (forcing 64 diverse Query heads to share one single 128-dim Key/Value bottleneck was a little *too* cramped).
2. **Multi-GPU Tensor Parallelism awkwardness:** If you split a 70B model across 8 GPUs (`TP=8`), each GPU holds 8 Query heads—but with only 1 KV head, you have to awkwardly **duplicate** that 1 KV head across all 8 GPUs anyway!

Then in May 2023, **Joshua Ainslie and colleagues at Google** published the Goldilocks compromise that instantly conquered the entire industry: **Grouped-Query Attention (GQA)** (*"GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints"*).

Instead of 64 KV heads (MHA) or 1 KV head (MQA), divide the 64 Query heads into **$G$ groups**—typically **$G = 8$**—where each group of 8 Query heads shares **1 Key head and 1 Value head**.

```text
  MHA (64 Q, 64 KV)         GQA (64 Q, 8 KV)          MQA (64 Q, 1 KV)
  Q1 Q2 ... Q64             [Q1..Q8] ... [Q57..Q64]   [Q1 Q2 ... Q64]
   │  │      │                  │             │               │
   ▼  ▼      ▼                  ▼             ▼               ▼
  K1 K2 ... K64                K1    ...     K8              K1
  V1 V2 ... V64                V1    ...     V8              V1
  (335.5 GB @ 128K)         (41.9 GB @ 128K: 8x cut)   (5.2 GB @ 128K: 64x cut)
```

Look why **GQA with 8 KV heads** (used by **Llama 3 8B/70B/405B**, **Mistral**, **Qwen2.5/Qwen3**, and **Gemma**) was an instant engineering slam dunk:
- **Quality:** Virtually indistinguishable from full 64-head MHA! (Ainslie et al. even showed you could convert an already-trained MHA checkpoint to GQA by averaging the KV heads in each group and "uptraining" for just **5%** of original pre-training compute.)
- **Hardware symmetry:** With `num_key_value_heads = 8`, sharding across an 8-GPU NVLink node (`TP=8`) puts **exactly 1 KV head on each GPU**—zero wasted duplication!
- **Memory savings:** Cuts a 70B model's KV cache by **8×** (from 2.62 MB/token down to **327 KB/token**, or **41.9 GB** at 128K context).

> [!NOTE]
> **Historical Detour — Three Years Ahead of the Bill**
>
> When Noam Shazeer posted his MQA paper on arXiv in November 2019, GPT-2 had just come out with a tiny 1,024-token context window and 1.5 billion parameters. Nobody was paying cloud bills to serve 128K-token contexts to 100 million users. MQA sat quietly in the literature until Google's PaLM (2022) and Pope et al.'s inference paper (Chapter 1) proved that KV bandwidth was strangling large-model serving. By 2024, it became virtually impossible to find a new frontier open-weights model still using classic MHA.

---

## Step 3: The Folding Blueprint (DeepSeek's Multi-head Latent Attention)

GQA was a huge relief—8× smaller KV cache!—but look back at that number: **41.9 GB** for *one* 128K-token user on Llama 3 70B. If you want to serve 32 long-context users on one node, 41.9 GB × 32 is *still* **1.34 terabytes** of KV cache.

Can you compress the KV cache *even smaller than GQA*—almost down to MQA size—**without** sacrificing full multi-head expressiveness?

In May 2024, **DeepSeek-AI** unveiled **DeepSeek-V2** (and scaled it up in December 2024's **DeepSeek-V3**, 671B parameters) with an architectural masterpiece called **Multi-head Latent Attention (MLA)**. Compared to their earlier dense 67B model, MLA slashed KV cache memory by **93.3%** and boosted maximum generation throughput **5.76×**—while *outperforming* standard MHA on benchmarks!

How does MLA pull off what looks like a free lunch? Picture **the Folding Blueprint**.

In standard MHA or GQA, every layer takes a token's hidden row $h_t$ (width `7,168` in DeepSeek-V3) and immediately expands it into full-size Keys and Values for every head, then files all of those bulky Keys and Values in the KV cache drawer—like printing 128 full-size architectural posters for every single word spoken and stuffing them into a filing cabinet.

MLA refuses to store the posters. Instead, it does **low-rank joint compression**:

1. **Compress into one pocket-sized blueprint ($c_t^{KV}$):** Multiply the token's row $h_t$ by a single down-projection matrix $W^{DKV}$ to squeeze *all* of its Key and Value information into **one tiny shared latent vector** $c_t^{KV}$ of width **`512`** (`kv_lora_rank = 512` in DeepSeek-V3!).
2. **Cache ONLY that 512-number blueprint!** Instead of filing `128` Key heads + `128` Value heads (`32,768` numbers!), you file **one 512-number vector** per token per layer!
3. **Wait—when a future decode token arrives, don't you have to decompress $c_t^{KV}$ back into full Keys ($K_t = c_t^{KV} W^{UK}$) and Values ($V_t = c_t^{KV} W^{UV}$) for all 128 heads, burning huge compute and memory?**

Here is the linear-algebra trick that makes every systems engineer grin ear to ear: **Matrix Absorption**.

Look at the dot product between a new Query $q_t$ and a cached past Key $k_j = c_j^{KV} W^{UK}$:

$$q_t \cdot k_j^T = q_t \left(c_j^{KV} W^{UK}\right)^T = q_t \left(W^{UK}\right)^T \left(c_j^{KV}\right)^T = \underbrace{\left(q_t (W^{UK})^T\right)}_{\tilde{q}_t \text{ (absorb into Query!)}} \cdot \left(c_j^{KV}\right)^T$$

Because matrix multiplication is **associative**, you *never* decompress the 100,000 cached blueprints $c_j^{KV}$! Instead, you fold ("absorb") the decompression matrix $(W^{UK})^T$ directly onto the **single current Query** $q_t$ (or pre-multiply $W^{UQ} (W^{UK})^T$ offline!), and take the dot product straight against the tiny compressed 512-number blueprints sitting in HBM!

And the exact same absorption trick works on the **Value** side: you blend the tiny 512-number blueprints $c_j^{KV}$ directly using the attention weights, and only multiply by $W^{UV}$ *once* at the end (folded straight into the output projection $W^O$)!

*(One subtle snag: Rotary Position Embeddings—RoPE, Chapter 6—insert a position-dependent rotation matrix right between $q_t$ and $k_j$, which would break associativity and block matrix absorption! DeepSeek's fix was surgical: **Decoupled RoPE**—keep the main 512-dim compressed blueprint rotation-free so matrix absorption stays 100% legal, and append one tiny shared **64-dim** rotated positional key $k_t^R$ alongside it! Total cached per token per layer in DeepSeek-V3: **$512 + 64 = 576$ numbers**, or just **1,152 bytes in BF16**!)*

```python
# Why MLA's Matrix Absorption never materializes expanded Keys during decode
# Suppose: d_latent = 512, num_heads = 128, d_head = 128, seq_len = 100_000

# NAIVE (bad): decompress 100,000 cached latents -> [100_000, 128, 128] = 3.2 GB per layer!
# K_full = C_kv @ W_UK                  # Huge memory & compute explosion!
# scores = q @ K_full.T

# MLA ABSORBED (genius): absorb W_UK into the SINGLE query vector q [1, 128, 128]
# q_absorbed = q @ W_UK.T               # Tiny! Only 1 token, not 100,000! -> [1, 128, 512]
# scores = q_absorbed @ C_kv.T          # Reads ONLY the compact 512-wide latent cache!
```

Compare what lives in HBM for a single 128K-token conversation on DeepSeek-V3 (**671B parameters**, 61 layers, 128 full attention heads!) versus classic MHA and Llama 3 70B's GQA:

| Attention Architecture | Example Model | Cached Numbers / Token / Layer | Total KV Cache / Token (BF16) | 128K Context KV Cache (1 User, BF16) | Relative vs. 70B MHA |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **MHA** (64 heads, 80L) | Classic 70B baseline | $2 \times 64 \times 128 = 16{,}384$ | **2.62 MB** | **335.5 GB** | 1.0× (baseline) |
| **GQA-8** (8 KV heads, 80L) | Llama 3 70B | $2 \times 8 \times 128 = 2{,}048$ | **327.7 KB** | **41.9 GB** | **8× smaller** |
| **MLA** (`512 + 64`, 61L) | DeepSeek-V3 (671B, 128 heads!) | $512 + 64 = 576$ | **70.3 KB** | **9.0 GB** | **37× smaller!** |
| **MQA** (1 KV head, 80L) | Theoretical 70B MQA | $2 \times 1 \times 128 = 256$ | **41.0 KB** | **5.2 GB** | 64× smaller |

Stare at that DeepSeek-V3 row. A **671-billion-parameter** model with **128 full attention heads** takes only **9.0 GB** of KV cache in BF16 for a 128,000-token conversation (**4.5 GB** in FP8!)—nearly **5× smaller** than Llama 3 70B's GQA cache, despite being nearly **10× larger** in total parameters!

*(And in 2025–2026, DeepSeek pushed even further with DeepSeek-V3.2's **DeepSeek Sparse Attention (DSA)** on top of MLA—using a lightweight "lightning indexer" to pick only the top 2,048 most relevant past tokens per query so even million-token contexts stay blazing fast!)*

---

## Back-of-the-Envelope Lab: Sizing Max Concurrent Users on One H100

Let's apply Chapter 5's KV formula to a real production sizing question.

**Setup:** You have **1× NVIDIA H100 SXM5 (80 GB HBM3)** running **Llama 3 8B** in BF16:
- Static weights: **16.06 GB**
- CUDA runtime, activations & fragmentation overhead: **~4 GB**
- **Available HBM for KV caches:** $80 - 16 - 4 = \mathbf{60 \text{ GB}}$.

Recall Llama 3 8B's verified KV footprint (`32` layers, `8` KV heads, `head_dim = 128`, BF16):
$$\text{KV per token} = 2 \times 32 \times 8 \times 128 \times 2 \text{ bytes} = \mathbf{131{,}072 \text{ bytes} = 128 \text{ KB/token}}$$

### Question 1: Every user has a 16,384-token conversation (e.g., code file + multi-turn chat). How many concurrent users fit on one H100?
- KV cache per user: $16{,}384 \times 128 \text{ KB} = \mathbf{2.0 \text{ GB}}$.
- Max concurrent users: $\frac{60 \text{ GB}}{2.0 \text{ GB/user}} = \mathbf{30 \text{ users}}$!

### Question 2: Wait—what happens to decode latency when all 30 users decode at once?
Let's check **Chapter 1's Bandwidth Wall** with the KV cache finally added in!
- Static weights read once per step (shared across all 30 users): **16.06 GB**.
- KV caches read once per step (private—NOT shared!): $30 \text{ users} \times 2.0 \text{ GB} = \mathbf{60.0 \text{ GB}}$!
- **Total HBM traffic per step:** $16.06 + 60.0 = \mathbf{76.06 \text{ GB}}$!
- At 3.35 TB/s, one decode step jumps from **4.8 ms** (weights alone) to **22.7 ms** (~44 tok/s per user, or ~1,320 tok/s aggregate)—nearly **5× slower per user** because **79% of the memory bus is now hauling KV caches instead of weights!**

### Question 3: Try This Yourself — What if this model had been built with classic 32-head MHA instead of 8-head GQA?
- KV cache per token jumps 4× to **512 KB/token** → **8.0 GB per 16K user**.
- Max concurrent users on your 80 GB H100 collapses from 30 down to **7 users**! That single `num_key_value_heads = 8` knob literally **quadrupled** the number of paying users you can fit on a \$30,000 GPU.

---

## On One Napkin: Chapter 5 Cheat Sheet

- **The Core Formula (BF16 = 2 bytes, FP8 = 1 byte):**
  $$\text{KV Cache Bytes} = 2 \times L_{\text{layers}} \times H_{\text{kv}} \times d_{\text{head}} \times N_{\text{tokens}} \times B_{\text{bytes}}$$
- **Why KV Cache Breaks Batching:** Static weights are shared across all $B$ users in a batch, but KV caches are *private per user*. At long context, KV reads dwarf weight reads and slam you right back onto the memory-bandwidth wall.
- **The Evolution:**
  - **MHA ($H_{\text{kv}} = H_q$):** Full quality, catastrophic VRAM explosion at long context.
  - **MQA ($H_{\text{kv}} = 1$):** Massive 64× compression, slight quality/TP awkwardness.
  - **GQA ($H_{\text{kv}} = 8$):** The universal 2023–2026 dense-model standard—8× smaller KV cache, full MHA quality, clean `TP=8` symmetry.
  - **MLA (DeepSeek-V2/V3 — *The Folding Blueprint*):** Compresses K and V jointly into one compact latent vector (`512` dims + `64` decoupled RoPE dims) and uses **matrix absorption** ($(q W_{UK}^T) c_{KV}$) so you never decompress the cache during decode—cutting KV size by **>93%** while keeping full multi-head expressiveness.

---

*Even with FlashAttention and MLA, every full-attention layer still faces two stubborn walls: first, how does a matrix multiply even know which word came first across a million tokens? And second, why are 2025–2026 frontier models starting to rip full softmax attention out of three out of every four layers altogether? Turn to Chapter 6.*
