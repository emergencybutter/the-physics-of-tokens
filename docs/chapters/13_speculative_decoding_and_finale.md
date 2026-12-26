# Chapter 13: Cheating Serial Time (Speculative Decoding, MTP & The Co-Designed Stack)

> *"Checking five answers at once costs the same memory bandwidth as writing one."*
> — The single roofline loophole that broke the serial speed limit

*In which we exploit Chapter 1's idle Tensor Cores to legally output 3 to 6 tokens per forward pass with a provably identical probability distribution, watch speculative decoding evolve from clumsy sidecar models to EAGLE-3 and native Multi-Token Prediction, discover when speculation actually makes serving SLOWER, and close the loop on the entire modern LLM stack.*

---

## Breaking the Serial Speed Limit

Stop and look at the stubborn wall that survived every optimization in Chapters 2 through 12.

Suppose you want to serve a single user asking a reasoning model (Chapter 10) to write a 3,000-token proof on one H100 running a 70B FP8 model (70 GB weights, 3.35 TB/s HBM3).

By Chapter 1's hard physics, reading 70 GB across 3.35 TB/s takes at least **20.9 milliseconds**—capping you at **~47.9 tokens/sec** (realistically ~38 tok/s). And because autoregressive generation is **strictly sequential**—you cannot compute token $t+1$ until you have sampled token $t$—it looks mathematically impossible to go faster without throwing more GPUs at the problem or throwing away model quality!

Yet modern serving engines routinely blast past that single-GPU bandwidth ceiling by **2× to 6×**—pushing a 38 tok/s model past **120 to 200 tokens/sec**—while producing output drawn from the **exact, bit-for-bit mathematically identical probability distribution** as the unmodified 70B model!

No approximation. No quality loss. Same exact GPU.

How is that not violating the laws of physics? Because we aren't violating Chapter 1's roofline—we are **robbing the idle 99.7% of the Tensor Cores sitting right inside it!**

---

## The Intern and the Senior Editor (Why Checking 6 Tokens Costs the Same as Writing 1)

Check the roofline arithmetic on our 70B FP8 model on an H100 (`ridge point = 591 FLOPs/byte`):

- Generating **1 token** (`T = 1`) moves **70 GB** of static weights and executes `140 GFLOPs` → arithmetic intensity = **2 FLOPs/byte** → takes **20.9 ms** (99.7% idle Tensor Cores!).
- Now suppose instead of feeding `T = 1` token into the 70B model, you feed **`T = 6` candidate tokens in parallel** (just like a tiny 6-token prefill!).
  - How many weight bytes move across HBM? **Still the exact same 70 GB!** You only read the static weights once!
  - Arithmetic intensity jumps to **12 FLOPs/byte**—which is *still* **49× below** the H100's 591 FLOPs/byte ridge point!
  - Wall-clock latency to run all **6 tokens** through the 70B model in parallel? **Still ~21 milliseconds!**

Read that again: **running the giant 70B model to *verify* 5 guessed future tokens takes virtually the exact same 21 milliseconds as running it to *generate* 1 token!**

Now picture **the Intern and the Senior Editor**.

You have a brilliant, painfully slow **Senior Editor** (the 70B target model: 21 ms per glance) and a blazing-fast, slightly sloppy **Intern** (a tiny drafter: 1 ms per word).

Instead of making the Senior Editor painstakingly write every obvious word (`"def"`, `" binary"`, `"_search"`, `"(arr"`, `", target"`), you let the Intern scribble **5 likely words ahead** in 5 milliseconds total. Then you hand all 5 drafted words to the Senior Editor at once.

In **one single 21 ms glance**, the Senior Editor computes the exact target probability for *every* position simultaneously:
- `"def"` — matches! **Keep.**
- `" binary"` — matches! **Keep.**
- `"_search"` — matches! **Keep.**
- `"(nums"` — wait, the Senior Editor prefers `"(arr"`! **Reject** here, throw away token 5, and immediately write the Senior Editor's correction `"(arr"`!

In **26 milliseconds total** (5 ms drafting + 21 ms one parallel verification), you just produced **4 guaranteed Senior-Editor-grade tokens**—nearly **3.2× faster** than the Senior Editor working alone! And even in the worst case where the Intern guesses completely wrong on word #1, the Senior Editor's parallel pass *still* produces 1 valid token, so you always make forward progress of between **1 and $K + 1$ tokens** per step!

---

## The Math Proof: Modified Rejection Sampling (Zero Distribution Drift!)

Wait—if the Intern proposes tokens greedily (at temperature 0), checking whether `draft_token == argmax(target)` is trivially exact.

What about **random sampling** (temperature > 0)? If you accept the Intern's guesses whenever they look "plausible," won't you subtly bias the output toward the dumb Intern's vocabulary?

In November 2022, **Yaniv Leviathan, Matan Kalman, and Yossi Matias** at Google (*"Fast Inference from Transformers via Speculative Decoding"*, ICML 2023—alongside independent work by Charlie Chen et al. at DeepMind in early 2023) proved a stunningly clean theorem using **Modified Rejection Sampling**:

Let $p(x)$ be the exact probability the Senior Editor (target model) assigns to draft token $x$, and let $q(x)$ be the probability the Intern (draft model) assigned to $x$:

1. **If $p(x) \ge q(x)$:** The Senior Editor likes this token *at least as much* as the Intern did! **Accept $x$ with 100% probability.**
2. **If $p(x) < q(x)$:** The Intern was overconfident! **Accept $x$ only with probability $\frac{p(x)}{q(x)}$.**
3. **If rejected:** Discard $x$ and all later draft tokens, and resample a replacement token from the **adjusted residual distribution**—the exact probability mass the Senior Editor wanted that the Intern *under-sampled*:

$$p_{\text{adjusted}}(y) = \text{normalize}\!\left(\max\!\left(0,\; p(y) - q(y)\right)\right)$$

4. **Bonus token:** If all $K$ draft tokens get accepted, sample one free $(K+1)$-th token straight from the Senior Editor's final position!

```python
# Exact Lossless Speculative Verification (Leviathan et al., 2022)
import numpy as np

def verify_draft_tokens(draft_ids, q_probs, p_probs, rng=np.random.default_rng()):
    """
    draft_ids: list of K proposed token IDs from the fast drafter
    q_probs:   [K, vocab] probabilities from the drafter
    p_probs:   [K+1, vocab] probabilities from ONE parallel pass of the target model
    Returns:   accepted tokens (1 to K+1 tokens), provably distributed as p_probs!
    """
    accepted = []
    for i, tok in enumerate(draft_ids):
        p_t = p_probs[i, tok]
        q_t = q_probs[i, tok]
        # Accept unconditionally if target >= draft; else accept with probability p / q
        if rng.random() < min(1.0, p_t / (q_t + 1e-12)):
            accepted.append(tok)
        else:
            # Resample from normalized max(0, p - q) — cancels out draft bias EXACTLY!
            residual = np.maximum(0.0, p_probs[i] - q_probs[i])
            residual /= residual.sum()
            correction = int(rng.choice(len(residual), p=residual))
            accepted.append(correction)
            return accepted

    # All K tokens accepted! Claim the free (K+1)-th bonus token from target's last position
    bonus = int(rng.choice(p_probs.shape[1], p=p_probs[-1]))
    accepted.append(bonus)
    return accepted
```

Do the two-line probability proof in your head for any token $x$:
- If $p(x) \le q(x)$, you only ever emit $x$ via Step 2 (since $\max(0, p-q) = 0$), with probability $q(x) \cdot \frac{p(x)}{q(x)} = p(x)$!
- If $p(x) > q(x)$, you emit $x$ via Step 1 (prob $q(x)$) *plus* via Step 3's residual (prob $p(x) - q(x)$), summing to $q(x) + (p(x) - q(x)) = p(x)$!

**Exact mathematical equivalence.** Not "99.9% close." Provably identical!

---

## The Four Generations of Drafters (2022 → 2026)

Finding a *good* Intern is an art form: too big and drafting takes too long; too dumb and the Senior Editor rejects every word! Over four years, drafters evolved rapidly from awkward sidecars into native parts of the model architecture:

| Drafter Family | Year | How It Works | Typical Speedup | Trade-Offs |
| :--- | :--- | :--- | :--- | :--- |
| **Standalone Small Draft Model** (e.g., Llama 1B drafting 70B) | 2022–23 | Run a separate tiny model sharing the exact same tokenizer | **2× – 3×** | Must manage two separate models & KV caches; small model doesn't see target's hidden thoughts |
| **Medusa** (Cai et al.) | 2024 | Bolt $K$ tiny parallel FFN heads onto the target's last layer to predict $t+1, t+2, \dots$ | **~2× – 2.5×** | No separate model, but heads guess independently (don't know what earlier heads guessed) |
| **EAGLE / EAGLE-3** (Yuhui Li et al.) | 2024–25 | Lightweight single-layer autoregressive draft head fed by the target's **multi-layer hidden features** + **tree-structured** parallel verification | **3× – 6.5×** | Today's gold-standard drop-in accelerator in vLLM, SGLang, and TensorRT-LLM! |
| **Native Multi-Token Prediction (MTP)** (DeepSeek-V3) | Dec 2024+ | Train lightweight sequential next-token prediction modules *straight into pre-training* | **~1.8× – 2.5×+** | Zero post-hoc training! Improves base model quality *during training* AND acts as a free built-in drafter at inference! |
| **N-gram / Prompt-Lookup Speculation** | 2024–26 | **Zero neural network!** Match the last 3–5 tokens against the prompt or output history and copy the continuation as draft | **2× – 10×** *(on code edits & RAG!)* | Literally zero drafting compute! Insanely fast when editing code or quoting docs; weak on creative writing |

Look at why **EAGLE-3** (March 2025) and **DeepSeek-V3's Native MTP** are so sharp: a standalone 1B draft model has to guess blindly from raw text tokens alone, whereas EAGLE-3 and MTP read the giant target model's rich **internal activation vectors**—so the Intern literally peeks at the Senior Editor's half-formed thoughts before guessing the next 5 words! And with **tree attention**, EAGLE doesn't just draft one linear chain of 5 words—it drafts a small **branching tree** of 30–60 likely continuations and verifies the entire tree in *one* parallel forward pass using a custom tree attention mask!

---

## The Production Catch: When Speculative Decoding Makes You *Slower*!

Before you flip `--speculative-model` on across every server in your fleet, check **Chapter 1's Roofline** one last time—because this failure mode trips up production teams constantly!

Suppose your acceptance rate averages **3.0 tokens accepted** per step when proposing $K = 5$ draft tokens (so you verify $K + 1 = 6$ tokens per user per target forward pass).

- **At Batch Size $B = 1$ (single user, or low load $B = 8$):**
  Total tokens verified in parallel $= 8 \times 6 = 48$ tokens—still way below the H100's ~295-token compute ridge point! Verification is **free** on the memory bus, so you pocket a huge **2.5×–4× latency drop**!
- **At Batch Size $B = 128$ (heavy peak traffic!):**
  Total tokens verified in parallel $= 128 \times 6 = \mathbf{768 \text{ tokens}}$—**way past the 295-token compute ridge point!**
  Now your GPU is **compute-bound**! Running 768 tokens takes roughly **2.6× more compute time** than running 128 tokens—*and half of the 640 drafted tokens get rejected and thrown straight into the trash!* You just burned massive Tensor Core FLOPs verifying rejected guesses, **making both latency and throughput WORSE than turning speculation off!**

**The Production Rule:** Speculative decoding is a **low-to-medium batch latency weapon** (where Tensor Cores have spare FLOPs to burn). Smart serving routers dynamically shrink $K$—or switch speculation off automatically—the moment batch size climbs near the hardware's roofline ridge point!

---

## Back-of-the-Envelope Lab: Speculative Speedup Math

Let's check Leviathan et al.'s exact expected-tokens formula. If each draft token is independently accepted with probability $\alpha$ and we propose $K$ tokens per step, the expected number of tokens produced per verification pass is:

$$\mathbb{E}[\text{tokens per step}] = \frac{1 - \alpha^{K+1}}{1 - \alpha}$$

Suppose a coding workload gives **$\alpha = 0.80$** (the drafter agrees with the 70B target 80% of the time), and we draft **$K = 5$** tokens:
- Expected tokens per verification step: $\frac{1 - 0.80^6}{1 - 0.80} = \frac{1 - 0.262}{0.20} = \mathbf{3.69 \text{ tokens/step}}$!
- Suppose 1 target pass takes **21 ms** (70B FP8 on 1× H100), and drafting 5 tokens with an EAGLE-3 head takes **4 ms** total → total cycle time = **25 ms**.
- **Effective speed:** $\frac{3.69 \text{ tokens}}{0.025 \text{ s}} = \mathbf{147.6 \text{ tok/s}}$ (up from 47.9 tok/s ceiling—a **3.1× lossless speedup** on the exact same single GPU!).
- Now test what happens on high-entropy creative poetry where **$\alpha = 0.30$**: $\frac{1 - 0.30^6}{0.70} = 1.43$ tokens per 25 ms = **57 tok/s**—barely beating baseline (and worse at high batch!). Speculation loves **predictable structure** (code, JSON, math steps, RAG summaries, reasoning boilerplate).

---

## Closing the Loop: One Co-Designed Machine

Step back from the racks and look at what you have built across fourteen chapters.

When we opened Chapter 0, an LLM looked like a mysterious black box turning English into magic. When we opened Chapter 1, we hit one stubborn piece of physics: a 700-watt chip with 989 TFLOPS of arithmetic trapped behind a 3.35 TB/s memory hallway.

Now look at how **every single breakthrough in modern LLM design and implementation** snaps together as one unified assault on that exact roofline:

```mermaid
flowchart TB
    ROOT["THE ROOFLINE LAW (Ch. 1): Speed = min(Peak FLOPs, Intensity x Bandwidth)"]

    ROOT --> D["ATTACK 1: Shrink Bytes Moved per Token"]
    ROOT --> N["ATTACK 2: Boost Useful Work per Byte"]
    ROOT --> M["ATTACK 3: Tame Scale, Memory & Reasoning"]

    D --> D1["Smart Vocabs 128K-256K (Ch. 2): Fewer tokens per text"]
    D --> D2["RMSNorm + Fused Ops (Ch. 3) & FlashAttention SRAM Tiling (Ch. 4)"]
    D --> D3["GQA / MLA / 3:1 Hybrid Attention (Ch. 5-6): Cut KV cache 80-95%"]
    D --> D4["MoE Sparsity (Ch. 7): Wake up only ~5-15% of FFN weights"]
    D --> D5["FP8 & NVFP4 Microscaling (Ch. 9): Cut weight/KV bytes 2x-4x"]

    N --> N1["Continuous Batching + PagedAttention + Radix Cache (Ch. 11): Pack 3x-10x batches"]
    N --> N2["Chunked Prefill & Disaggregated Pools (Ch. 12): Protect TTFT & ITL"]
    N --> N3["Speculative Decoding / EAGLE-3 / MTP (Ch. 13): Verify 5 tokens on 1 weight read"]

    M --> M1["5D Parallelism + DualPipe + Fault Tolerance (Ch. 8): Survive 16K-GPU clusters"]
    M --> M2["RLVR + GRPO (Ch. 10): Trade test-time decode tokens for reasoning"]
```

Next time a brand-new frontier model paper drops on arXiv tomorrow morning—whether it uses a new hybrid linear-attention variant, a 3-bit microscaled Blackwell/Rubin format, a 512-expert MoE router, or a new serving engine—you won't need to memorize buzzwords or guess whether the hype is real.

You will pull out a napkin, check its **active bytes per token**, its **KV cache footprint per token**, its **interconnect hops**, and where its workload lands on the **silicon roofline**—and in five minutes, you will know *exactly* why its engineers built it that way.

---

## Master Cheat Sheet: The Entire Modern LLM On One Napkin

| Layer of the Stack | Core Physical Wall | Modern Solution (2025–2026) | Sticky Mental Model |
| :--- | :--- | :--- | :--- |
| **Lifecycle (Ch. 0)** | Static weights vs. ephemeral state | Weights read-only in HBM; only **KV cache** persists (+128 KB/tok on 8B) | *Assembly Line with a Filing Cabinet* |
| **Hardware (Ch. 1)** | Decode GEMV = 1 FLOP/byte << 295+ ridge | Batching, quantization, & bandwidth-first sizing (`BW / (Weights + KV)`) | *Kitchen with a One-Lane Hallway* |
| **Tokens (Ch. 2)** | Raw bytes explode $N$ 4× ($N^2$ 16×) | Byte-level BPE (`128K–256K` vocab), single-digit regex, weight tying on small models | *Shipping Container Yard* |
| **Block (Ch. 3)** | Deep Post-Norm blowups & HBM norm trips | Pre-Norm + fused **RMSNorm** + **SwiGLU** (`~8/3 d`) + **QK-Norm** | *The Residual Highway* |
| **Attention IO (Ch. 4)** | $N \times N$ score matrix bouncing to HBM | **FlashAttention-1/2/3/4**: SRAM tiling + Online Softmax + recomputation | *Cooking on the Cutting Board* |
| **KV Size (Ch. 5)** | KV cache outweighs weights at 128K+ | **GQA** (8 KV heads) & DeepSeek **MLA** (low-rank latent + matrix absorption, >93% cut) | *The Folding Blueprint* |
| **Long Context (Ch. 6)** | $O(N^2)$ prefill & unseen position angles | **RoPE** + **YaRN** + **Hybrid Attention** (3:1 / 7:1 Gated DeltaNet/Mamba-2 + Softmax) | *Clock-Hand Wheel + Sticky Note & Filing Cabinet* |
| **Sparsity (Ch. 7)** | Dense FFN uses 80% of weights on `"the"` | Fine-grained + shared **MoE** + **bias-only balancing** + node-limited routing | *The Hospital Triage Desk* |
| **Training (Ch. 8)** | 16 B/param AdamW + crashes every 3 hrs | Inference-optimal over-training + **5D Parallelism** (`TP` in NVLink, `PP/DP/EP` in IB) + DualPipe | *Bucket Brigade Across Four Speed Zones* |
| **Precision (Ch. 9)** | Emergent >6.7B activation outliers | **BF16** → fine-grained **FP8** (`1×128` + FP32 accum) → **MXFP4 / NVFP4** (16–32 elem blocks) | *The Shared Yardstick* |
| **Reasoning (Ch. 10)** | Fuzzy human RLHF & 4-model PPO RAM | **RLVR + GRPO** (no critic, verifiable graders) → test-time compute scaling & distillation | *Flight Simulator vs. Grading Rubric* |
| **Memory Mgr (Ch. 11)** | 60–80% KV waste & static-batch bubbles | **Continuous Batching** + **PagedAttention** (<4% waste) + **RadixAttention** prefix cache | *Hotel with Non-Contiguous Rooms* |
| **Serving Fleet (Ch. 12)** | Long prefills freezing decode streams | **Chunked Prefill** (single node) & **Disaggregated P/D Pools** + RDMA KV transfer | *Express Checkout vs. Bulk Freight Dock* |
| **Serial Time (Ch. 13)** | 1 token per full weight sweep at low $B$ | **Speculative Decoding** (exact rejection sampling, **EAGLE-3**, **MTP**, n-gram lookup) | *The Intern and the Senior Editor* |

---

*The machines will keep getting bigger, the bits will keep getting smaller, and the papers will keep inventing shinier acronyms. Keep your eye on the bytes moving down the hallway, and you will never get lost.*
