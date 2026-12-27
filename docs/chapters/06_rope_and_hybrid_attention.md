# Chapter 6: Time, Distance, and the End of Quadratic Attention (RoPE, Context Extension & Hybrids)

> *"Attention is a bag of words with amnesia—unless you spin the vectors like clock hands."*
> — How modern transformers tell `"dog bites man"` from `"man bites dog"`

*In which we discover that a raw Transformer cannot tell word order at all, watch how rotating pairs of numbers solves relative distance across 128,000 tokens, uncover the bizarre "attention sink" dump valve hiding at token 0, and see why 2025–2026 architectures are replacing three out of four attention layers with fixed-size recurrences.*

---

## The Permutation-Blind Machine

Delete positional encodings from a Transformer and hand it two sentences:

1. `"The engineer fixed the bug before the outage."`
2. `"The outage fixed the engineer before the bug."`

Look at the math of self-attention ($Q K^T V$) and the feed-forward network (`X @ W`). Every single operation treats the input tokens as an **unordered set** (modulo the causal mask). Without positional information injected somewhere, `"dog"` attending to `"man"` produces the exact same dot product whether `"dog"` is 1 word away or 100,000 words away.

In 2017, Vaswani et al. patched this by **adding** fixed sine-and-cosine waves directly onto the token embeddings at Layer 0 (**absolute positional encodings**). Later models like GPT-2 learned a fixed lookup table of position vectors `[0..1023]`.

Both broke horribly the moment you tried to stretch context length:
- Learned position tables literally **crash** at token `1,025`—there is no row `1024` in the table!
- Additive encodings mix position straight into the token's semantic vector at Layer 0, making it hard for attention at Layer 40 to cleanly measure *"how many tokens apart are $Q_m$ and $K_n$?"*

What you actually want is **relative position**: the attention score between `"France"` at position $m$ and `"is"` at position $n$ should depend cleanly on their **distance $(m - n)$**, regardless of whether that sentence appeared on page 1 or page 300.

---

## The Clock-Hand Phase Wheel (How RoPE Works)

In April 2021, independent researcher **Jianlin Su** and colleagues published **RoFormer**—introducing **Rotary Position Embeddings (RoPE)**. Within two years, RoPE wiped out virtually every other positional encoding scheme in open-weights LLMs (Llama, Qwen, Mistral, Gemma, DeepSeek).

Its geometry is so crisp you can picture it on a wristwatch: **the Clock-Hand Phase Wheel**.

Take a 128-dimensional Query head (or Key head) for a token sitting at position $m$ in the sequence. Group its 128 numbers into **64 two-dimensional pairs**: $(x_0, x_1), (x_2, x_3), \dots, (x_{126}, x_{127})$.

Picture each 2D pair as a little **clock hand** pointing on a 2D dial. To stamp token $m$'s position onto its Query and Key vectors (note: **never** onto Values!), you simply **rotate** each of the 64 clock hands by an angle proportional to position $m$:

$$\theta_i(m) = m \cdot \omega_i, \qquad \text{where } \omega_i = \text{base}^{-2i/d}$$

*(Historically `base = 10,000`; modern long-context models like Llama 3 crank `base` up to `500,000` or `1,000,000`!)*

Look at what those 64 clock hands are doing:
- **Pair 0 (the second hand, high frequency):** Spins super fast—rotating roughly 1 radian (~57°) per single token step! It measures **fine-grained local syntax** (*"was that adjective 1 word ago or 2 words ago?"*).
- **Pair 32 (the minute hand, medium frequency):** Turns slowly over dozens or hundreds of tokens, tracking paragraph structure.
- **Pair 63 (the hour hand, ultra-low frequency):** Barely budges per token—completing a single full revolution only after tens or hundreds of thousands of tokens! It tracks **long-range document position**.

Now watch the geometric magic happen when Query $q_m$ (rotated by angle $m\omega$) takes a dot product against Key $k_n$ (rotated by angle $n\omega$).

The dot product of two 2D vectors depends *only* on their lengths and the **angle between them**! Rotate vector $q$ by $m\omega$ and vector $k$ by $n\omega$, and the angle between them is simply **$(m - n)\omega$**!

```text
  Position m = 5 (angle 5ω)      Position n = 2 (angle 2ω)
         ╱ q_5                          ╱ k_2
        ╱                              ╱
  ─────●───────                  ─────●───────
  
  Dot product (q_5 · k_2) depends ONLY on the angle difference: (5 - 2)ω = 3ω!
  Whether the pair sits at tokens (2, 5) or (99,992, 99,995), the relative angle is IDENTICAL.
```

Absolute position disappears completely from the dot product—leaving pure relative distance $(m - n)$, with **zero extra parameters** and **zero extra KV cache bytes**!

```python
# Core RoPE rotation on a Query or Key tensor of shape [seq_len, head_dim]
import numpy as np

def apply_rope(x: np.ndarray, base: float = 500_000.0) -> np.ndarray:
    seq_len, d = x.shape
    half = d // 2
    # Geometric frequencies: fast local clocks -> slow long-range clocks
    freqs = 1.0 / (base ** (np.arange(0, d, 2) / d))           # [d/2]
    angles = np.outer(np.arange(seq_len), freqs)              # [seq_len, d/2]
    cos, sin = np.cos(angles), np.sin(angles)

    x_even, x_odd = x[:, 0::2], x[:, 1::2]
    out = np.empty_like(x)
    out[:, 0::2] = x_even * cos - x_odd * sin                 # 2D rotation!
    out[:, 1::2] = x_even * sin + x_odd * cos
    return out
```

---

## Extending Context from 4K to 128K (Why Naive Stretching Fails & How YaRN Fixes It)

If RoPE works cleanly for any integer $m$, why does a model trained on 4,096-token documents suddenly output word salad at token `4,097`?

Look at the slow hour hands. During 4K training, Pair 63 only ever rotated through a tiny arc of its dial (say, 0° to 15°). Feed the model token `50,000`, and that slow hand suddenly points at 180°—a region of phase space the network weights have **never seen once during training**.

The obvious first hack (**Position Interpolation**, Chen et al., 2023) slowed *every* clock hand down uniformly by the stretch factor (e.g., divide every position by 32 to cram 128K into the trained 4K range). That stopped the crash—but it wrecked local precision! Slowing the **fast second hand** down by 32× blurred adjacent words together, so the model struggled to tell whether token $n$ was 1 word away or 3 words away.

In August 2023, **Bowen Peng and colleagues** introduced **YaRN** (*"Yet another RoPE extensioN method"*), building on NTK-aware scaling. YaRN treats the 64 clock hands differently by wavelength:
- **Fast hands (high frequency, local syntax):** Leave them **untouched**! They already spun through full 360° circles dozens of times during 4K training, so they generalize naturally and keep local word order razor-sharp.
- **Slow hands (low frequency, document-scale):** **Interpolate** them smoothly so they stay inside their trained angular range.
- **Medium hands:** Blend smoothly between the two via a linear ramp—plus apply a tiny attention temperature correction factor ($\sqrt{1/t}$) to keep softmax sharpness stable at longer lengths.

With YaRN (and high base frequencies like `500,000`–`10,000,000`), labs like Llama 3 and DeepSeek-V3 pre-train cheaply at short context (4K–8K, where attention FLOPs are tiny) and then run a short, inexpensive **long-context extension stage** (just ~4% of DeepSeek-V3's GPU budget!) to scale cleanly to **128K+ tokens**.

> [!NOTE]
> **Historical Detour — The Strange Case of the "Attention Sink"**
>
> In September 2023, MIT researchers Guangxuan Xiao and colleagues (*"Efficient Streaming Language Models with Attention Sinks"*, ICLR 2024) tried running an LLM forever with a simple sliding window—keeping only the most recent 4,096 tokens in the KV cache and evicting old ones. The instant token `0` (the very first token of the document!) got evicted from the cache, perplexity exploded into complete gibberish—even though token `0` was usually just a meaningless `<BOS>` marker or `"The"`!
>
> Why? **Softmax is forced to sum to 1.0.** Whenever an attention head decides *"nothing in this sentence is relevant to me right now,"* it still *has* to dump 100% of its probability weight somewhere. Because token `0` is visible to every single future token under causal masking, models spontaneously learn to use the first 1–4 tokens as a **mathematical garbage bin (attention sink)**—parking huge chunks of unwanted attention mass on token `0`! Keep just the **4 initial sink tokens** pinned alongside a sliding window (*StreamingLLM*), and models stayed coherent across **4 million tokens**. (Some 2025 models like GPT-OSS even added an explicit learned "sink" scalar to softmax so heads no longer have to abuse token `0`!)

---

## The End of Pure Quadratic Attention: Modern Hybrid Architectures

Now step back and look at the remaining physics wall of long context.

Even with FlashAttention (Chapter 4), MLA (Chapter 5), and YaRN, **full softmax attention** still has two unavoidable scaling laws:
1. **Prefill compute scales quadratically: $O(N^2)$.** At 4K tokens, attention FLOPs are a minor footnote next to the FFN. At **1,000,000 tokens**, $N^2$ attention completely swamps the entire model—taking minutes just to prefill one prompt.
2. **KV cache memory scales linearly: $O(N)$.** Even at DeepSeek-V3's ultra-slim 70 KB/token, a 1-million-token prompt still eats **70 GB** of KV cache for a single user.

Meanwhile, a completely different family of sequence models—**State Space Models (SSMs)** like **Mamba / Mamba-2** (Gu & Dao, 2023–2024) and **Linear Attention** variants like **Gated DeltaNet** and **Lightning Attention**—solved both walls at once!

How? Instead of keeping an ever-growing filing cabinet of every past Key and Value ($O(N)$ memory), a linear-attention or state-space layer maintains **one fixed-size recurrent state matrix $S_t$** (say, $128 \times 128$ per head)—a constant **$O(1)$** memory footprint whether the prompt is 100 tokens long or **10 million tokens long**, and **$O(N)$** linear compute during prefill!

Wait—if Mamba-2 and Gated DeltaNet are $O(N)$ compute and $O(1)$ memory, why didn't they kill the Transformer overnight?

Because of **compression loss**. Try asking a pure fixed-state model to read a 200-page log file and quote the exact 16-digit UUID buried on page 73 (*needle-in-a-haystack* or exact **in-context copying**). You cannot losslessly cram 1,000,000 tokens of arbitrary random facts into a fixed-size matrix! Softmax attention wins exact recall because its KV cache literally *keeps a lossless copy of every token* so a Query can retrieve it directly.

By 2024–2026, the industry arrived at the pragmatic synthesis: **don't choose between them—interleave them in a Hybrid Architecture!**

Picture **the Sticky Note and the Filing Cabinet**:
- **Most layers (75% to 87.5% of the stack)** use a fast, fixed-size recurrent module (**Gated DeltaNet**, **Mamba-2**, or **Lightning Attention**). They maintain a crisp running summary on a fixed-size **sticky note**—handling grammar, local flow, and smooth reasoning in $O(1)$ memory and $O(N)$ compute.
- **Every 4th or 8th layer** keeps a true **full softmax attention** layer (often paired with GQA or MLA). Those periodic "anchor" layers still maintain a lossless **filing cabinet** (KV cache) so the model can reach straight back 500,000 tokens and pull out an exact UUID or function name!

```mermaid
flowchart TB
    IN["Input Activations X"] --> B1["Layer 1: Recurrent / Linear (Gated DeltaNet or Mamba-2) — O(1) State"]
    B1 --> B2["Layer 2: Recurrent / Linear — O(1) State"]
    B2 --> B3["Layer 3: Recurrent / Linear — O(1) State"]
    B3 --> B4["Layer 4: FULL SOFTMAX ATTENTION (Anchor Layer) — Exact KV Lookup!"]
    B4 --> DOT["... Repeat 3:1 (or 7:1) Pattern Across Stack ..."]
    DOT --> OUT["Output Activations -> lm_head"]
```

Look at how real 2024–2026 production models adopted this exact pattern:

| Hybrid Model | Year | Recurrent / Linear Block | Full-Attention Anchor Ratio | Key Long-Context Payoff |
| :--- | :--- | :--- | :--- | :--- |
| **Jamba** (AI21) | 2024 | Mamba (SSM) | **7 : 1** (1 Transformer layer per 8) | ~8× smaller KV cache vs. pure Transformer |
| **MiniMax-01** | Jan 2025 | Lightning Attention (IO-aware linear attention) | **7 : 1** (1 softmax layer per 8) | Scaled to **4 million tokens** in production |
| **Nemotron-H** (NVIDIA) | 2025 | Mamba-2 | Majority Mamba-2 + sparse self-attention | High throughput on long-context inference |
| **Qwen3-Next** | 2025–26 | Gated DeltaNet (delta-rule linear recurrence) | **3 : 1** (3 Gated DeltaNet : 1 Gated Attention) | **4× smaller KV cache**, massive long-context prefill & decode speedup with full recall |

Notice what Sebastian Raschka pointed out when comparing the 2026 architecture landscape: *"The layer ratio is more informative than the label 'hybrid attention' alone."* Drop full attention from 100% of layers to **25% of layers (3:1)** and you immediately slash both your KV cache footprint and your quadratic prefill cost by **4×**—with virtually zero loss on needle-in-a-haystack benchmarks! Drop it to **12.5% (7:1)** and you slash them by **8×**.

---

## Back-of-the-Envelope Lab: Pure Transformer vs. 3:1 Hybrid at 256K Context

Let's compare two 64-layer models (`8` KV heads, `head_dim = 128`, BF16) serving a **256,000-token** prompt:

1. **Pure Softmax Transformer (64 full-attention layers):**
   - KV cache per token: $2 \times 64 \times 8 \times 128 \times 2 = \mathbf{262.1 \text{ KB/token}}$.
   - At 256K tokens: $256{,}000 \times 262.1 \text{ KB} = \mathbf{67.1 \text{ GB}}$ for *one* user (nearly an entire 80 GB H100 gone!).
2. **3:1 Hybrid (48 Gated DeltaNet layers + 16 full-attention layers):**
   - Full-attention KV cache (16 layers): $16 / 64 \times 67.1 \text{ GB} = \mathbf{16.8 \text{ GB}}$.
   - Recurrent state across the 48 Gated DeltaNet layers (e.g., fixed `32` heads × `128 × 128` matrix × 2 bytes = `1 MB/layer` × 48 layers): **48 MB total**—constant whether the user typed 10 tokens or 10 million tokens!
   - **Total memory at 256K:** **16.85 GB** (**4× less memory** and **4× faster decode KV bandwidth**, while keeping 16 full-attention layers for exact retrieval!).

---

## On One Napkin: Chapter 6 Cheat Sheet

- **RoPE (*The Clock-Hand Phase Wheel*):** Rotates 2D pairs of Query and Key coordinates at geometric frequencies (fast local clocks → slow document clocks). Dot products depend *only* on relative distance $(m - n)$ with zero extra KV bytes.
- **Context Extension (YaRN):** Leave fast local clock hands untouched so syntax stays crisp; stretch slow long-range clock hands so unseen angles stay inside the trained distribution.
- **Attention Sinks:** Because softmax must sum to 1.0, models dump unused attention weight onto token `0`. Never blindly evict the first few tokens in a sliding window!
- **Hybrid Attention (*The Sticky Note and the Filing Cabinet*):** Pure softmax attention hits $O(N^2)$ prefill and $O(N)$ KV cache walls; pure fixed-state recurrences (Mamba-2, Gated DeltaNet) struggle with exact copy/recall. Interleaving them (3:1 in Qwen3-Next; 7:1 in Jamba & MiniMax-01) captures linear speed and tiny KV caches *without* losing needle-in-a-haystack recall.

---

*We have tamed attention in Part II—tiling it into SRAM, shrinking its KV cache by 93%, and replacing three out of four full-attention layers with fixed-size recurrences. Now we enter Part III: **Scale, Sparsity, and Thinking Time**. Recall our Chapter 3 discovery: ~80% of a dense model's weights sit inside the Feed-Forward Network. What if, for every word you generate, you could leave 94.5% of those weights asleep? Welcome to Chapter 7: The Sparse Bet.*
