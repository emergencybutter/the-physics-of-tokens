# Chapter 4: Attention Meets SRAM (The FlashAttention Revolution)

> *"Doing more arithmetic to run faster sounds like a contradiction—until you remember how far away the memory is."*
> — The unspoken law of modern GPU kernel engineering

*In which a three-line PyTorch formula chokes an 80-gigabyte GPU, dozens of clever mathematical approximations miss the actual bottleneck, and an algorithm that deliberately does MORE math runs 2–4× faster.*

---

## Three Lines That Blow Up an H100

Open any textbook or introductory tutorial on Transformers and you will find self-attention written as a clean, three-line equation:

```python
S = (Q @ K.T) / math.sqrt(d_head)   # 1. Score every query against every key  -> [N, N]
P = softmax(S, dim=-1)              # 2. Turn scores into probabilities       -> [N, N]
O = P @ V                           # 3. Blend the values                     -> [N, d_head]
```

It looks harmless. Now try running those three innocent lines on a prompt of length $N = 32{,}768$ tokens with `32` attention heads in BF16 (2 bytes/number).

Count the size of that intermediate score matrix `S` (`[32, 32768, 32768]`):

$$32 \text{ heads} \times 32{,}768 \times 32{,}768 \times 2 \text{ bytes} = \mathbf{68.7 \text{ gigabytes}}$$

And that is just `S`. Then `softmax(S)` allocates *another* **68.7 GB** for `P`! Before you even finish **Layer 1**, those three lines of standard PyTorch demand **137 gigabytes** of GPU RAM just for temporary intermediate scores—instantly crashing an 80 GB H100 with `CUDA Out Of Memory`.

Even at a modest $N = 4{,}096$ tokens where `S` and `P` easily fit in HBM, profile those three lines and you will witness a familiar tragedy from Chapter 1: the Tensor Cores are loafing while the HBM bus is completely jammed.

For five years after 2017, hundreds of academic papers tried to "fix" quadratic attention by inventing clever mathematical approximations—Linformer, Reformer, Performer, sparse patterns—that reduced theoretical floating-point operations (FLOPs) from $O(N^2)$ to $O(N \log N)$ or $O(N)$. Almost all of them hurt model quality, and shockingly, **many of them ran slower in wall-clock time on real GPUs than standard attention**.

Then, in May 2022, Stanford PhD student **Tri Dao** and colleagues published **FlashAttention** (*"Fast and Memory-Efficient Exact Attention with IO-Awareness"*, NeurIPS 2022).

FlashAttention computed the **exact same mathematical answer**—zero approximation—used **linear $O(N)$ memory** instead of quadratic $O(N^2)$, actually executed **more FLOPs** during the training backward pass, and still ran **2× to 4× faster** than standard PyTorch attention.

How on earth can doing *more* math run four times faster?

---

## The Trap of Counting FLOPs

Remember Chapter 1's Kitchen with a One-Lane Hallway.

Standard eager PyTorch executes those three lines of attention as **three separate trips down the hallway** to the HBM walk-in freezer:

1. **Kernel 1 (`Q @ K.T`):** Read `Q` and `K` from HBM → multiply on the SRAM cutting board → **write the entire giant $N \times N$ matrix `S` all the way back to HBM**.
2. **Kernel 2 (`softmax(S)`):** Haul the *entire* $N \times N$ matrix `S` back from HBM into SRAM → apply mask & softmax → **write the entire $N \times N$ matrix `P` back to HBM**.
3. **Kernel 3 (`P @ V`):** Haul the *entire* $N \times N$ matrix `P` *and* `V` from HBM into SRAM → multiply → write the final output `O` back to HBM.

Look at the memory traffic on that $N \times N$ matrix: the GPU wrote `S`, read `S`, wrote `P`, and read `P`—four full trips across the slow 3.35 TB/s HBM bus for numbers you are literally going to throw in the garbage two milliseconds later!

And notice the arithmetic intensity of Kernel 2 (`softmax(S)`): for every element of `S` you fetch from HBM, you do a handful of scalar ops (`max`, `exp`, `sum`, divide)—maybe 3 to 5 FLOPs per byte on a chip whose ridge point is **295 FLOPs/byte**! Softmax wasn't slow because exponentials are hard; it was slow because the GPU spent 98% of its time hauling `S` and `P` back and forth across HBM.

All those 2019–2021 "linear attention" papers had been optimizing the wrong currency. They stared at FLOP counts on a whiteboard and never once looked at the memory hierarchy of the actual silicon.

---

## Cooking on the Cutting Board (Tiling + Online Softmax)

FlashAttention's core idea fits in one sentence: **never let `S` or `P` ever touch HBM.**

Picture **Cooking on the Cutting Board**. Instead of chopping an onion on your 33 MB SRAM cutting board, walking it all the way back to the 80 GB HBM walk-in freezer, fetching it back out to season it, walking it back to the freezer again, and fetching it a third time to plate it—you chop, season, and plate small **tiles** right on the cutting board, and only carry the finished dish `O` back to HBM once.

Wait—there is an immediate catch!

To chop `Q`, `K`, and `V` into small SRAM-sized blocks (say, 128 tokens at a time) and process them one tile at a time, **softmax gets in the way**. Look at the definition of softmax across an entire row of $N$ scores $s = (s_1, s_2, \dots, s_N)$:

$$\text{softmax}(s_i) = \frac{e^{s_i - m}}{\sum_{j=1}^{N} e^{s_j - m}}, \qquad \text{where } m = \max_{1 \le j \le N} s_j$$

*(Subtracting the row maximum $m$ before exponentiating is standard numerical hygiene so $e^{s_i}$ doesn't overflow to `inf`.)*

See the trap? To normalize even the *first* tile of scores ($s_1, \dots, s_{128}$), naive softmax needs the **global maximum $m$** and the **global denominator sum** across *all 32,768 tokens*! It looks like you are forced to compute and store the entire $N$-element row before you can finish a single tile.

This is where Tri Dao dusted off a brilliant 2018 NVIDIA trick by **Maxim Milakov and Natalia Gimelshein** (*"Online normalizer calculation for softmax"*): **Online Softmax**.

You don't need to know the final maximum up front—you can keep a **running estimate** and *retroactively rescale* your partial answer whenever a bigger score shows up in a later tile!

Watch how simple the algebra is. Suppose after processing Tile 1 of Keys/Values, you have:
- Running row max $m_{\text{old}}$
- Running denominator sum $\ell_{\text{old}}$
- Running unnormalized output accumulator $O_{\text{old}}$

Now Tile 2 arrives with its own local scores $S_{\text{tile}}$ and local max $m_{\text{tile}}$. You update in four lines right inside GPU registers:

1. Compute the new global max: $m_{\text{new}} = \max(m_{\text{old}},\, m_{\text{tile}})$.
2. Compute a tiny correction factor for everything you already accumulated under the old max: $\alpha = e^{m_{\text{old}} - m_{\text{new}}}$.
3. Rescale your old denominator and add Tile 2's contribution: $\ell_{\text{new}} = \alpha \cdot \ell_{\text{old}} + \sum e^{S_{\text{tile}} - m_{\text{new}}}$.
4. Rescale your old output accumulator and add Tile 2's weighted Values: $O_{\text{new}} = \alpha \cdot O_{\text{old}} + e^{S_{\text{tile}} - m_{\text{new}}} V_{\text{tile}}$.

After sweeping through the last tile of `K` and `V`, divide $O$ by $\ell$ **once**, and write the finished $[128, d_{\text{head}}]$ output tile to HBM.

```python
# Minimal single-row Online Softmax Attention (the mathematical heart of FlashAttention)
import numpy as np

def flash_attention_row(q, K, V, block_size=64):
    """Exact attention for one query vector q [d] over K [N, d], V [N, d] in SRAM tiles."""
    N, d = K.shape
    scale = 1.0 / np.sqrt(d)

    m = -np.inf                 # Running max score seen so far
    l = 0.0                     # Running softmax denominator
    o = np.zeros(d)             # Running unnormalized output vector

    for start in range(0, N, block_size):
        K_tile = K[start : start + block_size]   # Load tiny tile from HBM -> SRAM
        V_tile = V[start : start + block_size]

        scores = (q @ K_tile.T) * scale          # Compute tile scores inside SRAM
        m_new = max(m, float(np.max(scores)))
        alpha = np.exp(m - m_new)                # Retroactive correction for prior tiles
        p_tile = np.exp(scores - m_new)          # Unnormalized weights for this tile

        l = alpha * l + float(np.sum(p_tile))
        o = alpha * o + p_tile @ V_tile
        m = m_new

    return o / l                                 # Final divide once, write O to HBM
```

Check the memory footprint of `flash_attention_row` at $N = 32{,}768$:
- Standard attention materialized `S` and `P`: **137 GB** in HBM.
- FlashAttention materializes **zero** $N \times N$ matrices in HBM—only tiny `[128, 128]` tiles living transiently in 33 MB of on-chip SRAM! Memory usage drops from $O(N^2)$ to **$O(N)$** (just storing `Q`, `K`, `V`, `O`, and two tiny $N$-length statistics `m` and `l`).

```text
  HBM (80 GB, 3.35 TB/s)                     ON-CHIP SRAM (33 MB, ~33 TB/s)
  ┌─────────────────────┐                    ┌────────────────────────────────┐
  │ Q  [N, d]           │──load Qᵢ tile─────►│ Qᵢ   (pinned in SRAM)          │
  │ K  [N, d]           │──stream Kⱼ tiles──►│ Kⱼ   ──► Sᵢⱼ = Qᵢ · Kⱼᵀ        │
  │ V  [N, d]           │──stream Vⱼ tiles──►│ Vⱼ       online softmax(Sᵢⱼ)   │
  │                     │                    │          rescale & add -> O_i  │
  │ O  [N, d]           │◄─write O_i ONCE────│ O_i  (divide by l_i at end)    │
  └─────────────────────┘                    └────────────────────────────────┘
   S and P [N x N] NEVER touch HBM!
```

### Wait—Why Does It Do *More* FLOPs During Training?
During training, the backward pass needs the attention probabilities `P` to compute gradients for `Q`, `K`, and `V`. Standard PyTorch saved the massive 68.7 GB matrix `P` in HBM during the forward pass so it wouldn't have to recompute it later.

FlashAttention refuses to store `P`. It saves only the tiny $O(N)$ log-sum-exp statistics (`m` and `l`), and during the backward pass it simply **recomputes the $S_{ij}$ and $P_{ij}$ tiles on the fly inside SRAM** from `Q`, `K`, and `V`!

On paper, recomputing attention increases total FLOPs by ~33%. On real silicon, **recomputing a tile inside 989-TFLOPS Tensor Cores is orders of magnitude faster than hauling 68.7 GB back from HBM**. That is the defining lesson of Chapter 4: *compute is cheap; bytes are expensive*.

---

## From FlashAttention-1 to FlashAttention-3 (and Beyond)

Tri Dao's 2022 kernel kicked off an arms race to squeeze every drop of hardware throughput out of attention—and each generation reveals a deeper layer of GPU architecture:

1. **FlashAttention-1 (May 2022, A100):** Proved IO-aware tiling + online softmax worked, achieving ~2–4× wall-clock speedups over PyTorch and ~25–40% of A100 theoretical peak FLOPs.
2. **FlashAttention-2 (July 2023, A100):** Noticed two remaining inefficiencies in FA-1. First, FA-1 parallelized across batch and heads—which left SMs idle on long single sequences; FA-2 parallelized across the **sequence length** dimension too. Second, FA-2 inverted the loop order (pinning $Q_i$ in SRAM and streaming $K_j, V_j$, reducing shared-memory writes) and cut non-matmul FLOPs (because on GPUs, scalar softmax math runs on slower special-function units, ~16× slower than Tensor Cores!). Result: **2× faster than FA-1**, hitting **50–73% of A100 peak FLOPs**.
3. **FlashAttention-3 (July 2024, Hopper H100 — Shah, Bikshandi, Zhang, Thakkar, Ramani & Dao):** When Hopper H100 arrived, FA-2 stalled at only ~35% of H100's massive 989 TFLOPS! Why? Hopper introduced brand-new asynchronous hardware engines—the **Tensor Memory Accelerator (TMA)** for background HBM→SRAM bulk copies and **WGMMA** async warpgroup matrix multiplies. FA-3 split each SM's warps into dedicated **Producer warps** (whose only job is asynchronously fetching the next $K_j, V_j$ tiles via TMA) and **Consumer warps** (which ping-pong WGMMA matrix multiplies right on top of softmax exponentials so Tensor Cores never wait for `exp()`!). Result on H100: **740 TFLOPS in FP16 / up to 840 TFLOPS in BF16 (75–85% utilization)**, and **~1.2 PFLOPS in FP8** using block-wise quantization and incoherent Hadamard transforms to slash FP8 numerical error by 2.6×.
4. **FlashAttention-4 & FlashInfer (2025–2026, Blackwell B200+):** Continued the hardware co-design onto Blackwell's 5th-generation Tensor Cores and specialized inference kernels (like **FlashDecoding** and **FlashInfer**), which split long KV caches *across* multiple SMs during single-user decode so a single query token doesn't leave 131 out of 132 SMs sitting idle!

> [!NOTE]
> **Historical Detour — Database Engineers Knew This in 1981**
>
> IO-aware tiling was not actually invented in 2022. In 1981, Jia-Wei Hong and H. T. Kung published a foundational computer science paper (*"I/O Complexity: The Red-Blue Pebble Game"*) proving lower bounds on how many bytes must cross between fast and slow memory during matrix multiplication. For forty years, high-performance BLAS libraries (`cuBLAS`, `OpenBLAS`, `GotoBLAS`) and database query engines lived and died by cache-aware tiling.
>
> Why did deep learning forget it for five years? Because eager-mode frameworks like early PyTorch made writing `softmax(Q @ K.T) @ V` effortless—dispatching one separate CUDA kernel per Python operator and silently bouncing gigabytes of intermediate tensors back to HBM between every line. FlashAttention (and modern compilers like **Triton** and **`torch.compile`**) simply reunited deep learning with forty years of systems physics.

---

## Back-of-the-Envelope Lab: Counting HBM Bytes Saved

Let's measure the exact HBM traffic difference between naive attention and FlashAttention for **one single layer** during prefill on an H100 (`3.35 TB/s`).

**Setup:** Sequence length $N = 16{,}384$, `32` attention heads, `head_dim` $d = 128$, BF16 (`2 bytes/elem`).

1. **Size of `Q`, `K`, `V`, `O`:**
   Each tensor has $32 \times 16{,}384 \times 128 \times 2 \text{ bytes} = \mathbf{134 \text{ MB}}$.
2. **Size of intermediate `S` and `P` (`[32, 16384, 16384]`):**
   Each matrix is $32 \times 16{,}384^2 \times 2 \text{ bytes} = \mathbf{17.18 \text{ GB}}$!
3. **Standard PyTorch HBM traffic (forward pass only):**
   - Read `Q, K` (`0.27 GB`) + Write `S` (`17.18 GB`)
   - Read `S` (`17.18 GB`) + Write `P` (`17.18 GB`)
   - Read `P` (`17.18 GB`) + Read `V` (`0.13 GB`) + Write `O` (`0.13 GB`)
   - **Total HBM traffic:** **~69.25 GB** → at 3.35 TB/s, **20.7 milliseconds** of pure memory hauling for *one layer*! (Across 32 layers: **662 ms** just shuffling temporary scores!)
4. **FlashAttention HBM traffic (forward pass, tile size $B_c = 128$, SRAM holds $Q_i$):**
   - Read `Q`, `K`, `V` and write `O` (plus streaming `K, V` once per `Q` block, roughly $\frac{N}{B_r} \cdot \text{size}(K,V)$—Wait: with SRAM tiling, total HBM accesses drop to $O\!\left(\frac{N^2 d^2}{M}\right)$ where $M$ is SRAM size—for $d=128$, $M \approx 228 \text{ KB}$ per SM, that's **~10× to 20× fewer HBM bytes** than standard attention, pushing arithmetic intensity well past H100's 295 FLOPs/byte ridge point!).
   - **Result:** Attention flips from horribly **memory-bound** to cleanly **compute-bound** (~740–840 TFLOPS on H100), dropping one layer's forward pass to **~2 milliseconds**!

---

## On One Napkin: Chapter 4 Cheat Sheet

- **The Core Paradox:** Standard attention is slow not because of $O(N^2)$ FLOPs, but because it bounces giant $N \times N$ score matrices (`S` and `P`) back and forth across HBM four times.
- **The Mental Model:** *Cooking on the Cutting Board* — tile `Q`, `K`, and `V` into tiny blocks inside 33 MB of on-chip SRAM (~33 TB/s), fuse `Q@K.T → softmax → @V` into one kernel, and never let `S` or `P` touch HBM.
- **The Mathematical Key:** **Online Softmax** (Milakov & Gimelshein, 2018) maintains a running row max $m$ and denominator $\ell$, retroactively rescaling earlier partial outputs by $e^{m_{\text{old}} - m_{\text{new}}}$ as new tiles arrive—giving **bit-for-bit exact attention** in **$O(N)$ memory**.
- **The Training Twist:** FlashAttention intentionally discards `P` and recomputes it in SRAM during backpropagation—executing *more* FLOPs to run 2–4× faster.
- **The Kernel Evolution:** FA-1 (IO-aware tiling) → FA-2 (sequence-length parallelism & fewer non-matmul ops) → FA-3 (Hopper async TMA + warp specialization + FP8 reaching ~1.2 PFLOPS).

---

*FlashAttention solved the quadratic memory wall during **prefill** and **training**. Now comes the second half of attention's nightmare: during **decoding**, you still have to keep every past token's Keys and Values alive in HBM—and at 128,000 tokens, that filing cabinet grows bigger than the entire neural network itself. Welcome to Chapter 5: The KV Cache Crisis.*
