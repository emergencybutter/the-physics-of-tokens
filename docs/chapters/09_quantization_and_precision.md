# Chapter 9: The Art of Losing Precision (BF16, FP8, and the 4-Bit Frontier)

> *"A 4-bit floating-point number only has sixteen possible bit patterns. Somehow, that is enough to write a working compiler."*
> — Why block scaling changed hardware design forever

*In which we shrink a 70-billion-parameter model from 280 gigabytes down to 39 gigabytes, discover the tiny handful of "giraffe" activation channels that sabotage naive rounding, and unpack how DeepSeek's FP8 recipe and Blackwell's NVFP4 microscaling broke the 4-bit barrier.*

---

## Throwing Away 87.5% of the Bits

Take a 70-billion-parameter LLM and weigh it across four numeric formats:

- **FP32** (32 bits / 4 bytes per weight): **280 GB** — takes four 80 GB H100s just to load.
- **BF16** (16 bits / 2 bytes): **140 GB** — virtually zero accuracy loss.
- **FP8** (8 bits / 1 byte): **70 GB** — fits on **one** H100, cuts decode weight traffic in half, doubles peak Tensor Core TFLOPS.
- **NVFP4** (4 bits + micro-scales ≈ 0.56 bytes): **~39 GB** — fits on one GPU with room to spare, and runs at **9,000 TFLOPS** on a Blackwell B200 (**2× FP8 throughput**, **9× H100 BF16 throughput**!).

Read that progression through Chapter 1's Bandwidth Wall: **every time you cut bit-width in half, you double your single-user decode speed ceiling AND double your GPU's capacity AND double your Tensor Core throughput.** Quantization isn't just a compression hobby for running models on laptops—it is the single largest hardware multiplier in modern AI.

Yet if you take a 70B BF16 model, round all of its weights and activations naively to 8-bit integers (`INT8`), and press Enter, the model immediately starts speaking broken gibberish.

Why can you safely throw away **75% to 87.5%** of the bits in some places, while one clumsy rounding pass turns a brilliant model brain-dead?

---

## Floating-Point Anatomy: Range vs. Precision

Before blaming the neural network, look at what the bits inside a floating-point number actually buy you. Every IEEE-style float divides its bits into three buckets:
1. **Sign (`S`):** 1 bit (`+` or `-`).
2. **Exponent (`E`):** Controls **dynamic range**—how tiny (`1e-38`) or gigantic (`1e+38`) a number can get without underflowing to zero or overflowing to `inf`.
3. **Mantissa (`M`):** Controls **precision**—how many significant digits sit between two powers of two.

Look at how modern AI hardware progressively sacrificed mantissa precision to preserve dynamic range:

```text
Format       Bits   Layout [Sign | Exponent | Mantissa]      Approx. Max Value   Primary Role
────────────────────────────────────────────────────────────────────────────────────────────────────
FP32          32    [ 1 |  8 bits  |      23 bits      ]     3.4 × 10^38         Master weights, accumulators
FP16          16    [ 1 |  5 bits  |      10 bits      ]     65,504              Legacy 16-bit (overflows easily!)
BF16          16    [ 1 |  8 bits  |       7 bits      ]     3.4 × 10^38         Universal 16-bit AI standard
FP8 (E4M3)     8    [ 1 |  4 bits  |       3 bits      ]     448                 Weights & activations (forward)
FP8 (E5M2)     8    [ 1 |  5 bits  |       2 bits      ]     57,344              Gradients (wider range needed)
FP4 (E2M1)     4    [ 1 |  2 bits  |       1 bit       ]     6.0                 Blackwell 4-bit weights/acts!
```

Spot the stroke of genius in **BF16** (Google Brain's "Brain Float 16"): classic **FP16** only had 5 exponent bits, so any number above `65,504` exploded into `NaN`—forcing engineers to babysit fragile "dynamic loss scaling" hacks during training. **BF16** simply stole 3 bits from the mantissa and gave them back to the exponent, matching **FP32's full 8-bit dynamic range** (`10^-38` to `10^+38`) in half the bytes! Deep learning barely cared about losing 3 mantissa bits—it is famously tolerant of small rounding noise—while matching FP32's range killed overflow crashes overnight.

Now stare at the bottom row: **FP4 (`E2M1`)**.

With 1 sign bit, 2 exponent bits, and 1 mantissa bit, there are only $2^4 = \mathbf{16}$ possible bit patterns in the entire universe! Its positive representable values are literally just:

$$\{0,\; 0.5,\; 1.0,\; 1.5,\; 2.0,\; 3.0,\; 4.0,\; 6.0\}$$

Wait a second. How on earth can you run a frontier reasoning model when every single number can only take one of **eight positive values between 0 and 6**?!

---

## The Shared Yardstick (Why Outliers Wreck Naive Quantization)

To map arbitrary real numbers into a tiny 8-bit or 4-bit grid, quantization uses a **scale factor** $s$: find the biggest absolute value in your tensor (`absmax`), divide every number by $s = \text{absmax} / q_{\max}$ so the whole group fits cleanly onto the grid, round to the nearest grid point, and store $s$ alongside the quantized numbers.

Now imagine **the Shared Yardstick**.

You walk into a room containing **15 ordinary housecats** (roughly 1 foot tall) and **1 twenty-foot giraffe**. Someone hands you a single crude 4-bit ruler with only 8 tick marks from `0` to `20 feet`, and asks you to measure every animal in the room using that *one shared ruler*.

To fit the 20-foot giraffe on the ruler, your smallest non-zero tick mark lands at **1.7 feet**! Every single housecat rounds straight down to **`0.0`**. You measured the giraffe accurately and erased all fifteen cats!

That is **literally** what happens inside large language models.

In August 2022, **Tim Dettmers** and colleagues published ***LLM.int8()*** and uncovered a startling phase transition: below ~6 billion parameters, transformer activations are fairly well-behaved. The moment a transformer crosses **~6.7 billion parameters**, **emergent activation outliers** appear systematically across every layer! Less than **0.1%** of hidden-state channels routinely spike **20× to 100× larger** than every other number in the activation vector (e.g., `60.0` sitting right next to normal `0.3` values)—and those outlier channels are *vital* to model intelligence (zero them out and perplexity explodes!).

One single `60.0` giraffe inside a tensor stretches the shared per-tensor quantization ruler so wide that 99.9% of the normal housecat values get crushed to zero!

Over four years, engineers attacked the giraffe problem from three angles:

1. **Weight-Only vs. Activation Migration (GPTQ, AWQ, SmoothQuant):**
   - **Weights** are polite and well-behaved (few huge outliers), so **weight-only 4-bit quantization** (like **GPTQ** and **AWQ**, Lin et al., 2023—which protects the ~1% most salient weight channels via per-channel scaling) works surprisingly well and cuts single-user decode HBM traffic by **4×**!
   - **Activations** hold the giraffes. **SmoothQuant** (Xiao et al., Nov 2022) noticed that multiplying activations by `1/s` and multiplying the corresponding weight column by `s` leaves `X @ W` mathematically identical—literally **migrating** the difficulty from jagged activations into smooth weights so *both* `X` and `W` can run fast integer/FP8 matrix multiplies!
2. **Fine-Grained Tile & Block Scaling (DeepSeek-V3's FP8 Training Breakthrough):**
   - Instead of one shared ruler for an entire 16-million-element matrix, hand out **local rulers**!
   - In December 2024, **DeepSeek-V3** became the first 671B-scale model publicly trained end-to-end in **FP8 mixed precision** with zero loss spikes. Their recipe solved two subtle hardware traps:
     - **Fine-grained online scaling:** Activations were scaled in tiny **`1 × 128` tiles** (128 consecutive elements share one scale factor), and weights in **`128 × 128` blocks**—calculated dynamically *online* on every step rather than using stale delayed history! One outlier giraffe now only affects its immediate 127 neighbors instead of an entire layer.
     - **Fixing Hopper's hidden 14-bit accumulator bug:** DeepSeek engineers discovered that Hopper H100/H800 Tensor Cores' FP8 `WGMMA` instruction only accumulates inner dot products at roughly **14 bits of mantissa precision** (not full FP32!)—causing silent rounding drift across long 7,168-element inner dimensions! Their fix: every **$N_C = 128$** elements along the dot product, copy the partial sum out of the Tensor Cores into full **FP32 CUDA Core registers** to accumulate cleanly! That tiny hardware-aware patch closed the accuracy gap between FP8 and BF16 training to **<0.25% relative loss error**.
3. **Two-Level Microscaling (Blackwell's MXFP4 & NVFP4 Frontier):**
   - To make **4-bit `E2M1`** work natively in hardware Tensor Cores on NVIDIA Blackwell (2025–2026) and AMD CDNA4/MI355X, chip architects shrunk the ruler all the way down to **16 or 32 numbers**—baking micro-block scaling directly into the silicon matrix-multiply instruction!

```text
  HOW MICROSCALING TAMES THE GIRAFFE (4-bit E2M1):

  Per-Tensor Scale (FAILS):
  [ 0.2, -0.4, 0.1, ..., 48.0, ..., 0.3 ]  ──► 1 shared scale for 10,000 numbers -> 99.9% crushed to 0!

  NVFP4 Two-Level Microscaling (WORKS — Blackwell Native Hardware):
  Block A (16 values): [ 0.2, -0.4, 0.1, ... ] ──► tiny local FP8 (E4M3) ruler (scale ≈ 0.08) -> sharp!
  Block B (16 values): [ 48.0, 0.3, -0.1, ... ] ──► local FP8 (E4M3) ruler (scale ≈ 8.0)     -> giraffe isolated!
  + 1 Global FP32 per-tensor scale wrapping all the FP8 block scales so nothing overflows!
```

Compare the two 4-bit microscaling standards fighting for dominance in 2025–2026:

| Feature | **OCP MXFP4** (Open Standard) | **NVIDIA NVFP4** (Blackwell Native) |
| :--- | :--- | :--- |
| **Element Format** | 4-bit `E2M1` (`−6.0` to `+6.0`) | 4-bit `E2M1` (`−6.0` to `+6.0`) |
| **Block Size (Shared Ruler)** | **32 elements** per scale | **16 elements** per scale (half the giraffe blast radius!) |
| **Block Scale Format** | 8-bit power-of-two (`E8M0`) | **8-bit FP8 (`E4M3`)** + global FP32 per-tensor scale |
| **Effective Bits / Param** | `4 + (8 / 32) =` **4.25 bits** (~0.53 bytes) | `4 + (8 / 16) =` **4.50 bits** (~0.56 bytes) |
| **Hardware Support** | NVIDIA Blackwell, AMD MI355X, open ecosystem | NVIDIA Blackwell (B200 / B300 / Rubin) |
| **Accuracy vs. Overhead** | Tiny scale overhead (used by e.g. `gpt-oss-120b` on 1× 80 GB GPU) | Higher accuracy (finer 16-elem blocks + non-power-of-2 E4M3 scales); even viable for native 4-bit pre-training! |

---

## Quantizing the KV Cache Too

Don't forget Chapter 5! Even if you shrink your model's weights to FP8 or NVFP4, a long-context server can still drown in **BF16 KV caches**.

Today's inference engines (vLLM, SGLang, TensorRT-LLM) routinely quantize the **KV cache** on the fly to **FP8** (`--kv-cache-dtype fp8`)—instantly **doubling** the number of concurrent long-context users that fit on a GPU and **cutting KV HBM bandwidth in half**, with virtually zero accuracy hit (often calibrated with simple static per-layer or per-head scale factors). Pushing KV caches all the way to 4-bit (`INT4/FP4`) is trickier—because Keys suffer from channel outliers too—so 4-bit KV caches require per-channel Key scaling and per-token Value scaling.

---

## Back-of-the-Envelope Lab: When Quantization Helps—and When It Hurts

**Setup:** Compare serving a **70B dense model** on **1× Blackwell B200** (`180 GB HBM3e`, `8.0 TB/s`, `2,250 TFLOPS` BF16 / `4,500 TFLOPS` FP8 / `9,000 TFLOPS` FP4).

1. **Footprint & Single-User Decode Bandwidth Ceiling (`B = 1`, ignoring KV cache):**
   - **BF16 (2.0 bytes/param):** `140 GB` weights → `8,000 / 140 =` **57.1 tok/s** ceiling (only 40 GB left for KV cache!).
   - **FP8 (1.0 byte/param):** `70 GB` weights → `8,000 / 70 =` **114.3 tok/s** ceiling (**2× faster**, 110 GB left for KV cache!).
   - **NVFP4 (4.5 bits = 0.5625 bytes/param):** `39.4 GB` weights → `8,000 / 39.4 =` **203.2 tok/s** ceiling (**3.6× faster**, 140 GB left for KV cache!).

2. **Try This Yourself — The Hidden Trap of Software-Only Weight-Only Quantization (`W4A16`) on High Batches:**
   Suppose you run **W4A16** (4-bit weights, 16-bit activations—common on older Hopper H100s that lack native FP4 Tensor Cores!) at **large batch size** ($B = 256$).
   - At **$B = 1$** (memory-bound): W4A16 is awesome! You read 4× fewer bytes from HBM, dequantize 4-bit weights back to BF16 on the fly inside registers/SRAM, and run BF16 Tensor Cores—huge speedup!
   - At **$B = 256$** (compute-bound): W4A16 **actually becomes SLOWER than FP8**! Why? Because once you cross the ridge point into compute-bound territory, your H100 is still stuck executing slower 989-TFLOPS BF16 Tensor Cores *plus* burning extra instructions dequantizing 4-bit weights in software, whereas native **W8A8 FP8** runs straight on 1,979-TFLOPS FP8 Tensor Cores with zero software dequantization overhead!
   - **Takeaway:** Always match your quantization format (`W4A16` vs. native `FP8` vs. native `NVFP4`) to both your **batch regime** (memory-bound vs. compute-bound) and your **GPU's native Tensor Core instructions**.

---

## On One Napkin: Chapter 9 Cheat Sheet

- **Why Precision Matters:** Halving bit-width halves weight VRAM, halves single-user decode HBM traffic (2× speed!), and doubles native Tensor Core TFLOPS.
- **The Mental Model:** *The Shared Yardstick* — past ~6.7B parameters, <0.1% of activation channels spike 20×–100× (giraffes). One shared per-tensor scale crushes normal values (housecats) to zero; shrinking the ruler to **16–128 elements** isolates every giraffe locally.
- **The Precision Ladder:**
  - **BF16:** FP32's dynamic range in 16 bits—the safe default.
  - **FP8 (`E4M3`/`E5M2`):** Native Hopper/Blackwell standard; works even for 671B pre-training with DeepSeek-V3's `1×128` / `128×128` tile scaling + FP32 accumulation promotion.
  - **MXFP4 / NVFP4 (`E2M1`):** 4-bit floats with hardware microscaling (32-elem `E8M0` vs. 16-elem `E4M3` + global FP32)—pushing 70B–120B models onto a single GPU at 2× FP8 speed.

---

*We have built the architecture, trained it across 16,000 GPUs, and packed it into 4-bit microscaled floats. Yet if you hand a raw pre-trained model a question right now, it won't answer you—it will try to autocomplete a web page. How do you turn a statistical next-token predictor into a model that pauses, checks its algebra, catches its own mistake, and trades extra inference tokens for higher intelligence? Welcome to Chapter 10.*
