# Chapter 1: The Bandwidth Wall

> *"Each is improving exponentially, but the exponent for microprocessors is substantially larger than that for DRAMs. The difference between diverging exponentials also grows exponentially."*
> — William A. Wulf & Sally A. McKee, *"Hitting the Memory Wall: Implications of the Obvious"* (1995)

*In which you rent an 80-billion-transistor supercomputer on a circuit board, ask it one simple question, and discover that 99.7% of the silicon you are paying for is taking a nap.*

---

## The 700-Watt Waiting Room

Picture the hardware sitting in a rack somewhere in northern Virginia when you send a single prompt to a modern language model.

You've rented an NVIDIA H100 SXM5—814 square millimeters of TSMC silicon, 80 billion transistors, 528 dedicated matrix-multiplication engines called Tensor Cores, pulling up to 700 watts of power. On paper, this single chip executes **989 trillion** half-precision floating-point operations every second (`989 TFLOPS` in dense BF16). That is roughly a quadrillion math operations per second.

You load a 32-billion-parameter dense model in BF16. Two bytes per parameter gives you 64 gigabytes of static weights—a comfortable fit inside the H100's 80 GB of **HBM3**, leaving 16 GB for KV cache and working scratchpad.

Remember those five stacked DRAM skyscrapers sitting millimeters from the GPU die from Chapter 0? Here is how extreme that hardware actually is: whereas your laptop's DDR5 RAM sits inches away on a 128-bit bus (~50–100 GB/s), the H100's five HBM3 stacks connect through **5,120 parallel memory lanes**—a bus 40 times wider, pumping up to **3.35 terabytes per second**.

You type a question and hit Enter.

The answer streams back across your terminal at about **42 tokens per second**.

Not bad, you think. Faster than a human can read.

Then you open a GPU profiler, and something looks deeply broken. The memory bus is pegged near the redline. The Tensor Cores—the entire reason you didn't buy a cheaper chip—are active for **less than half of one percent** of the run. For the other 99.7% of every millisecond, nearly a quadrillion operations per second of arithmetic firepower sits completely idle.

You haven't hit a bug in PyTorch. You haven't misconfigured CUDA. You have just walked face-first into the single most important physical constraint in modern AI: **the bandwidth wall**.

If you want to understand why modern LLMs look the way they do—why engineers invented Grouped-Query Attention, FlashAttention, Mixture of Experts, FP8 microscaling, PagedAttention, disaggregated serving, and speculative decoding—you can throw away half the textbook diagrams. Almost every major architectural breakthrough of the last five years was not invented to make the math prettier. It was invented to stop a 700-watt chip from staring at the ceiling waiting for bytes to arrive.

---

## Two Completely Different Jobs Wearing One Name

The reason your intuition betrays you here is that you've been trained to think of a neural network as a compute-heavy workload. Big matrices, billions of parameters, giant clusters—surely the bottleneck is multiplication?

Sometimes it is. And then, halfway through answering a single prompt, the physics flips completely upside down.

In Chapter 0, you watched the same `X @ W` matrix multiply run in two phases: **prefill** (pushing all prompt rows through together) and **decode** (looping only the `T = 1` newest row back through every layer). On paper, both phases execute the exact same equations over the exact same static weights. On silicon, they are two different species of computation:

- **Prefill is a matrix-matrix multiply (GEMM).** With a 2,048-token prompt, your activation matrix $X$ has shape $[2048, d_{\text{in}}]$. You haul a static weight matrix $W$ out of HBM **once**, park tiles of it in on-chip SRAM, and multiply it against *all 2,048 rows*. Every byte of $W$ crossing those 5,120 lanes gets reused 2,048 times.
- **Single-user decode is a matrix-vector multiply (GEMV).** Now $X$ has collapsed to one skinny $[1, d_{\text{in}}]$ row (just 16 KB for an 8,192-wide layer). You still haul the entire static weight matrix $W$ out of HBM—every single byte—multiply it by **one row**, and immediately throw $W$ away to fetch the next layer. Every byte of $W$ gets used *once*.

Let's put hard numbers on that 32B BF16 model running on our H100 SXM5:

- **Bytes moved per decode token:** To generate a single token, every dense parameter must be read from HBM at least once. That is $32 \times 10^9 \text{ params} \times 2 \text{ bytes} = 64 \text{ GB}$ of weight traffic per token (before even counting activations or the KV cache, which we will dissect in Chapter 5).
- **Math done per decode token:** Each parameter participates in one multiply and one add (a fused multiply-add, or 2 FLOPs). That is $2 \times 32 \times 10^9 = 64 \text{ GFLOPs}$ ($0.064 \text{ TFLOPs}$) per token.

Now divide both by what the H100 can actually do:

- **Compute time:** $\frac{0.064 \text{ TFLOPs}}{989 \text{ TFLOPS}} = 0.065 \text{ milliseconds}$ (a theoretical compute ceiling of **15,453 tokens/sec**).
- **Memory transfer time:** $\frac{64 \text{ GB}}{3{,}350 \text{ GB/s}} = 19.1 \text{ milliseconds}$ (a theoretical bandwidth ceiling of **52.3 tokens/sec**).

Read those two numbers side by side: **0.065 milliseconds** of math versus **19.1 milliseconds** of hauling bytes.

The GPU finishes the actual arithmetic almost 300 times faster than the memory system can hand it the numbers. In practice, real serving engines achieve roughly 75–85% of peak HBM bandwidth after accounting for KV cache reads, kernel launch overhead, and memory controller stalls—which lands right around the **42 tokens/sec** you saw on your terminal.

```python
# Why prefill saturates the GPU and single-user decode starves it.
# Both lines call the same weight matrix W (e.g., 8192 x 8192 in BF16 = 128 MB).

def arithmetic_intensity(num_tokens: int, d_in: int = 8192, d_out: int = 8192, bytes_per_param: int = 2) -> float:
    flops = 2 * num_tokens * d_in * d_out
    # Weights dominate traffic at small token counts; activations grow with num_tokens.
    bytes_moved = (d_in * d_out + num_tokens * d_in + num_tokens * d_out) * bytes_per_param
    return flops / bytes_moved

print(f"Decode  (T=1):    {arithmetic_intensity(1):6.2f} FLOPs/byte")     # ~1.00 FLOPs/byte
print(f"Batch   (T=32):   {arithmetic_intensity(32):6.2f} FLOPs/byte")    # ~31.75 FLOPs/byte
print(f"Prefill (T=2048): {arithmetic_intensity(2048):6.2f} FLOPs/byte")  # ~1365.33 FLOPs/byte
```

At `T=1`, your arithmetic intensity is **1.0 FLOP per byte**. At `T=2048`, using the exact same weights, it leaps past **1,365 FLOPs per byte**. Nothing about the neural network changed—only how many times you reused each weight before letting it go.

---

## The Kitchen with a One-Lane Hallway

To make this permanent in your head, stop picturing a GPU as a "fast processor." Picture **the Kitchen with a One-Lane Hallway**.

Inside the kitchen, you have a brigade of 1,000 world-class line chefs—your Tensor Cores. Give them a crate of onions on the cutting board and they will dice it into microscopic cubes in a blink. Their workspace right beside their knives is tiny, though: just a narrow stainless-steel prep counter (**on-chip SRAM**—about 33 MB of register files and 33 MB of L1/shared memory across the H100's 132 Streaming Multiprocessors, backed by a 50 MB L2 cache).

Down the hall sits the walk-in freezer (**HBM3**, 80 GB). Every ingredient for your 32B-parameter recipe lives in that freezer. And connecting the freezer to the kitchen is a single narrow hallway (**the HBM memory bus**, 3.35 TB/s) with one busboy sprinting back and forth.

Now compare the two phases of LLM inference inside this kitchen:

- **Prefill is catering a banquet for 2,000 guests.** The busboy hauls out a giant crate of beef (`W`). All 1,000 chefs swarm it, slicing 2,000 portions from that single crate before the busboy even has to make another trip. Every knife is flying. The kitchen is **compute-bound**.
- **Single-user decode is cooking one single-serve appetizer from a 64-gigabyte pantry.** The busboy sprints down the hallway, drags out an entire 100-pound wheel of Parmesan, lets one chef shave a single flake onto a plate, hauls the wheel back out of the way, and runs for the next ingredient. Nine hundred and ninety-nine chefs stand around checking their watches. The kitchen is **memory-bandwidth-bound**.

Notice something crucial about the H100's actual chip layout that makes this metaphor painfully literal.

| Memory Tier (H100 SXM5) | Capacity | Aggregate Bandwidth | Approx. Read Latency | Role in the Kitchen |
| :--- | :--- | :--- | :--- | :--- |
| **Register File** (SRAM, on-die) | ~33 MB (256 KB × 132 SMs) | Highest (direct to cores) | ~1 cycle | The chef's hands |
| **L1 / Shared Memory** (SRAM, on-die) | ~33 MB (256 KB × 132 SMs) | ~33 TB/s | ~29 cycles | The cutting board |
| **L2 Cache** (SRAM, on-die) | 50 MB (shared across die) | ~12 TB/s | ~263 cycles | The pass-through shelf |
| **HBM3** (DRAM, 5 stacks off-die) | 80 GB | 3.35 TB/s | ~479 cycles | The walk-in freezer |

Why doesn't NVIDIA just build an 80-gigabyte cutting board out of SRAM and abolish the hallway? Physics and real estate. An SRAM bit takes six transistors and sits flat on the logic die—the H100's 50 MB L2 cache alone burns roughly 2.5 billion transistors just for storage cells, and SRAM density barely shrinks anymore between leading-edge process nodes. DRAM (the technology inside HBM stacks) needs only one transistor and one tiny leaky capacitor per bit, stacked vertically in high-density towers right next to the GPU die. You get 700× more capacity than all the chip's SRAM combined—at roughly one-tenth the bandwidth of on-chip shared memory.

Because the H100's shared-memory cutting board holds ~33 MB while even a small 8B BF16 model weighs 16 GB, the chip can hold roughly **one five-hundredth** of the model at any instant. To generate a single word, the on-chip SRAM has to fill and flush hundreds of times to stream the entire model past the Tensor Cores once.

---

## The Roofline: One Chart That Explains Every Chip

In 2009, three UC Berkeley computer architects—Samuel Williams, Andrew Waterman, and David Patterson—published a paper in *Communications of the ACM* with a wonderfully blunt title: *"Roofline: An Insightful Visual Performance Model for Multicore Architectures."*

Their idea was so simple it fits on the back of a receipt, yet it explains almost every performance mystery in deep learning.

Define one number for any kernel or operation you want to run: **Arithmetic Intensity** ($I$), measured in **FLOPs per byte** transferred from main memory (HBM):

$$I = \frac{\text{Total FLOPs Executed}}{\text{Total Bytes Read from and Written to HBM}}$$

Now ask: what is the fastest attainable speed (in TFLOPS) on a chip with peak compute $C_{\text{peak}}$ and memory bandwidth $B_{\text{HBM}}$? It is simply the minimum of two ceilings:

$$\text{Attainable TFLOPS} = \min\!\left(C_{\text{peak}},\; I \times B_{\text{HBM}}\right)$$

Plot that on a log-log chart—Arithmetic Intensity on the horizontal axis, Attainable TFLOPS on the vertical axis—and you get the shape of a house roof: a slanted slope on the left (the **memory-bandwidth roof**) that climbs linearly until it hits a flat plateau on the right (the **compute roof**).

```text
Attainable
TFLOPS
(log scale)
  ^
  |                                    Compute Roof (989 TFLOPS BF16)
989|                        .-----------------------------------------
  |                       /  ^
  |                      /   | Ridge Point (~295 FLOPs/byte)
  |                     /    |
  |     Memory Roof    /     |       [Prefill / Large Batch]
  |    (3.35 TB/s)    /      |        Compute-Bound
  |                  /       |
  |                 /        |
  |  * Decode(B=1) /         |
  |  (1 FLOP/B,   /          |
  |   3.35 TF)   /           |
  +-------------+------------+----------------------------------------->
               1            295               2048      Arithmetic Intensity
            (GEMV)      (Ridge Point)        (GEMM)       (FLOPs / Byte)
```

The corner where the slanted wall meets the flat roof is the **ridge point** (also called the chip's **ops:byte ratio** or **machine balance**):

$$\text{Ridge Point} = \frac{C_{\text{peak}}}{B_{\text{HBM}}}$$

For an H100 SXM5 running BF16 math:

$$\text{Ridge Point}_{\text{H100, BF16}} = \frac{989 \text{ TFLOPS}}{3.35 \text{ TB/s}} \approx 295 \text{ FLOPs/byte}$$

That single number—**295**—is the price of admission to the flat roof. If your operation does fewer than 295 floating-point operations for every byte it fetches from HBM, you are stuck on the left slope. You can double the chip's clock speed, double its Tensor Cores, or pray to the compiler gods, and your wall-clock speed will not budge by a microsecond.

Worse, look what happens when you switch from BF16 to FP8 on the exact same H100: compute doubles to 1,979 TFLOPS while HBM bandwidth stays 3.35 TB/s, pushing the ridge point up to **591 FLOPs/byte**. And look across four generations of NVIDIA data center silicon:

| GPU (SXM Form Factor) | Year | Peak Dense Compute | HBM Capacity & Bandwidth | Ridge Point (FLOPs/byte) |
| :--- | :--- | :--- | :--- | :--- |
| **V100** (Volta) | 2017 | 125 TFLOPS (FP16) | 16–32 GB HBM2 @ 0.90 TB/s | **139** (FP16) |
| **A100** (Ampere) | 2020 | 312 TFLOPS (BF16) | 80 GB HBM2e @ 2.04 TB/s | **153** (BF16) |
| **H100** (Hopper) | 2022 | 989 TFLOPS (BF16) / 1,979 (FP8) | 80 GB HBM3 @ 3.35 TB/s | **295** (BF16) / **591** (FP8) |
| **B200** (Blackwell) | 2024–25 | 2,250 (BF16) / 4,500 (FP8) / 9,000 (FP4) | 180 GB HBM3e @ ~7.7–8.0 TB/s | **~281** (BF16) / **~563** (FP8) / **~1,125** (FP4) |

Look closely at the bottom row. From the V100 in 2017 to the Blackwell B200 in 2025, peak low-precision Tensor Core compute surged **72×** (from 125 TFLOPS FP16 to 9,000 TFLOPS FP4). Over those same eight years, memory bandwidth grew only **~8.9×** (from 0.90 TB/s to 8.0 TB/s).

Every time hardware architects shrink the precision or cram more Tensor Cores onto a die, the compute roof rockets skyward while the memory hallway widens at a crawl.

> [!NOTE]
> **Historical Detour — A Thirty-Year-Old Warning**
>
> Back in 1995, William Wulf and Sally McKee at the University of Virginia wrote a short, cranky four-page essay in *ACM SIGARCH Computer Architecture News* called *"Hitting the Memory Wall: Implications of the Obvious."* Microprocessor speed was jumping roughly 50% per year while DRAM improved at a sluggish ~7%. You didn't need a PhD to extrapolate two diverging exponentials: eventually, chips would spend almost their entire lives waiting for memory, and raw arithmetic speed would stop mattering.
>
> Three decades later, a 2024 *IEEE Micro* study by Amir Gholami and colleagues (*"AI and Memory Wall"*) ran the numbers on twenty years of AI hardware. Peak server FLOPs had scaled **~3.0× every two years** (roughly 60,000× overall). DRAM bandwidth had scaled only **~1.6× every two years** (~100× overall). Interconnect bandwidth between chips fared even worse: **~1.4× every two years** (~30× overall). Wulf and McKee weren't just right about 1990s CPUs—they accidentally wrote the economic blueprint of the 2020s AI datacenter.

---

## How Google's PaLM Team Put This on the Map

In November 2022—just weeks before ChatGPT turned LLM inference into a global infrastructure headache—Reiner Pope, Sholto Douglas, and colleagues at Google published *"Efficiently Scaling Transformer Inference."* They were trying to serve **PaLM 540B**, a dense model so huge it couldn't fit within an order of magnitude of a single accelerator's memory.

Their paper laid bare the brutal physics that every inference team has lived by since. At low batch sizes on TPU v4 hardware, PaLM 540B's decode phase was utterly memory-bandwidth-bound; they had to shard the weights across dozens of chips just to pool enough aggregate HBM bandwidth to hit a snappy **29 milliseconds per token** (~34 tok/s). Yet when they cranked the batch size up to serve hundreds of concurrent requests, the exact same hardware shot up to **76% Model FLOPs Utilization (MFU)**.

Why? Because **batching is the legal cheat code for arithmetic intensity**.

Go back to our Kitchen with a One-Lane Hallway. Suppose instead of cooking for 1 customer, you have $B$ customers waiting for their next token at the exact same millisecond.

Your busboy still hauls the exact same 64 GB of weights out of the HBM freezer **once**. Only now, instead of multiplying each weight by 1 token vector, the Tensor Cores multiply that same loaded weight against **$B$ different users' token vectors** before discarding it.

Let's check the math for a BF16 linear layer (2 bytes per parameter, 2 FLOPs per parameter per user):

$$I_{\text{decode}}(B) \approx \frac{2 \cdot B \cdot P}{2 \cdot P} = B \text{ FLOPs/byte}$$

Pause and appreciate how clean that rule of thumb is.

- In **BF16 (2 bytes/param)**, the arithmetic intensity of weight-matrix decode is roughly **$B$ FLOPs/byte**. To reach the H100's ridge point of ~295 FLOPs/byte, you need a batch size of roughly **$B \approx 295$ concurrent tokens**!
- In **FP8 (1 byte/param)**, each parameter takes half as many bytes, so intensity is **$2B$ FLOPs/byte**—and since the H100's FP8 ridge point also doubles to ~591 FLOPs/byte, you *still* need **$B \approx 295$** to saturate FP8 Tensor Cores! (Though wait—your single-user latency *does* cut in half in FP8, because you only move half as many bytes across the hallway! That is why quantization is a decode speed multiplier even when batch size is 1.)

```mermaid
flowchart LR
    A["Single User Decode (B = 1)"] -->|"1 FLOP/byte << 295"| B["Memory-Bound: Latency = Weights / HBM Bandwidth"]
    C["Batched Decode (B = 64)"] -->|"64 FLOPs/byte < 295"| D["Still Memory-Bound: ~64x Throughput, Nearly Same Latency!"]
    E["Large Batch or Prefill (B >= 295)"] -->|"B >= Ridge Point"| F["Compute-Bound: Tensor Cores Saturated, Latency Now Scales with B"]
```

Read that middle arrow twice. It is the single most counterintuitive economic fact in LLM serving:

Serving **64 users at once** takes almost the **same wall-clock milliseconds per token** as serving **1 user alone**—assuming you don't run out of VRAM for their KV caches. Because you were sitting way down on the left slope of the roofline, the extra 63 users ride almost for free on the weight bytes you were already paying to fetch.

Every modern inference engine—vLLM, SGLang, TensorRT-LLM—is essentially an elaborate machine built around one obsession: **how do we pack enough concurrent tokens onto the GPU to climb the left slope of the roofline without exploding VRAM or stalling interactive latency?**

(And as you'll see in Chapter 5, there is a catch: while weights are shared across all $B$ users, each user's **KV cache** is *not* shared. As conversations grow long, reading $B$ separate KV caches from HBM adds a second traffic jam that pushes you right back down the memory slope.)

---

## Back-of-the-Envelope Lab: Pricing a 70B Model on a Napkin

Before we leave the machine room, let's put the roofline to work. Grab a metaphorical napkin and answer three questions that show up in real architecture reviews every week.

**Setup:** You want to serve a **70-billion-parameter dense model** (Llama 3 70B class) with minimal context length (so we can ignore KV cache traffic for a moment and isolate the weight ceiling).

### Question 1: Can you run it in BF16 on one H100 SXM5 (80 GB, 3.35 TB/s)?
- **Weight footprint:** $70 \times 10^9 \times 2 \text{ bytes} = 140 \text{ GB}$.
- **Verdict:** Doesn't even fit! You immediately hit the **capacity wall** before the bandwidth wall. You have three realistic paths:
  1. **Shard across 2× H100 SXM5s** (160 GB total VRAM, 6.70 TB/s aggregate HBM3):
     $$\text{Ceiling} = \frac{6{,}700 \text{ GB/s}}{140 \text{ GB}} \approx \mathbf{47.9 \text{ tok/s}}$$
     *(Real-world single-user speed after NVLink AllReduce syncs and ~80% HBM efficiency: roughly **34–40 tok/s**.)*
  2. **Move to 1× NVIDIA H200** (141 GB HBM3e, 4.8 TB/s) — wait: 140 GB of weights leaves only ~1 GB for activations, CUDA workspace, and KV cache! Practically dead on arrival in BF16. You need **1× B200** (180 GB HBM3e; using DGX B200's 8.0 TB/s spec):
     $$\text{Ceiling}_{\text{B200, BF16}} = \frac{8{,}000 \text{ GB/s}}{140 \text{ GB}} \approx \mathbf{57.1 \text{ tok/s}}$$
  3. **Quantize to FP8 (1 byte/param = 70 GB) on 1× H100 SXM5** (80 GB, 3.35 TB/s, leaving 10 GB for KV cache and workspace):
     $$\text{Ceiling}_{\text{H100, FP8}} = \frac{3{,}350 \text{ GB/s}}{70 \text{ GB}} \approx \mathbf{47.9 \text{ tok/s}}$$

Look at Option 1 vs. Option 3: **one H100 running FP8 has the exact same theoretical decode bandwidth ceiling (47.9 tok/s) as two H100s running BF16**—at half the hardware bill and zero inter-GPU NVLink communication latency.

### Question 2: What if you quantize that 70B model to 4-bit (NVFP4, 0.5 bytes/param) on 1× Blackwell B200?
- **Weight footprint:** $70 \times 10^9 \times 0.5 \text{ bytes} = 35 \text{ GB}$ (plus ~10% overhead for block scales → ~38.5 GB).
- **Bandwidth ceiling (at 8.0 TB/s):** $\frac{8{,}000 \text{ GB/s}}{38.5 \text{ GB}} \approx \mathbf{208 \text{ tok/s}}$!
- **Wait—what about the compute ceiling?** At 9,000 TFLOPS FP4, compute alone could do $\frac{9{,}000}{0.14} \approx 64{,}285 \text{ tok/s}$. Even at 208 tokens per second, a single user is still leaving **99.7% of the B200's FP4 Tensor Cores unused**.

### Question 3: Try This Yourself — When does batching finally saturate that B200 in FP4?
Don't peek—do it in your head first:
- In FP4 (0.5 bytes/param), each parameter gives you $2 \text{ FLOPs} / 0.5 \text{ bytes} = 4 \text{ FLOPs/byte}$ per user.
- The B200's FP4 ridge point is $9{,}000 \text{ TFLOPS} / 8.0 \text{ TB/s} = 1{,}125 \text{ FLOPs/byte}$.
- Divide: $1{,}125 / 4 \approx \mathbf{281 \text{ concurrent users}}$!

Until you have nearly 300 requests decoding simultaneously (ignoring KV cache traffic), that 1,000-watt Blackwell chip is *still* waiting on the hallway.

---

## The Master Map of the Rest of This Book

Every chapter ahead of you is an attack on one of the two variables in that roofline equation—either shrinking the **denominator** (bytes moved per token) or boosting the **numerator** (useful work done per byte moved):

- **Want fewer tokens to begin with?** Shrink sequence length with smarter vocabularies (Chapter 2) and cut wasted elementwise memory trips inside each transformer block (Chapter 3).
- **Tired of bouncing giant attention matrices back to HBM?** Tile them onto the 33 MB SRAM cutting board with FlashAttention (Chapter 4).
- **Drowning in KV cache bytes as context grows?** Compress them with GQA and MLA (Chapter 5), or swap most full-attention layers for fixed-size recurrent states (Chapter 6).
- **Tired of reading 671B weights for every `"the"`?** Only wake up 37B of them with Mixture of Experts (Chapter 7).
- **Want to haul half or a quarter as many bytes per weight?** Drop from BF16 to FP8 and NVFP4 (Chapter 9).
- **Want to climb the roofline with huge batches without OOMing or stalling users?** Bring OS virtual memory to KV caches (Chapter 11), split prefill and decode onto separate GPUs (Chapter 12), and guess 5 tokens ahead so verification rides free on the weight read (Chapter 13).

Nothing in modern LLM engineering is random. It is all byte-accounting.

---

## On One Napkin: Chapter 1 Cheat Sheet

- **The Core Law:** LLM prefill is **compute-bound** (matrix-matrix multiply, high weight reuse); single-user decode is **memory-bandwidth-bound** (matrix-vector multiply, reading every weight once per token).
- **The Mental Model:** *The Kitchen with a One-Lane Hallway* — 528+ Tensor Core chefs trapped behind an HBM hallway running at 3.35–8.0 TB/s.
- **The Roofline Formula:** $\text{Speed} = \min(C_{\text{peak}},\; I \times B_{\text{HBM}})$, where Arithmetic Intensity $I = \text{FLOPs} / \text{Bytes}$ and the **Ridge Point** $= C_{\text{peak}} / B_{\text{HBM}}$ (~295 FLOPs/byte for H100 BF16; ~1,125 for B200 FP4).
- **The 15-Second Napkin Estimate (Single-User Decode Ceiling):**
  $$\text{Max tok/s} \approx \frac{\text{Aggregate HBM Bandwidth (GB/s)}}{\text{Active Model Weights (GB)} + \text{KV Cache Read (GB)}}$$
  *(Multiply by ~0.75–0.85 for realistic production single-stream speed.)*
- **The Batching Rule:** In BF16, decode arithmetic intensity scales roughly as $B$ FLOPs/byte. Serving 32–64 users at once costs nearly the same latency per token as serving 1 user—until you hit VRAM limits or cross the ridge point (~280–300 tokens).

---

*Next up: before a single byte ever hits a Tensor Core, your raw text has to survive the shipping container yard. In Chapter 2, we look at why tokenization blinds million-dollar models to the letters inside `"strawberry"`—and why growing a vocabulary from 32K to 256K quietly rewrites your GPU's memory budget.*
