# Chapter 8: Training at Cluster Scale (Parallelism, Scaling Laws & Hardware Survival)

> *"At 16,384 GPUs, hardware failure is not an edge case. It is a cron job running every three hours."*
> — The lesson of Meta's Llama 3 405B training log

*In which we discover why training a 405B model takes over 6 terabytes of RAM, why Meta deliberately "violated" Chinchilla scaling laws by 90× on Llama 3 8B, how 5D parallelism maps directly onto four physical cable speeds, and how a 16,384-GPU cluster survived 419 crashes in 54 days.*

---

## One Crash Every Three Hours

In July 2024, Meta published *"The Llama 3 Herd of Models"* and included a table that made every distributed-systems engineer sit straight up in their chair: **Table 5**, a brutally honest 54-day autopsy of pre-training **Llama 3 405B** across **16,384 NVIDIA H100 GPUs**.

Over those 54 days, the training job suffered **466 interruptions**—47 planned maintenance stops and **419 unexpected crashes**. That is an unplanned cluster-wide halt roughly **once every three hours**, day and night, for nearly two months straight.

Look at what killed the job:
- **~78% were hardware failures:** **148 faulty GPUs**, **72 HBM3 memory failures**, plus bad network switches, optical transceivers, SSDs, and server motherboards.
- **Environmental physics crept in:** Midday datacenter ambient temperature swings nudged GPU clock frequencies (DVFS), causing a measurable **1–2% diurnal wave** in training throughput.
- **Grid-level shockwaves:** When 16,384 H100s simultaneously hit a checkpoint barrier or resumed from a restart, collective power draw swung by **tens of megawatts in milliseconds**—threatening to trip the datacenter's power grid!

And remember why one bad GPU stops all 16,384: synchronous distributed training runs in lockstep. If GPU #11,402 hangs on a flaky HBM3 bit, the other 16,383 GPUs sit frozen at the next gradient synchronization barrier burning \$40,000 an hour until the bad node is detected, evicted, replaced, and the run rolls back to its latest checkpoint.

Yet despite crashing 419 times in 54 days, Meta's infrastructure kept **effective training time above 90%**, and only **3** of those 419 failures required heavy manual engineer intervention!

To understand how frontier labs pull off that feat—and how they decide *how big* a model to train in the first place—you have to understand three pillars: **Scaling Laws**, **Training Memory Math**, and **The Four Speed Zones of 5D Parallelism**.

---

## Scaling Laws: Why Chinchilla Was Right—and Why Everyone "Broke" It

Before you rent 16,384 GPUs for two months, you face a \$50-million question: given a fixed compute budget $C$ (in total FLOPs), should you train a **huge model** on a **small dataset**, or a **smaller model** on a **massive dataset**?

First, a quick napkin formula every training engineer memorizes (**Kaplan et al., 2020**): one forward + backward training pass over 1 token through a dense model of $N$ parameters costs approximately:

$$\text{Training FLOPs} \approx 6 \cdot N \cdot D$$

*(Why `6`? Forward pass is `2N` FLOPs per token—1 multiply + 1 add per weight, from Chapter 1. Backward pass computes two gradients per weight—gradient w.r.t. activations `2N` and gradient w.r.t. weights `2N`—adding `4N`. Total: `2N + 4N = 6N` FLOPs per token!)*

In March 2022, Jordan Hoffmann and colleagues at DeepMind published the landmark **Chinchilla** paper (*"Training Compute-Optimal Large Language Models"*). Earlier models (like GPT-3 175B on 300B tokens, or DeepMind's own Gopher 280B on 300B tokens) had been wildly **under-trained**. Hoffmann et al. proved that to minimize training loss for a fixed training FLOP budget, you should scale parameters $N$ and training tokens $D$ equally—at a golden ratio of roughly **20 tokens per parameter**:

$$D_{\text{Chinchilla}} \approx 20 \cdot N$$

Their 70B **Chinchilla** model trained on **1.4 trillion tokens** crushed the 4× larger 280B Gopher model at the exact same training compute—and was 4× cheaper to serve!

Then, two years later, Meta trained **Llama 3 8B** not on $20 \times 8\text{B} = 160\text{B}$ tokens, but on **15 trillion tokens**—nearly **94× past Chinchilla-optimal**!

Did Meta forget how to read the Chinchilla paper? Not for a second.

**Chinchilla optimizes *training* cost. Real businesses pay *inference* cost.**

If you serve an 8B model to 100 million users over two years, your serving GPU bill dwarfs your one-time training bill by 10×–100×. Over-training an 8B model on 15 trillion tokens makes training more expensive once—and gives you an 8B model with the brains of an older 30B–70B model that runs **4× to 8× faster and cheaper on every single user query forever**. Modern labs treat Chinchilla as a lower bound and deliberately **inference-optimal over-train** small and medium models until the loss curve finally flattens out.

---

## Why Training Needs 16 Bytes per Parameter (Not 2)

In Chapter 0, you saw that **serving** Llama 3 8B in BF16 takes **16 GB** of GPU RAM (`2 bytes/parameter`).

Now try **training** that exact same 8B model with the standard **AdamW** optimizer in mixed precision (BF16 compute + FP32 master weights). Count the bytes per parameter—a breakdown made famous by Microsoft's **ZeRO** paper (Rajbhandari et al., 2020):

1. **Model Weights (BF16):** `2 bytes` (for fast forward/backward Tensor Core math).
2. **Gradients (BF16):** `2 bytes` (how much to nudge each weight after backpropagation).
3. **FP32 Master Weights:** `4 bytes` (why keep a 32-bit copy? Because tiny learning-rate updates like `1e-5` get rounded straight to zero in 16-bit BF16!).
4. **AdamW First Moment (momentum, FP32):** `4 bytes` (running average of past gradients).
5. **AdamW Second Moment (variance, FP32):** `4 bytes` (running average of squared gradients).

Add them up: **$2 + 2 + 4 + 4 + 4 = \mathbf{16 \text{ bytes per parameter}}$**—**before** counting a single byte of saved forward-pass activations!

Multiply by **405 billion parameters** (Llama 3 405B):

$$405 \times 10^9 \times 16 \text{ bytes} = \mathbf{6{,}480 \text{ gigabytes} \;(6.48 \text{ TB})}$$

On 80 GB H100s, even *without* activations, the static optimizer state alone requires a minimum of **81 GPUs** just to load into memory!

---

## The Bucket Brigade Across Four Speed Zones (5D Parallelism)

How do you split a 6.48 TB training job across 16,384 GPUs without turning your cluster into a glorified network-waiting simulator?

Picture **the Bucket Brigade Across Four Speed Zones**. A modern AI supercomputer is not a flat grid of equal GPUs—it is a cliff-faced hierarchy of four radically different bandwidth zones:

```text
  SPEED ZONE                 TYPICAL BANDWIDTH (H100 / B200)     WHICH PARALLELISM LIVES HERE?
  ─────────────────────────  ──────────────────────────────────  ───────────────────────────────────────
  Zone 1: On-Chip SRAM       ~33 TB/s                            Fused kernels (FlashAttention, RMSNorm)
     ▼ (10x cliff)
  Zone 2: HBM (1 GPU)        3.35 – 8.0 TB/s                     Single-GPU weights & activations
     ▼ (4x–8x cliff)
  Zone 3: NVLink (8-72 GPUs) 900 – 1,800 GB/s (bidirectional)    TENSOR PARALLELISM (TP) — chattiest!
     ▼ (9x–18x cliff)
  Zone 4: InfiniBand / RoCE  ~50 – 100 GB/s per GPU              PIPELINE (PP), DATA (FSDP/ZeRO),
                                                                 CONTEXT (CP), & EXPERT (EP) PARALLELISM
```

Every single letter in a mysterious cluster config like `TP=8, PP=16, CP=2, DP=64` exists for one physical reason: **put the chattiest communication inside the fastest zone, and never let Tensor Parallelism cross an InfiniBand cable!**

Here are the **five axes of modern parallelism** in plain English:

1. **Tensor Parallelism (TP — Slicing Individual Matrices):** Cut every layer's weight matrices ($W_Q, W_K, W_V$ and $W_{\text{gate}}, W_{\text{up}}, W_{\text{down}}$) horizontally/vertically across **8 GPUs inside one server node**. Every GPU computes 1/8th of the matrix multiply—and twice *per layer* (after Attention and after FFN), all 8 GPUs must run an **AllReduce** to sum their partial results before the next op can begin! Because TP talks **twice every single layer** on the critical path, it *demands* Zone 3's **900+ GB/s NVLink** (hence `TP=8` inside an 8-GPU H100 node—or wider inside Blackwell's 72-GPU NVL72 rack!).
2. **Pipeline Parallelism (PP — Slicing Layers Across Nodes):** Put Layers 1–5 on Node A, Layers 6–10 on Node B, … Layers 76–80 on Node P. Now nodes only pass one tiny activation tensor across Zone 4 InfiniBand once every 5 layers! The classic PP enemy is the **pipeline bubble** (GPUs sitting idle at the start and end of each batch waiting for upstream layers). Modern schedules—**1F1B (one forward, one backward)**, **Zero-Bubble PP**, and **DeepSeek-V3's DualPipe** (which feeds micro-batches from *both ends* of the pipeline simultaneously, cleanly hiding cross-node MoE All-to-All communication right behind active forward/backward compute!)—squash the pipeline bubble near zero.
3. **Data Parallelism & FSDP / ZeRO (Slicing the Batch—and Sharding Optimizer States):** Replicate the model across `DP` independent groups, feed each replica a different slice of training documents, and average their gradients at the end of each step. With **ZeRO / PyTorch FSDP (Fully Sharded Data Parallel)**, instead of every GPU wasting 16 bytes/param storing a full redundant copy of AdamW optimizer states, you **shard** those 16 bytes evenly across all `DP` replicas and `AllGather` weights just-in-time right before each layer runs!
4. **Context Parallelism (CP — Slicing Ultra-Long Sequences):** When training at 128K+ context length, even one single document's activations blow past 80 GB. Context Parallelism (**Ring Attention**, Liu et al., 2023) chops the 128K sequence into chunks across GPUs and passes KV blocks around a ring asynchronously while FlashAttention computes on the current chunk!
5. **Expert Parallelism (EP — Slicing MoE Experts):** Dedicated to Chapter 7's MoE models—park Experts 0–3 on GPU 0, Experts 4–7 on GPU 1, etc., and dispatch tokens via **All-to-All** routing (capped by Node-Limited Routing so InfiniBand doesn't melt!).

---

## MFU and the Art of Surviving Hardware Chaos

How do cluster engineers grade whether their 5D parallelism setup is actually working—or secretly burning half the electricity waiting on cables?

One merciless scorecard: **MFU (Model FLOPs Utilization)**, introduced in Google's PaLM paper (Chowdhery et al., 2022):

$$\text{MFU} = \frac{\text{Observed Model FLOPs/sec (using } 6ND \text{)}}{\text{Hardware Peak Dense TFLOPS} \times \text{Num GPUs}}$$

- **< 25% MFU:** Something is badly broken (unfused ops, TP spilling over InfiniBand, tiny micro-batches, or CPU dataloader starvation).
- **35% – 55% MFU:** Solid world-class territory for 100B–405B dense pre-training on H100 clusters (Meta reported **38–43% MFU** on Llama 3 405B at 16,384 GPUs!).
- **Why not 100%?** FlashAttention backward recomputation, AllReduce/All-to-All communication overhead, pipeline bubbles, RMSNorm/RoPE memory-bound kernels, and checkpoint pauses.

And to keep MFU high when a component dies every three hours, modern clusters rely on three survival weapons:
1. **Asynchronous In-Memory / Local-NVMe Checkpointing:** Never freeze 16,384 GPUs for 10 minutes writing terabytes to remote S3! Copy weights into host CPU RAM asynchronously in seconds while GPUs immediately resume training, then flush to network storage in the background.
2. **Straggler Detection:** One thermally throttled GPU running 15% slow drags *all 16,383 healthy GPUs* down to its speed at every AllReduce barrier. Fleet monitors continuously trace collective-communication wait times to spot and quarantine slow GPUs automatically.
3. **Silent Data Corruption (SDC) Canaries:** The creepiest failure mode at 10,000-GPU scale—a damaged silicon ALU doesn't crash; it quietly flips a bit inside a matrix multiply and injects `NaN`s or corrupts the loss curve! Clusters run continuous quick deterministic matmul checksums on idle or suspect nodes to catch lying chips before they poison a training run.

> [!NOTE]
> **Case Study — DeepSeek-V3's Hardware Co-Design Run (Dec 2024)**
>
> While Llama 3 405B trained dense on 16,384 H100s, DeepSeek-V3 trained a **671B MoE** on **14.8 trillion tokens** using just **2,048 NVIDIA H800 GPUs** (export-restricted chips with *reduced* NVLink bandwidth!) in **2.788 million GPU hours** (under two months: 2.664M pre-training + 119K context extension + 5K post-training). How? Co-designing every layer around the hardware: **MLA** (tiny KV cache), **256-expert MoE** (37B active FLOPs), **FP8 training** (Chapter 9), **DualPipe** (overlapping cross-node All-to-All behind compute), and custom PTX-level communication kernels reserving 20 of 132 SMs purely as dedicated network engines. Result: **zero irrecoverable loss spikes and zero rollbacks** across the entire 14.8T-token run.

---

## Back-of-the-Envelope Lab: Pricing a Training Run in 30 Seconds

**Setup:** Estimate the raw GPU-hours required to pre-train a **70B dense model** on **15 trillion tokens** on an H100 SXM5 cluster (`989 TFLOPS` dense BF16) running at **40% MFU**.

1. **Total training FLOPs ($6ND$):**
   $$6 \times (70 \times 10^9) \times (15 \times 10^{12}) = \mathbf{6.3 \times 10^{24} \text{ FLOPs}}$$
2. **Effective FLOPs/sec per H100 at 40% MFU:**
   $$0.40 \times 989 \times 10^{12} = \mathbf{3.956 \times 10^{14} \text{ FLOPs/sec}}$$
3. **Total GPU-seconds → GPU-hours:**
   $$\frac{6.3 \times 10^{24}}{3.956 \times 10^{14}} \approx 1.59 \times 10^{10} \text{ GPU-sec} \approx \mathbf{4.42 \text{ million H100 GPU-hours}}$$
4. **Try This Yourself — Wall-Clock Time on 4,096 H100s:**
   Divide $4{,}420{,}000 / 4{,}096 \approx 1{,}079 \text{ hours} \approx \mathbf{45 \text{ days}}$ (assuming 100% uptime—add ~10% for crashes/restarts → ~50 days!). And now look why **FP8 training** (doubling peak TFLOPS from 989 → 1,979) and **MoE** (cutting active $N$ from 70B → 37B) slash that 45-day bill dramatically!

---

## On One Napkin: Chapter 8 Cheat Sheet

- **The Training Compute Law:** $\text{FLOPs} \approx 6ND$. Chinchilla says $D \approx 20N$ minimizes *training* cost, but production labs over-train smaller models 50×–100× past Chinchilla to slash *inference* cost forever.
- **The 16-Byte Rule:** Mixed-precision AdamW needs **16 bytes/param** (`2B weights + 2B grads + 4B FP32 master + 8B Adam states`)—meaning a 405B model takes **6.48 TB** before activations.
- **The Mental Model:** *The Bucket Brigade Across Four Speed Zones* — keep chattiest **Tensor Parallelism (`TP=8`)** inside fast NVLink, push **Pipeline (`PP`)**, **Data/FSDP (`DP`)**, **Context (`CP`)**, and **Expert (`EP`)** parallelism across slower InfiniBand, and overlap communication with compute (**DualPipe**).
- **Cluster Reality:** At 16K+ GPUs, failures strike every few hours—high MFU (~40%+) depends just as much on async checkpointing, straggler eviction, and SDC detection as on CUDA kernels.

---

*Look back at that 4.42-million-GPU-hour bill we just computed in BF16—and remember Chapter 1's single-user decode ceiling. Both training FLOPs and inference bandwidth share one brutal multiplier: **how many bits we spend on every single number**. What happens when we throw away half—or three-quarters—of those bits? Turn to Chapter 9: The Art of Losing Precision.*
