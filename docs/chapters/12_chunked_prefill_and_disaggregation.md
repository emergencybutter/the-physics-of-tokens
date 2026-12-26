# Chapter 12: Splitting the Brain (Chunked Prefill & Disaggregated Serving)

> *"Prefill wants a forklift. Decode wants an express lane. Put them in the same aisle and everybody gets stuck."*
> — Why modern serving clusters split one model into two separate GPU pools

*In which a single 64,000-token prompt freezes 100 other users' chat streams for two full seconds, chunked prefill tames the interference on a single node, and production fleets like DistServe, Mooncake, and vLLM physically tear prefill and decode apart across separate racks.*

---

## The Two-Second Freeze

Your vLLM server from Chapter 11 is humming along beautifully. Sixty users are streaming crisp replies at 45 tokens per second—one token popping onto their screens every **22 milliseconds** (smooth, fluid reading speed).

Then User #61 pastes a 32,000-token codebase and asks for a security review.

Instantly, **all 60 other users' screens freeze solid for 1.8 seconds**. Nobody gets a single word while the GPU chews through User #61's giant prefill. Then, the moment User #61's first token pops out, all 60 streams jolt back to life—until User #62 submits another long prompt and freezes everyone again.

Welcome to **Prefill–Decode Interference**—the direct, painful collision of the two hardware personalities we uncovered all the way back in Chapter 1.

To diagnose production serving properly, engineers track **three** hard Service-Level Objectives (SLOs), not just raw throughput:

1. **TTFT (Time-to-First-Token):** How long you stare at a blank screen before the very first word appears. Dominated by **Prefill** (compute-bound!).
2. **ITL / TPOT (Inter-Token Latency / Time-Per-Output-Token):** The smooth gap between consecutive words while streaming (e.g., < 30–50 ms/token). Dominated by **Decode** (memory-bandwidth-bound!).
3. **Goodput:** The number of requests per second that satisfy **both** your TTFT SLO *and* your ITL SLO simultaneously! (Raw tokens/sec is a vanity metric if half your users suffered two-second stutters.)

When you run both prefill and decode on the exact same GPU (**colocated serving**), TTFT and ITL go straight to war:
- Prioritize incoming prefills → TTFT looks great, but every giant prefill stalls ongoing decodes and blows up ITL (**prefill-blocks-decode**).
- Prioritize ongoing decodes → smooth ITL, but new users wait forever in queue and TTFT explodes.
- Worse, prefill and decode even want **different parallelism strategies**! A massive 32K prefill saturates a single GPU (or small `TP`) with near-100% compute utilization; decode wants huge aggregate HBM bandwidth and large batches (wide `TP` or wide `EP` on MoE!). Forcing both onto one GPU configuration makes *both* phases suboptimal.

---

## Fix #1: The Express Checkout with Bite-Sized Crates (Chunked Prefill)

In July 2024 (**OSDI 2024**), Amey Agrawal and colleagues at Microsoft Research and Georgia Tech introduced **Sarathi-Serve** (*"Taming Throughput-Latency Tradeoff in LLM Inference"*), bringing **Chunked Prefill** and **stall-free batching** to every major serving engine (now on by default in modern vLLM and SGLang!).

Think of **the Express Checkout vs. The Bulk Freight Dock**.

Suppose a customer shows up at a grocery checkout with a forklift carrying 32,000 cans of soup (a giant prefill), while 60 shoppers are standing in line holding one stick of gum each (60 decode tokens).

Naive serving lets the forklift unload all 32,000 cans before scanning a single stick of gum. **Chunked Prefill** says: **never unload 32,000 cans at once!** Slice that giant prompt into bite-sized chunks (say, **512 tokens** per chunk), and piggyback **one 512-token prefill chunk** onto the exact same forward pass alongside the **60 active decode tokens**!

```text
  NAIVE COLOCATED (Decode freezes during long prefill!):
  [Dec 60][Dec 60][────── 32K PREFILL (1,800 ms FREEZE!) ──────][Dec 61][Dec 61]
                  ▲ All 60 users stall here!

  CHUNKED PREFILL (Sarathi-Serve — stall-free hybrid batches!):
  [Dec 60 + Pre 512][Dec 60 + Pre 512][Dec 60 + Pre 512] ... [Dec 61]
   └─ ~35 ms each! Smooth streaming for all 60 users, AND Tensor Cores stay fed!
```

Pause and admire the **Chapter 1 Roofline genius** hiding inside Chunked Prefill:
- Remember, 60 decode tokens alone sit way down on the left slope of the H100 roofline (`60 FLOPs/byte << 295 FLOPs/byte`), leaving 80% of the Tensor Cores idle while streaming the model weights!
- Piggyback **512 prefill tokens** onto that exact same forward pass (`60 + 512 = 572` tokens total!), and those 512 prefill tokens **ride along on the exact same weight read** while soaking up all the idle Tensor Core cycles!
- Every hybrid step runs at a crisp, predictable ~30–45 ms: ongoing users see smooth, stutter-free streaming, **and** the GPU finally reaches high compute utilization! In Sarathi-Serve's OSDI 2024 evaluation, chunked prefill boosted serving capacity **2.6× to 5.6×** under strict tail-latency SLOs.

Wait—if Chunked Prefill is so clever, why doesn't everyone stop there?

Look closely at two remaining cracks under heavy production traffic:
1. **Repeated KV cache reads during long chunked prefills:** When you chop a 32K prompt into 64 chunks of 512 tokens, Chunk #64 still has to read the KV cache of Chunks #1–63 from HBM—multiplying prefill KV memory reads!
2. **You still can't tune hardware separately!** On a massive 671B MoE like DeepSeek-V3, **prefill** runs fastest with small Tensor Parallelism / small Expert Parallelism (high compute density), whereas **decode** wants massive **Wide Expert Parallelism** (e.g., 32–64 GPUs pooling huge HBM bandwidth for large decode batches). Colocating them forces a painful compromise.

---

## Fix #2: Splitting the Brain Across Two Buildings (Disaggregated Serving)

If traffic is heavy enough, the grocery store stops trying to share one checkout lane at all: **put the Bulk Freight Dock in Building A and the Express Checkout in Building B, connected by a high-speed conveyor belt!**

That is **Disaggregated Prefill–Decode Serving**, pioneered in 2024–2025 by **DistServe** (Zhong et al., OSDI 2024), **Splitwise** (Patel et al., ISCA 2024), and Moonshot AI's production **Mooncake** platform powering Kimi (Qin et al., USENIX FAST 2025)—and now a core production architecture in vLLM, SGLang, and NVIDIA Dynamo.

Here is how a disaggregated serving cluster works:

1. **Pool P (Prefill Nodes):** Dedicated GPU servers tuned purely for **TTFT** and compute saturation (running aggressive compute-bound GEMMs, smaller parallelism groups, high-compute chips). When a user's prompt arrives, a router picks a Prefill node (ideally one that already has a warm **prefix cache hit**!).
2. **The Conveyor Belt (KV Cache Transfer over RDMA / NVLink):** The instant Pool P finishes computing the prompt's KV cache and outputs Token #1, it **streams that request's KV cache blocks directly GPU-to-GPU** over high-speed **InfiniBand RDMA** (or NVLink inside an NVL72 rack, via transfer libraries like **NIXL**, **Mooncake Transfer Engine**, or **LMCache**) straight into a Decode node's HBM—bypassing the CPU completely!
3. **Pool D (Decode Nodes):** Dedicated GPU servers tuned purely for **ITL**, massive memory bandwidth, and huge batched decode (e.g., wide Expert Parallelism for MoE, FP8 KV caches, speculative decoding). Pool D **never runs a single giant prefill**, so its inter-token latency stays flat as a ruler!
4. **Independent Autoscaling (the `P:D` Ratio):** Traffic shifts at 9 AM from short-prompt reasoning queries (heavy decode → scale up Pool D, say `1P : 4D`) to giant RAG document uploads (heavy prefill → scale up Pool P, say `3P : 1D`)! You scale compute capacity and memory-bandwidth capacity **independently**.

```mermaid
flowchart LR
    U["Client Prompt (Raw Text)"] --> FE["CPU-Only Frontend (/render): Tokenization & Parsing"]
    FE -->|"Token IDs Only"| P["POOL P: Prefill GPUs (Compute-Tuned -> Fast TTFT)"]
    P -->|"Token #1 -> Stream to User"| U
    P ==>|"Direct GPU-to-GPU KV Transfer (NVLink / 400G RDMA)"| D["POOL D: Decode GPUs (Bandwidth-Tuned -> Flat ITL)"]
    D -->|"Tokens #2..N -> Stream to User"| FE
```

Notice that extra box on the far left of the diagram—**CPU-only frontend tokenization**! As the vLLM team highlighted in their 2026 disaggregated serving guide, a single monolithic server actually mixes *three* conflicting jobs: prefill, decode, and heavy CPU work (regex tokenization, Jinja chat templates, tool-call JSON parsing, detokenization). At 10,000 tokens/sec, Python CPU overhead can starve an H100! Modern production stacks peel `/render` and `/derender` completely onto cheap CPU pods so expensive GPU nodes speak **pure integer token IDs**.

---

## Back-of-the-Envelope Lab: Is the KV Conveyor Belt Fast Enough?

Disaggregated serving hinges on one physical question: **does transferring the KV cache over the network take longer than the time you saved?**

Let's run the exact byte math across two real models for a **16,384-token** prompt over a single **400 Gbps InfiniBand RDMA NIC** (`50 GB/s` line rate, ~`40 GB/s` realistic sustained throughput):

### Case 1: Classic 70B Dense Model with GQA-8 (Llama 3 70B in BF16)
- KV cache per token (Chapter 5): **327.7 KB/token**.
- Total KV cache for 16,384 tokens: $16{,}384 \times 327.7 \text{ KB} = \mathbf{5.37 \text{ GB}}$.
- Network transfer time at 40 GB/s: $\frac{5.37 \text{ GB}}{40 \text{ GB/s}} = \mathbf{134 \text{ milliseconds}}$!
- *(Notice: you can hide most of those 134 ms via **layer-wise pipelined transfer**—start shipping Layer 1's KV cache over RDMA the instant Layer 1 finishes prefill while the GPU is still computing Layers 2 through 80!)*

### Case 2: DeepSeek-V3 (671B MoE with MLA in FP8!)
- KV cache per token in FP8 (half of Chapter 5's 70.3 KB BF16): **~35.2 KB/token**.
- Total KV cache for 16,384 tokens: $16{,}384 \times 35.2 \text{ KB} = \mathbf{576 \text{ MB}}$ (**nearly 10× smaller than Llama 3 70B!**).
- Network transfer time at 40 GB/s: $\frac{0.576 \text{ GB}}{40 \text{ GB/s}} = \mathbf{14.4 \text{ milliseconds}}$—less than *half a single decode step*!

**Try This Yourself — Spot the Co-Design Lesson:**
On a 10 Gbps office Ethernet link (`1.25 GB/s`), shipping Llama 3 70B's 5.37 GB KV cache would take **4.3 seconds**—completely killing disaggregation! Disaggregated serving *only* flies when you pair **fast interconnects** (400G/800G RDMA or Blackwell NVLink) with **compact KV architectures** (GQA, FP8 KV, MLA, or Chapter 6's 3:1 Hybrid Attention). Everything connects back to bytes on the wire.

---

## On One Napkin: Chapter 12 Cheat Sheet

- **The Serving Triangle:** Optimize **Goodput**—hitting both **TTFT** (prefill) and **ITL** (decode) SLOs simultaneously.
- **The Mental Model:** *The Express Checkout vs. The Bulk Freight Dock* — never trap 1-token gum buyers behind a 32,000-token forklift.
- **When to Use What:**
  - **Chunked Prefill (Sarathi-Serve):** Best default for single-node / moderate fleets; slices long prompts into ~512-token bites piggybacked onto decode batches so Tensor Cores stay busy with zero decode stalls.
  - **Disaggregated Serving (DistServe / Mooncake / vLLM):** Best for large-scale clusters, long contexts, and giant MoEs; splits Prefill (Pool P), Decode (Pool D), and CPU tokenization (`/render`), shipping KV blocks GPU-to-GPU over RDMA/NVLink so each pool scales independently.

---

*We have reached the final frontier of modern LLM engineering. You have compressed the KV cache by 93%, quantized to 4-bit microscaled floats, paged memory with OS virtual blocks, and split prefill and decode onto separate racks. Yet for a single user reading a reasoning model's output, you STILL hit Chapter 1's ultimate physics wall: autoregressive generation produces only ONE token per full weight sweep. Is there a legal way to break serial time and output 3 to 6 tokens per forward pass with mathematically **identical** output? Turn to our finale—Chapter 13: Cheating Serial Time.*
