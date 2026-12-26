# Chapter 7: The Sparse Bet (Mixture of Experts)

> *"Why pay 671 billion parameters to predict the word `'the'`?"*
> — The premise that took seven years of broken routers to finally make work

*In which we discover how a 671-billion-parameter model pays the compute bill of a 37-billion-parameter one, why early sparse models kept collapsing into two overworked experts, and why Mixture of Experts secretly trades FLOPs for VRAM.*

---

## Waking Up Only 5.5% of the Brain

Walk back into Chapter 3's layer audit for one second. Remember where **81%** of a modern dense transformer's static weights live? Not in attention—in the **Feed-Forward Network (FFN)**, the big memorized-knowledge workshop sitting at Step B of every layer.

In a dense model like Llama 3 70B or 405B, **every single token** activates **100% of those FFN weights**. Whether the model is deriving a tricky integral in quantum electrodynamics or predicting the mundane word `"the"` after `"in"`, the GPU hauls all 140 GB (or 810 GB!) of weights out of HBM and multiplies every single parameter.

Now look at **DeepSeek-V3** (December 2024):
- **Total parameters:** **671 billion**—nearly 1.7× larger than Llama 3 405B.
- **Active parameters per token:** **37 billion**—just **5.5%** of the network!

For any given token passing through one of DeepSeek-V3's 58 sparse layers, **94.5% of the feed-forward weights stay completely asleep**. The GPU doesn't multiply them. On a single-user decode step, it doesn't even read them from HBM!

That is **Mixture of Experts (MoE)**—replacing one monolithic FFN inside each transformer layer with a whole row of smaller parallel FFNs called **experts**, guarded by a tiny learned traffic cop called a **router** (gating network).

If MoE sounds like a shameless free lunch, here is the catch that took the industry seven painful years to solve: **building an MoE is easy; stopping its router from destroying itself is hard.**

---

## The Hospital Triage Desk (How MoE Works—and Why It Used to Collapse)

Picture **the Hospital Triage Desk**.

A **dense model** is a lunatic hospital where, the moment a patient walks in with a stubbed toe, the administrator summons all **256 doctors** on staff into the exam room at once to weigh in. It works—eventually—but payroll and hallway traffic are catastrophic.

An **MoE layer** hires a fast **triage nurse** (the router—just one tiny linear matrix of shape `[d_model, num_experts]`). When a token row $x$ arrives at Step B of Layer 10:

1. The router multiplies $x$ against its small routing matrix, producing **256 affinity scores**—one score for each expert.
2. The router picks the **top-$k$** highest-scoring experts (for example, $k = 2$ out of 8 in **Mixtral 8×7B**, or $k = 8$ out of 256 in **DeepSeek-V3**).
3. The token gets dispatched *only* to those $k$ specialist FFNs. Each active expert runs its normal SwiGLU block on $x$, and their outputs are blended together weighted by the router's normalized gating scores:

$$y = \sum_{i \in \text{Top-}k(x)} g_i(x) \cdot \text{Expert}_i(x)$$

```mermaid
flowchart LR
    X["Token Row x (1 x d_model)"] --> R["Triage Router (Linear + Top-k)"]
    R -->|"Weight g_14"| E14["Expert #14 (Active)"]
    R -->|"Weight g_203"| E203["Expert #203 (Active)"]
    R -.->|"Skipped!"| E_REST["Other 248 Experts (Asleep — 0 FLOPs!)"]
    X -->|"Always On"| ES["Shared Expert (Common Grammar/Syntax)"]
    E14 --> SUM["Weighted Sum (+)"]
    E203 --> SUM
    ES --> SUM
    SUM --> OUT["Updated Token Row -> Next Layer"]
```

Now watch what happens the very first time you train a naive top-$k$ MoE from scratch: **Routing Collapse**.

At step 1, by pure random initialization, Expert #7 happens to score slightly better than Expert #12 on a handful of tokens. So the router sends slightly more tokens to Expert #7. Because Expert #7 receives more training examples, its weights improve faster—which makes the router send it *even more* tokens! Within a few hundred training steps, **99% of every token in the dataset is piling into 2 overworked experts**, while the other 254 experts sit completely untouched with random noise weights. You just paid VRAM for a 671B model and trained a 10B one.

Even before full collapse, uneven traffic wrecks hardware utilization: in distributed training, each GPU holds a subset of experts. If Expert #7 gets 400 tokens while Expert #12 gets 3 tokens, **every GPU on the cluster stalls** waiting for Expert #7's overloaded GPU to finish!

> [!NOTE]
> **Historical Detour — Seven Years in the Desert (2017–2024)**
>
> Noam Shazeer and colleagues at Google introduced the modern sparsely-gated MoE layer in 2017 (*"Outrageously Large Neural Networks"*), and Google scaled it to a staggering 1.6 trillion parameters in **Switch Transformer** (Fedus et al., January 2021). Yet for years, MoE models earned a notorious reputation: brittle training runs, dropped tokens when expert buffers overflowed, painful fine-tuning overfitting, and miserable All-to-All network bottlenecks.
>
> The tide turned in **December 2023**, when Mistral AI dropped **Mixtral 8×7B**—just 8 clean experts per layer, top-2 routing, **46.7B total / 12.9B active parameters**—matching or beating Llama 2 70B at a fraction of the inference cost. Suddenly every frontier lab realized sparsity wasn't an academic curiosity; it was the only economic way to scale past dense 100B+ walls.

---

## Three Modern Innovations That Made MoE Unstoppable

Between Mixtral (Dec 2023) and DeepSeek-V3 (Dec 2024) / Qwen3-MoE (2025–2026), three architectural breakthroughs finally tamed the sparse beast:

### 1. Fine-Grained Experts + Shared Experts
In coarse MoEs like Mixtral (8 huge experts, top-2), every single expert has to re-learn universal basics—English grammar, punctuation, JSON brackets—causing massive redundant duplication across experts.

**DeepSeekMoE** (Dai et al., Jan 2024, deployed at massive scale in DeepSeek-V3) split the FFN two ways:
- **Fine-grained routed experts:** Instead of 8 huge experts, slice the exact same parameter budget into **256 tiny, razor-focused experts** (`intermediate_size = 2,048` each in V3) and activate **8** of them per token. Why? Combinatorics! Choosing 2 out of 8 gives only $\binom{8}{2} = 28$ possible specialist teams. Choosing 8 out of 256 gives **over $4 \times 10^{14}$ combinations**—vastly sharper specialization!
- **Always-on Shared Expert(s):** Dedicate **1 general-practitioner expert** that *every* token passes through unconditionally. That shared expert absorbs common syntax and universal knowledge, freeing the 256 routed specialists to focus purely on distinct domains.

### 2. Auxiliary-Loss-Free Load Balancing
For seven years, engineers prevented routing collapse by adding an **auxiliary load-balancing penalty** directly to the training loss function: *"Hey optimizer, if Expert #7 gets too many tokens, crank up the loss!"*

The flaw was nasty: the auxiliary loss **fought the language-modeling loss**. Turn the penalty too low and experts collapsed; turn it too high and the router blindly threw math tokens into poetry experts just to keep utilization even, actively degrading intelligence!

DeepSeek-V3 solved this with an astonishingly simple **bias-only control loop** (*Auxiliary-Loss-Free Load Balancing*, Wang et al., 2024):
- Attach a small scalar **bias term** $b_i$ to each expert's routing score *only when selecting the top-$k$ winners*: $\text{select top-}k(s_i + b_i)$, while keeping the actual blending weights $g_i$ computed from the unpolluted original scores $s_i$.
- After every training step, check which experts were overloaded vs. underloaded—**without touching backpropagation gradients at all!** If Expert #7 was overloaded, nudge $b_7 \leftarrow b_7 - \gamma$ (say, $\gamma = 0.001$). If Expert #12 was underloaded, nudge $b_{12} \leftarrow b_{12} + \gamma$.

Back to our Hospital Triage Desk: instead of bribing doctors to misdiagnose patients, the hospital simply posts a tiny wait-time adjustment outside each clinic door. Overloaded clinics naturally see fewer borderline walk-ins until queues balance—with **zero gradient interference**!

### 3. Node-Limited Routing (Co-Designing Math Around Ethernet Cables)
Wait: what happens when you spread 256 experts across **64 GPUs spanning 8 physical server nodes** (**Expert Parallelism**)?

Inside one 8-GPU node, GPUs talk over blazing-fast **NVLink** (`900 GB/s` on H100). Between *different* nodes, packets crawl across **InfiniBand** (~50 GB/s per GPU—nearly **18× slower**!). If a token picks 8 experts scattered randomly across 8 different nodes, every token triggers 8 slow cross-node network hops (**All-to-All communication**).

DeepSeek-V3's solution was hardware co-design straight inside the router formula: **Node-Limited Routing**. For each token, the router first picks the top **$M = 4$** highest-scoring server *nodes*, and restricts top-8 expert selection *strictly to experts living on those 4 nodes*. That immediately cuts worst-case cross-node InfiniBand traffic in half—so the engineers could completely overlap communication behind computation (Chapter 8's DualPipe)!

```python
# Auxiliary-Loss-Free Top-k MoE Router (DeepSeek-V3 style)
import numpy as np

def route_tokens(x, W_router, expert_bias, top_k=8):
    # x: [num_tokens, d_model], W_router: [d_model, 256], expert_bias: [256]
    affinities = 1.0 / (1.0 + np.exp(-(x @ W_router)))      # Sigmoid scores (no softmax competition)
    # Use bias ONLY to pick which experts win — never pollute the blending weights!
    selection_scores = affinities + expert_bias[None, :]
    top_idx = np.argpartition(-selection_scores, top_k, axis=-1)[:, :top_k]

    # Gather original unbiased affinities and normalize them into blending weights
    raw_weights = np.take_along_axis(affinities, top_idx, axis=-1)
    gate_weights = raw_weights / (raw_weights.sum(axis=-1, keepdims=True) + 1e-9)
    return top_idx, gate_weights
```

---

## The Hidden MoE Catch: Low FLOPs, Huge VRAM

Before you declare dense models dead forever, check **Chapter 1's Roofline**—because MoE hides a sneaky trade-off that bites engineers deploying models in production!

Compare **Llama 3 70B (Dense)** vs. **Mixtral 8×7B (MoE: 46.7B total / 12.9B active)** vs. **DeepSeek-V3 (MoE: 671B total / 37B active)**:

| Property | Dense 70B (Llama 3) | Coarse MoE (Mixtral 8×7B) | Frontier Fine-Grained MoE (DeepSeek-V3) |
| :--- | :--- | :--- | :--- |
| **Total Static Weights (VRAM in FP8)** | ~70 GB (fits on **1× H100**) | ~47 GB (fits on **1× H100**) | **~671 GB** (needs **8× H200 or 16× H100** just to hold!) |
| **Active Weights Read @ Batch=1 (FP8)** | ~70 GB/token | **~12.9 GB/token** (5.4× faster!) | **~37 GB/token** (nearly 2× faster than 70B!) |
| **Active Weights Read @ Batch=64 (FP8)** | Still **70 GB** (shared across all 64!) | **~47 GB** (all 8 experts wake up!) | **~600+ GB** (almost all 256 experts wake up!) |
| **Best Regime** | Tight VRAM budgets; medium-batch single-GPU | Low-batch fast local serving | Huge multi-GPU clusters serving high intelligence per FLOP |

WHOA—STOP AND STARE AT ROW 3 OF THAT TABLE!!

Read what happens to **DeepSeek-V3** as batch size climbs from $B = 1$ to $B = 64$:
- At **$B = 1$** (1 user): only 8 of 256 experts fire → the GPU reads only **~37 GB** of weights! Lightning fast!
- At **$B = 64$** (64 users decoding together): User 1 wakes up Experts `[4, 19, 88...]`; User 2 wakes up Experts `[12, 47, 201...]`; across 64 distinct tokens choosing 8 experts each (`512` expert slots!), **nearly all 256 experts get hit at least once**!
- Suddenly, **every single one of the 671B parameters** has to be streamed out of HBM—*while each expert only gets ~2 tokens of reuse* (arithmetic intensity stays near 2 FLOPs/byte instead of climbing to 64 FLOPs/byte like a dense model!).

This is the **MoE Batch-Size Paradox**:
1. **Capacity tax:** Even though only 5.5% of weights fire per token, **100% of all 671B weights must sit resident in HBM** at all times (you cannot swap experts off NVMe SSD fast enough—random SSD reads would drop you to ~1 tok/s).
2. **Higher saturation batch size:** To push every one of DeepSeek-V3's 256 experts up to the H100's compute ridge point (~295 tokens *per expert*), you need a global batch size of roughly $295 \times \frac{256}{8} \approx \mathbf{9{,}440}$ **concurrent tokens**! That is why frontier MoE serving fleets run massive **Wide Expert Parallelism** across 32 to 64+ GPUs with huge batched decode pools (Chapter 12)!

---

## Back-of-the-Envelope Lab: Dense 70B vs. MoE 671B on an 8× H200 Node

**Setup:** You have one **8× NVIDIA H200** node (`8 × 141 GB = 1,128 GB HBM3e`, aggregate bandwidth `8 × 4.8 TB/s = 38.4 TB/s`). Both models run in **FP8 (1 byte/param)**.

1. **Single-user decode ceiling (`B = 1`, ignoring KV cache & All-to-All overhead):**
   - **Llama 3 70B Dense (70 GB active):** $\frac{38{,}400 \text{ GB/s}}{70 \text{ GB}} \approx 548 \text{ tok/s}$ theoretical (real-world lower due to TP=8 AllReduce syncs).
   - **DeepSeek-V3 671B MoE (37 GB active):** $\frac{38{,}400 \text{ GB/s}}{37 \text{ GB}} \approx \mathbf{1{,}038 \text{ tok/s}}$ theoretical—nearly **2× faster** at low batch, with nearly **10× more memorized parameters**!
2. **Memory left over for KV caches:**
   - **Llama 3 70B:** $1{,}128 - 70 = \mathbf{1{,}058 \text{ GB}}$ free (huge room for thousands of users!).
   - **DeepSeek-V3 671B:** $1{,}128 - 671 = \mathbf{457 \text{ GB}}$ free—and thank goodness for Chapter 5's **MLA** (`~35 KB/token` in FP8), because without MLA, DeepSeek-V3's 671B weight footprint would have starved KV cache capacity completely!

Notice how **MLA (Chapter 5) + MoE (Chapter 7) + FP8 (Chapter 9)** aren't three independent tricks—they are three interlocking gears built to make a 671B brain fit and fly on a single 8-GPU server.

---

## On One Napkin: Chapter 7 Cheat Sheet

- **The Mental Model:** *The Hospital Triage Desk* — route each token to top-$k$ specialist FFNs (plus 1 shared GP expert) instead of convening all 256 doctors for every word.
- **Why Modern MoE Finally Works:**
  1. **Fine-grained + Shared Experts:** Combinatorial specialization without duplicating universal grammar.
  2. **Auxiliary-Loss-Free Bias Balancing:** Nudges per-expert selection biases up/down between steps to balance load *without* polluting language-modeling gradients.
  3. **Node-Limited Routing:** Caps cross-node hops to match physical InfiniBand vs. NVLink bandwidth cliffs.
- **The Hidden Catch:** MoE trades **FLOPs for VRAM**—you still hold 100% of total parameters in HBM, and high-batch decode wakes up almost *every* expert at once, demanding huge aggregate batch sizes (and wide Expert Parallelism) to saturate Tensor Cores.

---

*We now know every piece inside a modern 671B model. Next question: how on earth do you actually **train** a 405B or 671B neural network across 16,384 GPUs when a piece of hardware dies every three hours and inter-node cables run 18× slower than NVLink? Welcome to Chapter 8.*
