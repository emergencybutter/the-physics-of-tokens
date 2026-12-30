# End-to-End Tutorial: How Modern LLMs Actually Work

*A 15-minute, zero-jargon field guide to the entire lifecycle of a modern Large Language Model—from random weights and trillion-token pre-training, through post-training and reasoning, all the way to what physically happens inside GPU RAM when you press Enter.*

> [!TIP]
> **How to use this tutorial:** Read this document first for a complete end-to-end map of both **training** and **inference**. Whenever a topic sparks your curiosity, jump straight into the linked chapter of [*The Physics of Tokens*](index.md) for the full math, silicon numbers, and production engineering details.

---

## The 60-Second Big Picture

Strip away the hype, and a Large Language Model (LLM) is a surprisingly simple machine:

> **An LLM is one giant mathematical function made of frozen numbers (weights). Its only job is to read a sequence of word-pieces and output a probability score for every possible next word-piece in its dictionary.**

That's it. It does not look up answers in a hidden database, and it does not store your conversation inside its weights. Everything that looks like intelligence—writing code, debugging servers, answering history questions, reasoning through math—emerges from predicting the next word-piece astonishingly well across billions of learned parameters.

Every modern LLM goes through **three distinct phases in its life**:

```mermaid
flowchart LR
    P1["1. PRE-TRAINING (Months, 1000s of GPUs): Random weights -> Trillions of tokens -> Base Model"] --> P2["2. POST-TRAINING (Days/Weeks): SFT + Preference Alignment + RLVR Reasoning -> Chat & Reasoning Model"]
    P2 --> P3["3. INFERENCE / SERVING (Milliseconds, 1-8 GPUs): Frozen weights + KV Cache -> Answers your prompt"]
```

To understand *why* training is built the way it is, it helps to first watch a trained model run **one single prompt**—then rewind the clock and watch how those weights were forged from scratch.

---

## Part 1: Inside One Forward Pass (How Words Become the Next Word)

Suppose we load **Llama 3 8B** (8 billion parameters stored as 16-bit numbers, or **16 GB of frozen static weights**) into a GPU's main memory (**GPU RAM**, called **HBM** — High Bandwidth Memory), and you type:

`The capital of France is`

Here is the exact path from your keyboard to the word **`Paris`**.

### Step 1: Words → Integer IDs → A Table of Numbers ($X$)
A GPU cannot read English—it only multiplies floating-point numbers.
1. **Tokenization (on the CPU):** A dictionary of **128,256 word-pieces** (tokens) slices your text into chunks and hands back a list of integer IDs (e.g., `"The"`, `" capital"`, `" of"`, `" France"`, `" is"` → 5 integer IDs). Common words get one ID; rare or long words get split into pieces.
2. **Embedding Lookup (Front Door of the GPU):** Sitting at the entrance of the model is a static lookup table with 128,256 rows and **4,096 columns**. For each of your 5 IDs, the GPU copies out its 4,096-number starting row (8 KB per token).

Stack those 5 rows together and you get a `[5, 4096]` working table called the **activation matrix ($X$)**. Each row ($x$) is **one word's live scratchpad**—currently just a generic dictionary fingerprint that knows nothing about the words next to it.

### Step 2: Climbing the 32-Layer Assembly Line
Now your table $X$ rides an elevator through **32 identical floors (layers)** stacked one on top of another. Every floor has its own permanently bolted static weights (~436 MB per floor) and runs **two distinct steps** on every row $x$:

```text
x (coming in from previous floor — 4,096 numbers)
 │
 ├──▶ [ Step A: ATTENTION ]  ◀── Group meeting: words talk to earlier words
 │          │                    using Q, K, V (reads/writes this floor's KV cache)
 │    x = x + attention_update
 │          │
 ├──▶ [ Step B: FFN ]        ◀── Solo thinking booth: NO Q, K, V, NO KV cache!
 │          │                    (only takes x in -> pulls memorized facts from weights)
 │    x = x + ffn_update
 │          │
 ▼
x (handed up to the next floor)
```

Notice two crucial design choices right in that diagram:
- **The Residual Stream (`x = x + update`):** We never throw $x$ away and replace it from scratch. Every floor simply *adds* refinements onto $x$, creating a clean highway from Floor 1 to Floor 32. (A lightweight rescaler called **RMSNorm** sits before each step so the numbers never blow up to infinity.)
- **Clean Division of Labor:** Attention moves information *horizontally across words*; the FFN pulls memorized facts *vertically out of the weights*.

#### Step A: Attention — The Conference Room ($Q$, $K$, and $V$)
Right now, Row 5 (`" is"`) has no idea `" capital"` or `" France"` appeared earlier. Attention is how words read earlier words.

Picture a **networking conference room**. Every word walks in holding its live scratchpad $x$ and puts on **three pairs of colored glasses**—three weight matrices bolted to this floor ($W_Q$, $W_K$, and $W_V$). Multiplying the same row $x$ through those three lenses produces three specialized vectors:

- **Query ($Q$) — Your Sticky-Note Question:** *"What earlier word do I need right now?"* (For `" is"`: *"Find me the subject and attribute we are about to define."*)
- **Key ($K$) — Your Name Badge:** *"What tags should I advertise?"* (For `" France"`: *"country, Western Europe."*)
- **Value ($V$) — Your Briefcase of Notes:** *"If my Name Badge matches your Question, here is the actual payload I will hand you."* (For `" France"`: *"entity = France, capital → Paris."*)

Why separate $K$ and $V$? Because **the label on a folder is not the document inside the folder.** `" France"` advertises *"I am a country"* on its Key so `" capital"` finds it, while its Value hands over the rich specific facts about France.

Then Attention runs three quick operations:
1. **Score ($Q \cdot K$):** Compare `" is"`'s Query against every earlier word's Key—never future words (a one-way mirror rule called **causal masking**). Softmax converts those scores into percentages summing to 100% (say, 45% `" capital"`, 46% `" France"`, 9% others).
2. **Blend ($\% \times V$):** Mix those earlier words' Values using those exact percentages and **add** the blended context straight onto Row 5's $x$. Now `" is"`'s scratchpad carries `[capital + France]`.
3. **File $(K, V)$ in the KV Cache:** Each token leaves its $(K, V)$ photocopy in this floor's filing cabinet in GPU RAM and throws $Q$ away. Because causal masking forbids past words from ever peeking at future words, **a past word's $(K, V)$ on every floor is frozen forever**—nothing later in the conversation can ever mutate it!

*(In practice, each floor splits the room into parallel tables—**32 attention heads**—so one word can ask 32 different questions at once: one head tracking pronouns, another tracking grammar, another tracking meaning.)*

#### Step B: The Feed-Forward Network (FFN) — The Solo Fact Vault
Attention can only mix words *already written in your prompt*. Nowhere in `"The capital of France is"` does the word `"Paris"` appear.

So in Step B, each word's row $x$ steps into a **soundproof solo booth** with zero contact with other words and zero involvement from $Q$, $K$, $V$, or the KV cache:
1. **Expand** $x$ from 4,096 numbers up to a wide workspace (14,336 numbers in Llama 3 8B).
2. **Gate (SwiGLU)** through a nonlinear switch that shuts off irrelevant neurons and triggers learned *"IF `'capital'` AND `'France'` → THEN `'Paris'`"* circuits baked into the weights.
3. **Compress** back down to 4,096 numbers and add the retrieved knowledge straight onto $x$.

Roughly **two-thirds of an LLM's weights live inside its FFNs**. Then $x$ rides up to Floor 2—where it extracts a *smarter*, context-aware Floor-2 $(K, V)$—all the way up to Floor 32.

### Step 3: The Exit Door (`lm_head` + Sampling)
When your 5 rows walk out of Floor 32, Rows 1–4 are discarded (their $(K, V)$ photocopies are safely filed in all 32 floors of the KV cache). Only **Row 5**—one lonely 8 KB vector—steps up to the **exit dictionary (`lm_head`)**, a `[4096, 128256]` matrix holding one matching vector for every word-piece in the vocabulary.

Multiplying Row 5 against all 128,256 columns produces **128,256 raw scores (logits)**. Softmax turns them into probabilities (`" Paris": 92.4%`, `" Lyon": 1.8%`, …). A **sampler** picks the winner (at temperature `0`, always the top word; at higher temperature, controlled randomness for creative writing), maps the winning ID back to text, and prints **`" Paris"`** to your screen.

---

## Part 2: Prefill vs. Decode (and the Bandwidth Wall)

Now the model must predict what comes *after* `" Paris"`. It does **not** re-run all 6 words from scratch. Because past $(K, V)$ notes never change, inference splits into two completely different hardware regimes:

1. **Prefill (Reading Your Prompt):** Runs all $T$ prompt tokens together in parallel (`[T, 4096]`), fills all 32 drawers of the KV cache, and produces the first answer token. Because you multiply big matrices against big matrices, the GPU's math cores run near full throttle (**compute-bound**).
2. **Decode (Writing the Reply, One Word at a Time):** Feeds **only the 1 brand-new token** (`[1, 4096]`, just 8 KB) back through all 32 layers, reads past $(K, V)$ notes, appends 1 new $(K, V)$ note (+128 KB total across 32 layers), and predicts the next word.

Here is the physical bottleneck that shaped every modern LLM architecture: to update that single 8 KB row during decode, the GPU must haul **all 16 GB of static weights** out of GPU RAM (HBM) into the tiny on-chip compute memory (SRAM) and throw them away—for **every single word printed**. Even an NVIDIA H100 (989 trillion math ops/sec) spends **>99% of single-user decode waiting on memory bandwidth**, not doing math!

Keep this 4-object memory cheat sheet handy—it explains the entire machine room:

| Object in GPU RAM | What it is | Changes during a prompt? | Kept after the word finishes? |
| :--- | :--- | :--- | :--- |
| **Activation ($x$)** | Live 4,096-number scratchpad climbing Layers 1 → 32 | **Yes** — updated twice per layer | **No** — thrown away after picking next word |
| **Query ($Q$)** | Question extracted from $x$ on one floor | Rebuilt fresh on every floor | **No** — thrown away after Attention |
| **KV Cache ($K, V$)** | Frozen name badge + briefcase per floor | Frozen per floor (32 pairs/word) | **Yes** — the *only* persistent chat state |
| **Static Weights** | Learned lenses & fact vault bolted to each floor | **No** — read-only during inference | **Yes** — permanently loaded in GPU RAM |

---

## Part 3: Four Modern Upgrades Over the 2017 Transformer

Almost every acronym in 2024–2026 model cards is a surgical fix to one bottleneck in the diagram above:

| Upgrade | Where it plugs in | Problem it solves | How it works in one sentence |
| :--- | :--- | :--- | :--- |
| **RoPE** *(Rotary Positional Embedding)* | Right before $Q \cdot K$ | Plain Attention treats words like an unordered bag | Pairs numbers in $Q$ and $K$ as 2D **clock hands** rotated by token position so $Q \cdot K$ depends purely on relative distance ($m - n$). |
| **FlashAttention** | Inside Attention | Saving the giant $N \times N$ attention score grid blows up HBM | Tiles $Q, K, V$ inside ultra-fast on-chip SRAM using **Online Softmax**, cutting HBM traffic dramatically and running 2–4× faster. |
| **GQA & MLA** | Attention's $K$ and $V$ | Long conversations make the KV cache outweigh the model | **GQA** lets 4–8 Query heads share 1 $(K, V)$ pair (4–8× smaller cache); DeepSeek's **MLA** compresses $K$ and $V$ into one tiny latent vector (>93% smaller). |
| **MoE** *(Mixture of Experts)* | Inside the FFN | Bigger FFNs store more facts but choke decode bandwidth | Splits the FFN into 8–256 small specialist booths plus a fast **Router** that wakes up only 2–8 experts per token—huge knowledge, small active weight read. |

---

## Part 4: How the Weights Are Forged — Pre-Training

Everything above assumed someone already handed you 16 GB of magical static weights that know French geography, Python syntax, and human grammar. **Where do those numbers come from?**

### Day 0: Pure Random Noise
Before training begins, every single number in those 8 billion (or 671 billion) weights—embedding rows, $W_Q, W_K, W_V$, FFN booths, `lm_head`—is initialized to **tiny random numbers**. Feed `"The capital of France is"` into an untrained model and it outputs a flat uniform guess across all 128,256 tokens (`" banana"`, `" 47"`, `" {"` all equally likely).

### The Training Game: Next-Token Prediction at Massive Scale
Labs assemble a massive, cleaned dataset of **trillions of tokens** (web pages, books, scientific papers, source code, math—Llama 3 8B trained on **15 trillion tokens**).

They slice that text into fixed windows (say, 4,096 tokens long) and run **one single parallel forward pass**—just like Prefill! Because of causal masking, the model simultaneously plays **4,095 prediction games in parallel** in one shot:
- Position 1 (`"The"`) tries to predict `" capital"`
- Position 2 (`"The capital"`) tries to predict `" of"`
- Position 3 (`"The capital of"`) tries to predict `" France"`
- Position 4 (`"The capital of France"`) tries to predict `" is"`
- Position 5 (`"The capital of France is"`) tries to predict `" Paris"`

### The 3-Step Learning Loop (Repeated Millions of Times)
On every training batch (often millions of tokens at once across thousands of GPUs), the cluster runs three steps:

```mermaid
flowchart LR
    F["1. FORWARD PASS: Predict next word at every position"] --> L["2. LOSS: Measure surprise vs. true next word"]
    L --> B["3. BACKPROPAGATION: Compute gradient for every weight"]
    B --> O["4. OPTIMIZER (AdamW): Nudge all weights slightly"]
    O -->|"Repeat for 15 trillion tokens"| F
```

1. **Compute the Loss (How wrong were we?):** For every position, look at the probability the model assigned to the *actual* next word in the text. Take the negative log of that probability (**cross-entropy loss**). Assigned `0.001%` to `" Paris"`? Huge penalty! Assigned `95%` to `" Paris"`? Tiny penalty!
2. **Backpropagation (Assigning Blame):** Walk backward from Floor 32 down to Floor 1 using the chain rule of calculus. For **every single one of the 8 billion weights**, compute a number called its **gradient**—literally an arrow saying *"if you nudge this specific weight up by a tiny hair, does the loss go down or up?"*
3. **The Optimizer Step (AdamW):** Nudge every weight in the direction that lowers the loss, scaled by a tiny **learning rate** (typically warmed up from `0` and gradually decayed along a cosine curve). Modern training uses **AdamW**, which keeps a running memory of momentum and per-weight variance so noisy batches don't knock training off course.

### Why Training Costs Thousands of GPUs (and 8× More RAM)
Two brutal hardware realities govern pre-training:
- **The 16-Byte Memory Rule:** Inference only stores BF16 weights (**2 bytes/param**). Training with AdamW needs FP32 master weights (4 bytes) + gradients (2–4 bytes) + two FP32 optimizer states (8 bytes) = **~16 bytes per parameter** (plus saved intermediate activations for the backward pass!). A 70B model needs **140 GB** to run inference, but **>1.1 terabytes** just to hold its training state!
- **The $6ND$ Compute Law:** Each training token costs roughly **6 floating-point operations per parameter** (2 FLOPs forward + 4 FLOPs backward). Training a 70B model on 15 trillion tokens requires roughly $6 \times 70\text{B} \times 15\text{T} = 6.3 \times 10^{24}$ FLOPs—about **45 continuous days on 4,096 H100 GPUs** (which fail roughly every few hours, requiring automated checkpointing and recovery!).

To spread one giant model across thousands of GPUs, engineers combine **three main flavors of parallelism**:
- **Data Parallelism (DP / FSDP / ZeRO):** Give different GPUs different chunks of text, shard the 16-byte optimizer state across GPUs, and average gradients after each step.
- **Tensor Parallelism (TP):** Slice each individual matrix ($W_Q$, FFN) across 8 GPUs inside one server box linked by blazing-fast 900 GB/s NVLink.
- **Pipeline Parallelism (PP):** Put Floors 1–20 on Server 1, Floors 21–40 on Server 2, passing activations down the line like a bucket brigade.

### What You Get at the End of Pre-Training: A Base Model
After burning tens of millions of dollars of electricity, you have a **Base Model**. It has absorbed vast world knowledge, coding skills, and linguistic fluency—**but it is NOT yet a helpful assistant.**

Ask a raw Base Model *"What is the capital of France?"* and it might reply:
> *"What is the capital of Spain? What is the capital of Italy? Answer Key: 1. Paris, 2. Madrid…"*

Why? Because on the internet, questions are often followed by *more questions* in a quiz! Pre-training teaches the model **how the internet continues text**, not how to hold a conversation or follow instructions.

---

## Part 5: Turning Autocomplete Into an Assistant & Reasoner — Post-Training

Post-training takes that knowledgeable Base Model and shapes its behavior in **three stages** (taking days or weeks instead of months):

```mermaid
flowchart LR
    BM["Base Model (Raw Autocomplete)"] --> SFT["Stage 1: SFT (Curated Q&A conversations)"]
    SFT --> ALN["Stage 2: Preference Alignment (RLHF / DPO)"]
    ALN --> RLVR["Stage 3: RLVR / GRPO (Verifiable math & code reasoning)"]
    RLVR --> FM["Modern Chat & Reasoning Model"]
```

### Stage 1: Supervised Fine-Tuning (SFT — "Show the Format")
Engineers curate tens of thousands of high-quality example conversations wrapped in explicit role tags (`<|user|>`, `<|assistant|>`, `<|eot_id|>`). They run the exact same next-token training loop—**except they only compute loss on the assistant's reply tokens**, never the user's prompt.

SFT does not teach the model huge amounts of new world facts; it teaches **style, instruction-following, tool formatting, and when to emit the stop token**.

### Stage 2: Preference Alignment (RLHF / DPO — "Taste & Safety")
SFT alone still struggles with judgment calls: two replies can both be grammatically valid while one is clear, honest, and safe and the other is hallucinated, sycophantic, or harmful.

Human raters (or calibrated judge models) rank pairs of model outputs: **Reply A > Reply B**. Then engineers align the model using either:
- **RLHF with PPO:** Train a separate **Reward Model** to score replies like a human judge, then use Reinforcement Learning to steer the LLM toward higher-scoring replies without drifting too far from the SFT model.
- **DPO (Direct Preference Optimization):** Skip the separate Reward Model altogether and directly increase the probability of the preferred reply while pushing down the rejected one in a single clean loss equation.

### Stage 3: RL with Verifiable Rewards (RLVR & GRPO — "Learn to Think")
The biggest shift since late 2024 is teaching models to **reason step by step before answering**.

For domains with objective ground truth—math proofs, unit-tested code, logic puzzles—you don't need a fuzzy human judge. A compiler or math checker returns an exact binary reward: **`1` (Passed)** or **`0` (Failed)**.

Using **GRPO (Group Relative Policy Optimization)**, the training loop works like a coach reviewing game tape:
1. Give the model a hard math or coding problem and sample a **group** of candidate attempts (say, 16 attempts), letting the model write private scratchpad steps inside `<think>...</think>` tags first.
2. Run the automated verifier on all 16 final answers.
3. Compute each attempt's score **relative to its own group's average**—reinforce the thinking trajectories that beat the group average and suppress the ones that failed.

Something remarkable emerges purely from that reward signal: models spontaneously learn to **double-check their own algebra, catch dead ends, backtrack, and spend extra tokens thinking on harder problems** (*test-time compute scaling*).

---

## Part 6: Shipping to Millions of Users (Quantization & Serving Engines)

Even after training finishes, running a frontier model fast and cheaply at scale requires one final layer of systems engineering:

- **Quantization (BF16 → FP8 → 4-bit):** Remember that decode speed is bottlenecked by streaming weights out of GPU RAM. Compressing each weight from 16 bits (2 bytes) down to **8 bits (FP8)** or **4 bits (NVFP4)** cuts memory traffic by 2×–4×—immediately doubling or quadrupling token speed while fitting huge models on fewer GPUs.
- **Continuous Batching:** Instead of waiting for the longest user reply in a batch to finish before starting new requests, modern engines (vLLM, SGLang, TensorRT-LLM) swap finished requests out and slot new users in on **every single decode step**.
- **PagedAttention & Prefix Caching:** Slice the KV cache into OS-style virtual memory pages (cutting wasted VRAM from ~70% down to <4%) and share frozen KV pages across users who share the same system prompt or tool definitions.
- **Disaggregated Serving:** Separate heavy Prefill GPUs from latency-sensitive Decode GPUs so one user pasting a 100-page PDF never freezes everyone else's streaming output.
- **Speculative Decoding:** Let a tiny, blazing-fast draft model guess the next 5 tokens, then have the giant target model verify all 5 in **one single parallel pass**—mathematically guaranteeing the *exact same output distribution* at 2–3× the speed.

---

## Your Complete Mental Map — and Where to Go Next

If you remember nothing else from this tutorial, hold onto these five sentences:

1. **Inference** turns your words into rows ($X$), climbs 32–80 layers of **Attention** (talk to earlier words via $Q, K, V$; cache frozen $K, V$) and **FFN** (solo fact lookup in weights), and multiplies the last row against the exit dictionary to pick the next word.
2. **Decode is bandwidth-bound:** generating 1 word means dragging gigabytes of frozen weights out of GPU RAM just to update one 8 KB row.
3. **Pre-training** runs that exact same forward pass across trillions of tokens in parallel, measures next-token surprise, and backpropagates gradients via AdamW to turn random numbers into a knowledgeable Base Model.
4. **Post-training** shapes that Base Model into a helpful, reasoning assistant via **SFT** (format), **RLHF/DPO** (taste & safety), and **RLVR/GRPO** (verifiable step-by-step thinking).
5. **Modern LLM engineering**—RoPE, FlashAttention, GQA/MLA, MoE, FP8/FP4, PagedAttention, and Speculative Decoding—exists to defeat GPU memory bandwidth and capacity walls without sacrificing intelligence.

### Dive Deeper in *The Physics of Tokens*

| If you want to understand… | Read this chapter |
| :--- | :--- |
| Every byte moving in GPU RAM during one prompt | [Chapter 0: The Life of a Token](chapters/00_the_life_of_a_token.md) |
| Why GPUs sit 99.7% idle during decode (Roofline Law) | [Chapter 1: The Bandwidth Wall](chapters/01_the_bandwidth_wall.md) |
| BPE tokenization, `"strawberry"`, and `lm_head` costs | [Chapter 2: The Tax on Every Word](chapters/02_tokenization_and_embeddings.md) |
| Pre-Norm, RMSNorm, SwiGLU, and QK-Norm | [Chapter 3: The Transformer's Quiet Makeover](chapters/03_the_transformers_quiet_makeover.md) |
| FlashAttention-1/2/3 SRAM tiling & Online Softmax | [Chapter 4: Attention Meets SRAM](chapters/04_flash_attention.md) |
| MHA → MQA → GQA → DeepSeek MLA compression | [Chapter 5: The KV Cache Crisis](chapters/05_the_kv_cache_crisis.md) |
| RoPE clock hands, YaRN, and Hybrid Attention | [Chapter 6: Time, Distance & the End of Quadratic Attention](chapters/06_rope_and_hybrid_attention.md) |
| Mixture of Experts routing, balance & VRAM math | [Chapter 7: The Sparse Bet (MoE)](chapters/07_mixture_of_experts.md) |
| Scaling laws, 16-byte AdamW, 5D parallelism & cluster survival | [Chapter 8: Training at Cluster Scale](chapters/08_cluster_scale_training.md) |
| Floating-point anatomy, FP8, and 4-bit NVFP4 | [Chapter 9: The Art of Losing Precision](chapters/09_quantization_and_precision.md) |
| SFT, DPO, RLVR, GRPO, and test-time reasoning | [Chapter 10: From Next-Token Predictor to Reasoner](chapters/10_post_training_and_reasoning.md) |
| PagedAttention, continuous batching & RadixAttention | [Chapter 11: Virtual Memory for Tokens](chapters/11_paged_attention_and_batching.md) |
| Chunked prefill & disaggregated serving pools | [Chapter 12: Splitting the Brain](chapters/12_chunked_prefill_and_disaggregation.md) |
| Speculative decoding, EAGLE-3 & the Master Stack Cheat Sheet | [Chapter 13: Cheating Serial Time](chapters/13_speculative_decoding_and_finale.md) |
