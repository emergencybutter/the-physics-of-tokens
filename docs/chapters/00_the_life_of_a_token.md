# Chapter 0: The Life of a Token

> *"Everything should be made as simple as possible, but not simpler."*
> — Often attributed to Albert Einstein (paraphrasing his 1933 Herbert Spencer Lecture)

*In which you type five ordinary words, freeze time inside a running GPU, and watch exactly which bytes stay frozen, which bytes vanish, and which 128 kilobytes actually change to produce the word `" Paris"`.*

---

## Press Enter and Freeze Time

Type five words into a chat window:

`The capital of France is`

Half a second later, the word **`Paris`** appears on your screen, followed a blink later by a period.

To most people—even experienced software engineers—what happens between pressing Enter and seeing `" Paris"` is a foggy black box full of buzzwords: *tensors, activations, attention heads, weights, prefill, KV cache, HBM*. When someone says *"decoding is memory-bandwidth-bound because you stream static weights to multiply a single activation row,"* it sounds like incantations unless you can actually see the machine running in your head.

So before we measure a single hardware bottleneck, let's stop the clock, open the chassis, and follow **one prompt** from your keyboard to GPU RAM and back out to your screen.

We will use a real, concrete model so no number is hand-waved: **Meta's Llama 3 8B**, an 8.03-billion-parameter model running in 16-bit floating point (`BF16`, 2 bytes per number). When you start the inference server, before a single user connects, the server copies **16.06 gigabytes** of trained numbers off an SSD and parks them in the GPU's main memory (**GPU RAM**, called **HBM**—High Bandwidth Memory).

Now freeze the frame. Look inside that GPU's memory before you press Enter:

- **16.06 GB** of frozen, read-only model files (**static weights**).
- **0 bytes** of conversation memory.
- **0 bytes** of working scratchpad.

Now press Enter.

---

## Stop 1: The Front Door (Words Become IDs, IDs Become Rows)

A GPU cannot read English. It only knows how to multiply and add floating-point numbers. So the very first thing that happens—on an ordinary CPU, before the GPU even wakes up—is **tokenization**.

Every LLM ships with a fixed **dictionary** (vocabulary) of word-pieces. Llama 3's dictionary has **128,256 entries**, numbered `0` through `128,255`. A lightweight lookup program (the tokenizer, which we will take apart in Chapter 2) chops your string into pieces from that dictionary and hands back a plain list of integer IDs:

```text
Text:      "The"   " capital"   " of"   " France"   " is"
Token IDs: [ 791,     6864,      315,      9822,     374 ]   (5 tokens; illustrative IDs)
```

*(Notice that leading spaces get glued onto the front of words—`" capital"` is a single entry, different from `"capital"`. That quirk will matter a lot in Chapter 2.)*

Those five integers cross over to the GPU. At the front door of the model sits a giant lookup table called the **embedding table**—one of the static weight matrices already loaded in GPU RAM. It has **128,256 rows** (one for every entry in the dictionary) and **4,096 columns** (4,096 floating-point numbers per token, or **8 kilobytes** per row in BF16).

The GPU does not do any math here. It just uses your five integer IDs as array indices—`embedding_table[791]`, `embedding_table[6864]`, and so on—and copies those five rows into a brand-new working table:

```text
Token 1 ("The")      ──► [  0.014, -0.082,  0.311, ...,  0.045 ]  (4,096 numbers = 8 KB)
Token 2 (" capital") ──► [ -0.119,  0.204, -0.008, ..., -0.221 ]  (4,096 numbers = 8 KB)
Token 3 (" of")      ──► [  0.003,  0.051,  0.144, ...,  0.019 ]  (4,096 numbers = 8 KB)
Token 4 (" France")  ──► [  0.412, -0.305,  0.089, ...,  0.517 ]  (4,096 numbers = 8 KB)
Token 5 (" is")      ──► [ -0.067,  0.018, -0.190, ...,  0.004 ]  (4,096 numbers = 8 KB)
```

Stop and stare at that 5-row by 4,096-column grid (`shape [5, 4096]`, just **40 kilobytes** total).

You are looking at an **activation matrix** (`X`).

That intimidating phrase—*activation matrix*—just means **the model's live, temporary working table for the tokens currently being processed**. Each row is one token's current numerical state. Right now, at the front door, Row 4 (`" France"`) is just a generic dictionary fingerprint for France, completely unaware that `" capital"` is sitting two slots to its left.

By the time that 40 KB table reaches the far end of the model, those numbers will have been transformed into something much richer—and Row 5 (`" is"`) will carry the exact numerical coordinates pointing straight at `" Paris"`.

---

## Stop 2: The 32-Layer Assembly Line

Between the front door and the exit door sits the core of the model: **32 identical workstations** bolted in a row, numbered **Layer 1** through **Layer 32**.

To picture how an LLM works physically, keep one image in your head: **the Assembly Line with a Filing Cabinet**.

- **The Static Weights** are the heavy machinery permanently bolted to each workstation (~436 MB of weight matrices at every single layer in Llama 3 8B). They were forged during training and are **read-only**. Answering your question will not change a single bit of them.
- **The Activation Matrix (`X`)** is the 40 KB workpiece riding down the conveyor belt from Station 1 to Station 32. Every layer modifies the workpiece slightly and passes it onward.
- **The KV Cache** is a filing cabinet sitting in GPU RAM next to the assembly line, with one drawer per layer. As each token passes through a layer, it drops a tiny sticky note into that layer's drawer so future tokens can read it later.

Inside **every single layer**, your 5-row activation matrix makes two stops:

### Step A: Look Around (Attention — and What Q, K, and V Actually Are)
Right now, Row 5 (`" is"`) has no idea what came before it. Attention is how tokens pass information to each other across the sentence.

Why can't we just compare Row 5 directly against Row 4? Because **who you are**, **who you need to talk to**, and **what you hand over** are three completely different things. If you compared raw rows (`X · X`) directly, every word would match *itself* hardest—`"it"` would attend mostly to `"it"` instead of `"cat"`, and `" is"` would stay stuck on `" is"`.

Picture a **networking conference room**. Every word walks into the room holding its single live row of numbers (`x`), and puts on **three pairs of colored glasses**—three separate static weight matrices bolted to this layer ($W_Q$, $W_K$, and $W_V$). Multiplying the exact same row `x` through those three lenses extracts three specialized roles:

- **Query (`Q`) — Your Sticky-Note Question:** *"What earlier word do I need right now?"* Row 5's Query effectively asks: *"I'm the verb `'is'`—find me the subject and the property we are about to define."*
- **Key (`K`) — Your Name Badge:** *"What tags should I advertise in case someone is looking for me?"* Row 2's Key advertises *"concept: capital city"*; Row 4's Key advertises *"country: Western Europe."*
- **Value (`V`) — Your Briefcase of Notes:** *"If your search matches my Name Badge, here is the actual numerical payload I will hand you."*

Notice why `K` and `V` have to be separate: **the label on a folder is not the document inside the folder.** `" France"` needs its **Key** to advertise *"I am a country"* so that `" capital"` and `" is"` know to attend to it—while its **Value** hands over the rich entity payload *"France (capital → Paris)"* so downstream layers can produce the answer. Notice also that a token's own `V` on Layer 1 is extracted *only* from its own incoming row `x`, before it talks to any previous word.

Once all 5 tokens have produced their `Q`, `K`, and `V` vectors, three concrete things happen:

1. **File `K` and `V` in GPU RAM (and throw `Q` away after use):** The layer drops every token's **Key** and **Value** vectors into this layer's drawer in the **KV cache**. For Llama 3 8B, one token's `K` + `V` photocopy at one layer takes just **4 kilobytes** (`5 tokens = 20 KB` in Layer 1's drawer). Notice why `Q` is *never* cached: once `" France"` finishes Layer 1, it will never ask another question on Layer 1 again. Only *future* tokens will bring new Queries—and they will only need to search old Keys (`K`) and copy old Values (`V`).
2. **Match Queries against earlier Keys (Score):** Row 5 takes its Query ($Q_5$) and computes a dot product against every Key at or before its position ($K_1$ through $K_5$—never future tokens, a one-way mirror rule called **causal masking**). Softmax turns those 5 raw match scores into attention percentages that sum to 100%:
   ```text
   Row 5's Query ("is") matched against earlier Keys:
     K₁ ("The")      ──►  2%
     K₂ (" capital") ──► 45%   ◄── strong match!
     K₃ (" of")      ──►  3%
     K₄ (" France")  ──► 46%   ◄── strong match!
     K₅ (" is")      ──►  4%
   ```
3. **Blend the Values and update `X`:** Row 5 builds a weighted mix of the Values using those exact percentages ($0.02 \cdot V_1 + 0.45 \cdot V_2 + 0.03 \cdot V_3 + 0.46 \cdot V_4 + 0.04 \cdot V_5$), passes that mix through one small output projection ($W_O$) to reshape it back to 4,096 numbers, and **adds** it directly onto Row 5 of `X`:
   `X[5] = X[5] + blended_context`

Row 5 is no longer just a dumb dictionary fingerprint for `" is"`. Its 4,096 numbers now carry `"is [the capital of France]"` blended right inside them.

*(In reality, each layer splits the conference room into parallel tables—**32 attention heads** in Llama 3 8B—so a single word can ask 32 different questions at the exact same moment: one head tracking pronouns, another tracking grammar, another tracking meaning, all stitched back onto `X`.)*

And at that exact moment, **`Q`, `K`, and `V` are completely done for this layer.** `Q` is discarded, `K` and `V` stay tucked safely in the KV cache drawer, and only the updated activation matrix `X` (`[5, 4096]`) moves down the belt to Step B.

> [!NOTE]
> **Historical Detour — How Q, K, and V Were Actually Invented**
>
> If `Q`, `K`, and `V` feel weirdly artificial at first, that is because nobody woke up and invented all three at once. They evolved across three separate bug fixes between 2014 and 2017:
>
> 1. **2014 — Keep the earlier words (no K/V split yet):** Early RNN translators squashed an entire English sentence into one cramped vector before translating to French, forgetting the start of long sentences. Dzmitry Bahdanau, Kyunghyun Cho, and Yoshua Bengio (*2014*) kept every source word vector $h_j$ alive and let the decoder state `s` score and blend them directly—so one vector $h_j$ did double duty as both match target and payload.
> 2. **2015–2016 — Split "how to find it" from "what to return":** Researchers building neural question-answering memories (Sukhbaatar et al., 2015; Miller et al., *Key-Value Memory Networks*, 2016) noticed those two jobs fight each other: a memory storing *"France's capital is Paris"* needs to match `"capital + France"` but return `"Paris"`. They borrowed computer science's hash map (`dict[key] -> value`) and made it smooth and differentiable—giving us the database words **Query, Key, and Value**.
> 3. **2017 — Self-attention breaks symmetry:** When Vaswani et al. (*Attention Is All You Need*) let a sentence attend *to itself*, raw dot products $x_i \cdot x_j$ failed twice: every word matched itself hardest, and $x_i \cdot x_j = x_j \cdot x_i$ forced symmetric attention even though language is asymmetric (`"it"` needs to look at `"cat"`, not vice versa). Adding three projections—$W_Q$, $W_K$, and $W_V$—broke symmetry and decoupled what a word advertises (`K`) from what it hands over (`V`). Under the hood, an attention head is really just two circuits: **routing** ($W_Q W_K^T$) and **copying** ($W_V W_O$).

### Step B: Think Privately (The Feed-Forward Network — No Q, K, or V Here)
If Step A already gathered `"capital"` and `"France"` into Row 5, why do we need a second step at all?

Because Attention (Step A) is purely a **group meeting and router**. It can only copy and mix words that were *already written in your prompt*. Nowhere in `"The capital of France is"` does the word `"Paris"` appear—no amount of blending $V_2$ and $V_4$ can invent a fact that isn't in the prompt!

Step B—the **Feed-Forward Network (FFN)**, also called an MLP—is a **soundproof solo thinking booth** where the model's **memorized knowledge** lives. **Q, K, V, and the KV cache do not enter Step B at all.** Each row `x` steps into the booth completely alone, with zero contact with other words:

1. **Expand:** Multiply `x` (4,096 numbers) up into a much wider workspace (14,336 numbers in Llama 3 8B) using massive static weight matrices—roughly **two-thirds of the entire model's parameters** sit inside the FFNs.
2. **Gate / Trigger:** Pass those 14,336 numbers through a nonlinear switch that zeroes out irrelevant detectors and lets only strongly matched circuits fire—such as an internal *"IF `'capital'` AND `'France'` → THEN `'Paris'`"* pattern baked in during training.
3. **Compress & Add:** Project the surviving signal back down to 4,096 numbers and **add** it right onto `x`.

Both the input and the output of the FFN are just the activation vector `x`. Here is the exact wiring of one single layer from bottom to top:

```text
x (coming in from previous layer — 4,096 numbers)
 │
 ├──▶ [ 1. ATTENTION ] ◀── uses Q, K, V (reads/writes this layer's KV cache)
 │          │
 │    x = x + attention_update
 │          │
 ├──▶ [ 2. FFN ]       ◀── NO Q, K, V, NO KV cache, NO other words!
 │          │              (only takes x in -> outputs a 4,096-number update)
 │    x = x + ffn_update
 │          │
 ▼
x (handed up to the next layer)
```

Notice the clean division of labor:
- **Step A (Attention, using Q/K/V):** Moves information **between** tokens (horizontal mixing across the sentence) and files frozen `K` & `V` into the KV cache.
- **Step B (FFN, using `x` only):** Pulls learned facts **out of the static weights** into each token individually (vertical thinking).

### Climbing All 32 Floors (Why Past Keys and Values Never Mutate)
Then the updated activation matrix `X` slides off Layer 1 and rides the elevator up into **Layer 2**—which has its *own* fresh 436 MB of static weights ($W_Q$, $W_K$, $W_V$, $W_O$, and FFN weights) and its *own* KV cache drawer.

This answers two questions that trip up almost everyone at first: **Are `K` and `V` extracted only once for a word? And does anything later mutate a past word's `V`?**

- **Extracted once *per layer* (32 frozen pairs per word):** As `x` climbs from Layer 1 to Layer 32, it gets smarter on every floor (absorbing context in Attention and facts in the FFN). On each floor, it leaves a brand-new `(K, V)` photocopy in that floor's KV drawer before moving upstairs:

```text
Layer 32:  x (rich, context-aware) ──▶ makes K₃₂, V₃₂ (FROZEN in Layer 32 drawer)
                 ▲
                 │  (updated by Layer 2 Attention + FFN)
Layer 2:   x (slightly contextual) ──▶ makes K₂, V₂     (FROZEN in Layer 2 drawer)
                 ▲
                 │  (updated by Layer 1 Attention + FFN)
Layer 1:   x (raw dictionary word) ──▶ makes K₁, V₁     (FROZEN in Layer 1 drawer)
```

- **Never mutated afterward:** Because of **causal masking**, token #2 (`" capital"`) can *never* look forward at token #5 (`" is"`) or token #500 on any layer. The moment a token finishes its trip through the 32 layers, all 32 of its `(K, V)` photocopies are **100% locked forever**. That immutability is the entire reason the KV cache is possible.

Keep this four-row cheat sheet in mind—it separates every object moving through the GPU:

| Object | What it is | Does it change? | Kept after the word finishes? |
| :--- | :--- | :--- | :--- |
| **`x` (Activation)** | The word's live 4,096-number scratchpad riding Layers 1 → 32 | **Yes** — updated twice on every layer | **No** — thrown away after picking the next word |
| **`Q` (Query)** | Sticky-note question extracted from `x` on one floor | Rebuilt fresh on every floor | **No** — thrown away after that floor's Attention |
| **`K`, `V` (KV Cache)** | Name badge + briefcase photocopied from `x` on each floor | Frozen per floor (32 separate pairs) | **Yes** — saved in GPU RAM for future words |
| **Weights ($W_Q$…FFN)** | Learned lenses & fact vault bolted to each floor | **No** — frozen forever after training | **Yes** — permanently loaded in GPU RAM |

Early layers assemble basic grammar and phrases. Middle layers retrieve stored facts—linking `"capital"` + `"France"` to the internal concept of Paris. The final layers sharpen Row 5 into a clean, decisive vote for the exact next token.

---

## Stop 3: The Exit Door (Turning One Row Back Into a Word)

When the `[5, 4096]` activation matrix finally rolls off Layer 32, look closely at what happens to its five rows:

- Rows 1 through 4 (`"The"`, `" capital"`, `" of"`, `" France"`) have done their job. Their Key and Value notes are safely filed in all 32 drawers of the KV cache. We **throw those four activation rows away**.
- Only **Row 5**—one lonely row of 4,096 numbers (**8 kilobytes**)—steps up to the exit door.

Why do we care so much about that one 8 KB row? Because **deciding the next word of the answer is literally equivalent to producing this single row**.

Waiting at the exit door is one final static weight matrix called the **language model head (`lm_head`)**. Think of it as the **exit dictionary**: it has **128,256 columns**, one matching 4,096-number fingerprint for every single token in Llama 3's vocabulary (~1.05 GB of static weights).

The GPU multiplies our single `[1, 4096]` output row against that `[4096, 128256]` dictionary matrix. Out comes a list of **128,256 raw scores** (called **logits**)—one score for every possible word-piece in the English language, code, punctuation, and beyond.

A quick function called **softmax** converts those 128,256 scores into clean probabilities that sum to 100% (illustrative scores):

```text
Dictionary Entry     Probability
────────────────────────────────
" Paris"               92.4%   ◄── Winner!
" Lyon"                 1.8%
" the"                  1.1%
" a"                    0.6%
(128,251 other words)   4.1%
" banana"               0.00001%
```

A sampler picks a token according to those probabilities (at temperature 0, it always grabs the top score). The CPU looks up that winning integer ID in the dictionary, gets the string **`" Paris"`**, and prints it to your screen.

You just completed **Prefill**—reading all 5 prompt tokens in parallel and producing the first word of the reply.

---

## Stop 4: Shifting Gears Into Decode (Why Only One Token Loops Back)

Now the model has to decide what comes *after* `" Paris"`. Maybe a period `"."`. Maybe `", which sits on the Seine."`

Here is the moment where beginners get tripped up: *does the GPU now run all 6 tokens (`"The capital of France is Paris"`) back through all 32 layers from scratch?*

**No.**

Remember the causal masking rule from Stop 2: earlier tokens can only look backward, never forward. Adding `" Paris"` at position 6 does not change a single number inside tokens 1 through 5. Their Keys and Values are **already sitting in the 32 drawers of the KV cache in GPU RAM**.

So instead of feeding 6 tokens back into Layer 1, the engine feeds **only the 1 brand-new token (`" Paris"`)** back to the front door:

1. `" Paris"` looks up its starting row in the embedding table. Your activation matrix is no longer 5 rows (`[5, 4096]`). It is **1 single row (`[1, 4096]`)**—just **8 kilobytes**.
2. That lonely 8 KB row rides through Layer 1 → Layer 2 → … → Layer 32.
3. At every layer, during Attention, `" Paris"` **appends its own 4 KB Key/Value note** to that layer's drawer (growing the drawer from 5 notes to 6 notes), and reads across all 6 notes to absorb the full sentence context.
4. Then `" Paris"` runs through that layer's Feed-Forward Network—forcing the GPU to load all **436 MB** of that layer's static weights just to multiply that one 8 KB row!
5. After Layer 32, that single transformed 8 KB row hits the exit dictionary (`lm_head`), scores all 128,256 candidates, and picks **`"."`** (token ID `13` in Llama 3)—followed on the next loop by a special invisible stop token (`<|eot_id|>`, ID `128009`), which tells the server to stop.

That one-token-at-a-time loop is **Decoding**.

```mermaid
flowchart TD
    P["User Prompt: 'The capital of France is' (5 tokens)"] --> T["Tokenizer (CPU): Text -> 5 Integer IDs"]
    T --> E["Front Door: Embedding Table -> Activation Matrix X (5 x 4096 = 40 KB)"]
    E --> L["PREFILL: 32 Layers (Reads 16 GB Static Weights ONCE for all 5 rows)"]
    L -->|"Writes 5 x 128 KB = 640 KB"| KV[("GPU RAM: KV Cache (Persistent Notes)")]
    L --> H["Exit Door: Last Row (8 KB) x 128,256 Dictionary -> Sample ' Paris'"]
    H -->|"Prints ' Paris' to screen"| OUT["Terminal Output"]
    H -->|"Loops ONLY 1 brand-new token (' Paris')"| D["DECODE: 1 Row (8 KB) -> 32 Layers (Reads ALL 16 GB Static Weights Again!)"]
    KV <-->|"Reads 5 old notes, appends 1 new note (+128 KB)"| D
    D --> H2["Exit Door: 1 Row x Dictionary -> Sample '.' -> Repeat until Stop Token"]
```

---

## Stop 5: What Lives in GPU RAM—and What Actually Moves?

Now let's answer the two most important systems questions in this entire book:
1. **What actually travels back and forth between GPU RAM and the compute cores during one token?**
2. **After `" Paris"` prints on your screen, what state inside the machine actually changed?**

To see this clearly, picture the physical layout of a modern GPU (like an NVIDIA H100). A GPU has **two** wildly different kinds of memory:

- **GPU RAM (HBM — High Bandwidth Memory):** Massive storage (80 GB on an H100) built by stacking DRAM chips vertically like tiny skyscrapers millimeters away from the GPU die. This is where the 16 GB model, the KV cache, and everything big has to live.
- **On-Chip SRAM (Registers, L1/Shared Memory, L2 Cache):** Tiny, blazing-fast workspace (~116 MB total across an H100—over **700 times smaller** than HBM, but ~10× faster to read) etched directly onto the compute silicon right beside the math units.

The math units (**Tensor Cores**) can *only* multiply numbers that are sitting right in front of them in on-chip SRAM. They cannot multiply directly inside HBM.

Because 16 GB of static weights cannot possibly fit inside 116 MB of on-chip SRAM, **data has to commute back and forth constantly**:

1. **Static weights flow one-way: HBM → SRAM → trash.** For Layer 1, the GPU streams ~436 MB of weights from HBM into SRAM, multiplies them against your activation row, and immediately overwrites that SRAM with Layer 2's 436 MB. The weights are *never* written back to HBM because they never change.
2. **Activations mostly stay small and temporary.** At Layer 1's exit, your 8 KB (or 40 KB) updated activation row passes straight to Layer 2, overwriting the old row. Intermediate attention scores and temporary buffers are created, consumed, and discarded on the fly.
3. **The KV Cache flows BOTH ways: HBM → SRAM (read old notes) and SRAM → HBM (append new note).** At every layer, the GPU pulls all previous tokens' Key/Value notes from HBM into SRAM so the new token can read them—and writes the brand-new token's 4 KB Key/Value note back out to HBM so it survives for every future step.

Now look at the exact **Before vs. After Freeze-Frame** of GPU RAM for our Llama 3 8B server:

| Memory Region in GPU RAM (HBM) | Mutability | Before Pressing Enter | After Prefill (`" Paris"` printed) | After Decode Step 1 (`"."` printed) |
| :--- | :--- | :--- | :--- | :--- |
| **Static Model Weights** (Embeddings + 32 Layers + `lm_head`) | Read-only (frozen) | **16.06 GB** | **16.06 GB** *(unchanged)* | **16.06 GB** *(unchanged)* |
| **KV Cache** (32 drawers of K/V notes) | Persistent, append-only | **0 KB** | **640 KB** *(5 tokens × 128 KB)* | **768 KB** *(+128 KB appended!)* |
| **Activations & Temp Scratchpad** | Ephemeral (overwritten) | **0 KB** | **~0 KB** *(freed/reused)* | **~0 KB** *(freed/reused)* |

Read that middle row again—it clears away half the mysticism surrounding AI in one glance.

When an LLM answers your question, **the model itself does not change at all**. Its 16.06 GB of static weights are bit-for-bit identical before, during, and after your conversation. The *only* persistent state inside GPU RAM that changed when `" Paris"` was processed was **128 kilobytes appended to the KV cache** (4 KB per layer × 32 layers).

Close the browser tab and end the session, and the server marks those 768 KB of KV cache free. Every trace of France, Paris, and your prompt vanishes from the machine. The GPU sits back at 16.06 GB, spotless, waiting for the next user.

---

## The Whole Machine in 25 Lines of Python

If you want to verify that nothing was hidden up our sleeve, here is the entire conceptual loop of a modern LLM—prefill, decode, static weights, activations, KV cache, and dictionary lookup—stripped down to plain code:

```python
def run_llm(prompt_text: str, static_weights, tokenizer, max_new_tokens: int = 20):
    # 1. FRONT DOOR (CPU): Text -> Token IDs
    token_ids = tokenizer.encode(prompt_text)                 # e.g., [791, 6864, 315, 9822, 374]
    kv_cache = [([], []) for _ in range(32)]                  # Persistent GPU RAM state: 32 empty drawers

    # 2. PREFILL: Push ALL prompt tokens through together (T = 5)
    X = static_weights.embed_table[token_ids]                 # Activation matrix: [5, 4096] (40 KB)
    for layer_idx, layer_W in enumerate(static_weights.layers):
        X = attention_and_append_kv(X, layer_W.attn, kv_cache[layer_idx])
        X = feed_forward(X, layer_W.ffn)                      # X @ W: updates all 5 rows

    # 3. EXIT DOOR: Only the LAST row votes on the next word
    logits = X[-1] @ static_weights.lm_head                   # [1, 4096] @ [4096, 128256] -> 128,256 scores
    next_id = sample(softmax(logits))                         # e.g., 12366 -> " Paris"
    print(tokenizer.decode([next_id]), end="", flush=True)

    # 4. DECODE LOOP: Push ONLY the 1 brand-new token (T = 1) each step
    for _ in range(max_new_tokens - 1):
        if next_id == tokenizer.eos_id:
            break
        X = static_weights.embed_table[[next_id]]             # Activation row: [1, 4096] (8 KB!)
        for layer_idx, layer_W in enumerate(static_weights.layers):
            X = attention_and_append_kv(X, layer_W.attn, kv_cache[layer_idx])  # +4 KB to drawer
            X = feed_forward(X, layer_W.ffn)                  # Still reads ALL ~436 MB of layer_W!

        logits = X[0] @ static_weights.lm_head
        next_id = sample(softmax(logits))
        print(tokenizer.decode([next_id]), end="", flush=True)
```

Look closely at line 19 and line 22 inside that `for` loop.

Line 19 creates an 8-kilobyte row (`X`). Line 21 and Line 22 drag **16 gigabytes** of `static_weights` out of GPU RAM into the compute cores just to update that single 8-kilobyte row—so line 24 can pick **one** next word from the dictionary.

You can already feel what is about to go horribly wrong with the physics of that loop.

---

## On One Napkin: Chapter 0 Cheat Sheet

- **The Mental Model:** *The Assembly Line with a Filing Cabinet* — frozen machinery (**static weights**) bolted to 32–80 stations (**layers**), a temporary workpiece (**activation matrix**) riding down the belt, and a growing drawer of notes (**KV cache**) in GPU RAM.
- **How a Word Is Born:** Text → integer IDs (**tokens**) → starting rows of numbers (**embeddings**) → refined through every layer → final single row multiplied against the exit dictionary (**`lm_head`**) → probabilities → sampled word printed and looped back.
- **Prefill vs. Decode:**
  - **Prefill** runs all $T$ prompt tokens together as one table ($[T, d_{\text{model}}]$), populating the KV cache and outputting token #1.
  - **Decode** loops **only 1 brand-new token** ($[1, d_{\text{model}}]$) back through all layers per step, reusing the saved KV cache instead of recomputing the prompt.
- **What Lives in GPU RAM (HBM):**
  1. **Static Weights** — read-only, huge (GBs), streamed from HBM → SRAM and discarded on every token.
  2. **KV Cache** — the *only* persistent conversation state; grows linearly with every token (e.g., +128 KB/token on Llama 3 8B).
  3. **Activations & Scratchpad** — ephemeral working state, created and overwritten every layer.

---

*Now that you can watch a single token travel from your keyboard through GPU RAM and back to your screen, let's turn on a profiler and see why that 16-gigabyte weight commute brings a 700-watt supercomputer to its knees. On to Chapter 1: The Bandwidth Wall.*
