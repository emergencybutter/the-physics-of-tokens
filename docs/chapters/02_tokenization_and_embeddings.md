# Chapter 2: The Tax on Every Word (Tokenization & Embeddings)

> *"I want to build a model that reads English, Python, and Japanese—so naturally, I will start with a 1994 file-compression algorithm from C Users Journal."*
> — Nobody, out loud, yet almost every frontier LLM in production

*In which a 70-billion-parameter model that can debug a Linux kernel race condition fails to count the `r`s in `"strawberry"`, a Reddit username breaks GPT-3, and a "boring" dictionary choice quietly hijacks two gigabytes of your GPU RAM.*

---

## The Strawberry Paradox

Ask a frontier LLM to write a lock-free ring buffer in Rust, and it will produce clean atomic memory orderings on the first try. Ask an older or non-reasoning LLM a question a six-year-old solves in two seconds—*"How many `r`s are in `strawberry`?"*—and watch it confidently answer **`2`**.

It isn't bad at counting. It is blind to letters.

Remember Stop 1 of Chapter 0: an LLM never reads characters. Before the GPU ever sees your prompt, a small CPU preprocessor called a **tokenizer** chops your string into integer IDs drawn from a fixed dictionary (vocabulary). In many BPE tokenizers, `"strawberry"` does not arrive as ten letters `[s, t, r, a, w, b, e, r, r, y]`. It arrives as two or three opaque integer crates—say, `["str", "aw", "berry"]` or `["straw", "berry"]`—say ID `496` followed by ID `675` and ID `15717`.

Once `"berry"` turns into integer `15717`, the model has no direct access to the letters welded inside it. To count the `r`s, the model has to rely on memorized trivia from training data about what spelling usually corresponds to crate #15717—a feat roughly equivalent to guessing how many red socks are inside a sealed shipping container solely by reading the serial number stenciled on the steel door.

That quirky spelling bug is only the visible tip of the iceberg. Tokenization is not string-splitting housekeeping. It is a **compression vs. compute negotiation** that directly sets:
1. How many tokens every prompt costs (and therefore your API bill, latency, and **quadratic attention cost**).
2. How fairly the model treats code, math, and non-English languages.
3. How many gigabytes of precious GPU RAM vanish into the front-door embedding table and the exit dictionary (`lm_head`) before Layer 1 even runs.

---

## Why Not Just Feed Raw Bytes?

Every systems engineer who first encounters BPE asks the exact same sensible question: *"Why build a weird 128,256-entry dictionary at all? Why not just use a 256-entry dictionary—one entry per UTF-8 byte—so the model sees every letter, every digit, and every Unicode character directly?"*

Run the roofline math from Chapter 1 and the answer hits you like a brick.

In English text, an average modern subword token packs roughly **3.8 to 4.2 characters (bytes)** into a single integer ID. Switch to raw UTF-8 bytes and every single sequence gets **~4× longer**:

- **Decode steps jump 4×:** Generating a 500-word reply now requires ~4× as many sequential forward passes through the entire model—hauling all 64 GB of static weights out of HBM **4 times more often** to say the exact same thing! Your 42 words/sec model just dropped to ~10 words/sec.
- **KV cache balloons 4×:** Every layer now has to file 4× as many Key/Value notes in GPU RAM to remember the same page of text.
- **Self-attention math explodes 16×:** During prefill, every token compares its Query against every earlier Key—a cost proportional to sequence length squared ($N^2$). Multiply $N$ by 4 and $N^2$ jumps by **$4^2 = 16\times$**.

Pure byte-level models (like Meta's Byte Latent Transformer research or MegaByte) have to invent elaborate hierarchical patching layers just to claw back that 4× sequence-length penalty. For standard transformers, feeding raw bytes is paying a 4× latency tax and a 16× attention tax just to read `"strawberry"` one letter at a time.

So you swing the pendulum the other way: *why not put every word in the Oxford English Dictionary—plus every common phrase—into a 1,000,000-entry vocabulary?*

Now check the other wall: **the front-door and exit-door weight matrices**.

Recall Chapter 0:
- The **front-door embedding table** has shape `[vocab_size, d_model]`.
- The **exit dictionary (`lm_head`)** has shape `[d_model, vocab_size]`.

On a model with `d_model = 4,096` (Llama 3 8B) in BF16 (2 bytes/param):
- At `vocab_size = 32,000` (Llama 2): each table is $32{,}000 \times 4{,}096 \times 2 \text{ bytes} = \mathbf{262 \text{ MB}}$ (`524 MB` total for both).
- At `vocab_size = 128,256` (Llama 3): each table is $128{,}256 \times 4{,}096 \times 2 \text{ bytes} = \mathbf{1.05 \text{ GB}}$ (**2.10 GB** total—over 13% of an 8B model's entire parameter budget spent just on the front and back doors!).
- At `vocab_size = 1,000,000`: each table balloons to **8.19 GB** (**16.4 GB** total!). Worse, at the end of *every single decode step*, the GPU has to haul an 8.19 GB `lm_head` matrix out of HBM and run a million-way softmax just to pick one word—plus rare vocabulary entries almost never appear during training, leaving millions of rows starved of gradient updates.

---

## The Shipping Container Yard (How BPE Actually Works)

To picture modern tokenization, think of **the Shipping Container Yard**.

Shipping one loose sock across the Pacific at a time (raw bytes) wastes cargo ships on empty scheduling overhead. Building a bespoke steel crate for every rare combination of household junk (a million-word dictionary) leaves your warehouse choked with crates you ship once a decade.

So modern LLMs settle in the middle using **Byte-Pair Encoding (BPE)**—a greedy statistical crating algorithm.

Here is how a BPE tokenizer builds its dictionary offline, before model training ever begins:

1. **Start with the 256 raw bytes** (`0x00` through `0xFF`). Because every string in UTF-8 is a sequence of bytes, starting here guarantees **zero `<UNK>` (unknown) tokens**: even a brand-new emoji, a typo in Cyrillic, or raw binary gibberish can always fall back to raw bytes.
2. **Pre-tokenize with a regex** (a crucial guard): Before merging anything, split the training text along whitespace, punctuation, and digit boundaries using a regular expression so BPE doesn't greedily weld `"dog."`, `"dog,"`, and `"dog!"` into three wasteful separate tokens. Notice also why modern tokenizers glue a leading space onto the front of words (`" capital"`, `" France"`): it saves spending an entire separate token on every single space bar press!
3. **Count adjacent pairs and merge the winner:** Scan the training corpus, find the most frequent adjacent pair of tokens (say, `'t'` + `'h'` → `'th'`), mint a brand-new integer ID (`256`) for `'th'`, and replace every occurrence.
4. **Repeat until you hit your target `vocab_size`** (e.g., 128,000 merges later, `'th'` + `'e'` became `'the'`, `'in'` + `'g'` became `'ing'`, `'    '` four-space Python indents became one single token, and common whole words like `' capital'` got their own sealed crates).

```python
# Core BPE training loop in ~15 lines of plain Python
from collections import Counter

def train_bpe(byte_seq: list[int], num_merges: int) -> dict[tuple[int, int], int]:
    merges = {}
    tokens = list(byte_seq)
    for i in range(num_merges):
        # 1. Count every adjacent pair currently in the stream
        pairs = Counter(zip(tokens, tokens[1:]))
        if not pairs:
            break
        best_pair = max(pairs, key=pairs.get)
        new_id = 256 + i
        merges[best_pair] = new_id

        # 2. Replace every occurrence of best_pair with new_id
        merged, idx = [], 0
        while idx < len(tokens):
            if idx < len(tokens) - 1 and (tokens[idx], tokens[idx + 1]) == best_pair:
                merged.append(new_id)
                idx += 2
            else:
                merged.append(tokens[idx])
                idx += 1
        tokens = merged
    return merges
```

When inference runs later, encoding a prompt simply replays that exact ordered list of `merges` on your UTF-8 bytes. Decoding is even simpler: look up each integer ID's byte string in the table and concatenate them back into UTF-8 text.

> [!NOTE]
> **Historical Detour — From a 1994 C Magazine to the Front Door of AI**
>
> Byte-Pair Encoding was never meant for linguistics. In February 1994, a software engineer named Philip Gage published a short article in *The C Users Journal* titled *"A New Algorithm for Data Compression."* Memory was tight on 1990s PCs, and Gage wanted a simple compression scheme whose decompressor fit in a tiny loop: scan a file for the most common two-byte pair, swap it for an unused byte value, and store the small substitution table at the top of the file.
>
> Twenty-two years later, in 2016, Rico Sennrich, Barry Haddow, and Alexandra Birch (*"Neural Machine Translation of Rare Words with Subword Units"*) adapted Gage's trick to split rare words into frequent subwords for translation models. Three years after that, OpenAI's GPT-2 (2019) applied BPE directly over raw UTF-8 bytes with a 50,257-entry vocabulary—and a 1994 C programming hack became the permanent front door of modern artificial intelligence.

---

## When the Container Yard Breaks: Numbers, Glitch Tokens, and Multilingual Taxes

Because BPE is purely a frequency-based compressor—it knows nothing about arithmetic, spelling, or human fairness—it creates three notorious real-world engineering headaches:

### 1. Arithmetic & Digit-Splitting Quirks
In early BPE tokenizers (like GPT-2/GPT-3), numbers merged purely by frequency: `"1999"` might be 1 token, `"2024"` 1 token, while `"3807"` split into `["380", "7"]` and `"38075"` split into `["38", "075"]`. Adding two numbers when the decimal place shifts arbitrarily inside random 2- and 3-digit crates is a nightmare.

Modern tokenizers hack around this directly in the pre-tokenization regex:
- **Llama 3** (using OpenAI's `tiktoken` regex style) caps numeric chunks at **1 to 3 digits** (`\p{N}{1,3}`), keeping place-value grouping predictable.
- **DeepSeek, Qwen, and Gemma** go even further and split **every single digit** (`0`–`9`) into its own 1-character token—trading slightly longer numeric sequences for vastly cleaner step-by-step math!

### 2. The "SolidGoldMagikarp" Glitch Tokens
In January 2023, researchers Jessica Rumbelow and Matthew Watkins ran k-means clustering over the embedding vectors of GPT-2/GPT-3's vocabulary and stumbled onto a cluster of bizarre, haunted strings sitting right near the center of the vector space: `' SolidGoldMagikarp'`, `' petertodd'`, `' StreamerBot'`, `' attrot'`.

When they asked GPT-3 to simply repeat the word `' SolidGoldMagikarp'`, the model lost its mind—hallucinating wildly, outputting unrelated words, or randomly insulting the user.

What happened? **Tokenizer-training mismatch.** The BPE tokenizer had been trained on an unfiltered web scrape that included Reddit's `r/counting` subreddit, where a prolific user named `SolidGoldMagikarp` posted thousands of times—enough for BPE to mint a dedicated single-crate token for their username. Later, when the model's *actual pre-training corpus* was cleaned and deduplicated, those Reddit counting threads were filtered out. The token ID stayed welded into the dictionary, but its row in the embedding table almost **never received a single gradient update** during training—an untrained, radioactive vector hiding in production! Modern labs now run automated under-trained token audits (like 2024's *"Fishing for Magikarp"* detector) before shipping any checkpoint.

### 3. The Multilingual "Token Fertility" Tax
**Token fertility** is the average number of tokens required to encode one word in a given language. Because web-heavy tokenizer corpora skew heavily toward English and code, English often runs at ~1.3 tokens/word—while agglutinative or non-Latin languages (Hindi, Thai, Burmese, Georgian, Arabic) in older 32K tokenizers burned **4× to 10× more tokens** to say the exact same sentence!

Remember Chapter 1's physics: if Tamil takes 5× more tokens than English, Tamil users silently suffer **5× higher latency, 5× shorter effective context windows, 5× larger KV caches, and 5× higher API bills**.

That is the real reason modern vocabularies exploded upward between 2023 and 2026:

| Model Family | Year | Vocab Size | Tokenization Notes | Weight Tying (`embed` == `lm_head`)? |
| :--- | :--- | :--- | :--- | :--- |
| **Llama 2** | 2023 | 32,000 | SentencePiece BPE; English-heavy, high fertility on code & non-Latin | Untied |
| **Llama 3** | 2024 | 128,256 | `tiktoken` BPE; **~15% fewer tokens** than Llama 2 on English/code, much better multilingual | Untied (8B/70B/405B); **Tied** on small 1B/3B |
| **DeepSeek-V3** | 2024 | 129,280 | Byte-level BPE tuned heavily for English, Chinese, and code | Untied |
| **Qwen2.5 / Qwen3** | 2024–26 | 151,936 | Byte-level BPE; single-digit splitting, strong CJK & multilingual compression | Tied on small models; untied on large |
| **Gemma 2 / Gemma 3** | 2024–25 | 256,000–262,144 | Massive multilingual & code vocab, single digits, whitespace-preserving | **Tied** (crucial on 2B–27B models!) |

Look at that rightmost column: **Weight Tying**.

On a small 2B or 3B model with a huge 128K–256K vocabulary, keeping two separate `[vocab_size, d_model]` tables would burn 25–40% of the entire model's parameter count just at the front and exit doors! **Weight tying** (Press & Wolf, 2017) literally reuses the exact same matrix in HBM for both the front-door embedding lookup and the exit-door `lm_head` transpose—cutting embedding VRAM in half. On larger models (8B, 70B, 671B), labs usually **untie** them because reading a word (`embed`) and predicting a word (`lm_head`) benefit from slightly different geometries, and 1–2 GB is a smaller slice of a 64–140 GB budget.

```mermaid
flowchart LR
    V1["Small Vocab (32K)"] -->|"Shorter lm_head (262 MB)"| P1["Longer Sequences (+15-50% tokens) -> More Decode Steps & Bigger KV Cache"]
    V2["Large Vocab (128K-256K)"] -->|"Fewer Tokens per Prompt (-15%+)"| P2["Bigger lm_head (1-2+ GB) -> Heavier Final Softmax & Risk of Rare/Untrained Tokens"]
```

---

## Back-of-the-Envelope Lab: Pricing `lm_head` at 32K vs. 256K

Let's put hard bytes and milliseconds on the vocabulary trade-off using Chapter 1's H100 SXM5 (`3.35 TB/s` HBM3, `989 TFLOPS` BF16).

**Setup:** Consider a compact **8B-class model** ($d_{\text{model}} = 4{,}096$) in BF16 (2 bytes/param) with **untied** embeddings. Compare two dictionary sizes: **32,000** vs. **256,000**.

### 1. Memory Footprint (`embed_tokens` + `lm_head`)
- **32K vocab:** $2 \times (32{,}000 \times 4{,}096 \times 2 \text{ bytes}) = \mathbf{524 \text{ MB}}$ (~3.3% of a 16 GB model).
- **256K vocab:** $2 \times (256{,}000 \times 4{,}096 \times 2 \text{ bytes}) = \mathbf{4.19 \text{ GB}}$ (**over 26%** of a 16 GB model!).
- *Hardware lesson:* That is why Google's Gemma family (256K vocab) **ties** `embed_tokens` and `lm_head` on its 2B–27B models—immediately saving 2.1 GB of HBM on an 8B-class design.

### 2. Decode Latency Tax of the Exit Dictionary
At the end of *every* decode step, your single `[1, 4096]` row has to stream the entire `lm_head` matrix out of HBM:
- **32K vocab (`lm_head` = 262 MB):** $\frac{0.262 \text{ GB}}{3{,}350 \text{ GB/s}} = \mathbf{0.078 \text{ ms/token}}$.
- **256K vocab (`lm_head` = 2.10 GB):** $\frac{2.10 \text{ GB}}{3{,}350 \text{ GB/s}} = \mathbf{0.627 \text{ ms/token}}$—an extra **0.55 ms** on every single token!

### 3. Try This Yourself — Does the Bigger Vocab Still Win?
Suppose going from 32K → 256K adds **0.55 ms** to every decode step on our 16 GB model (raising a step from ~4.8 ms to ~5.35 ms, about **+11.5% slower per token**), *but* compresses your text by **20%** (so a 500-token reply shrinks to 400 tokens).

Which one finishes the reply faster?
- **32K vocab:** $500 \text{ tokens} \times 4.80 \text{ ms} = \mathbf{2.40 \text{ seconds}}$.
- **256K vocab:** $400 \text{ tokens} \times 5.35 \text{ ms} = \mathbf{2.14 \text{ seconds}}$—**11% faster end-to-end**, *and* 20% less KV cache in GPU RAM!

Notice the hidden training twist, though: during **training**, you compute `lm_head` logits for *every* token in the batch (not just the last row!). At `batch × seq_len = 32,768` tokens and `vocab_size = 256,000` in FP32, the logits tensor alone (`32,768 × 256,000 × 4 bytes`) explodes to **33.5 GB**—enough to OOM an H100 on the very last line of the forward pass unless you use chunked **fused cross-entropy kernels** (like Apple's Cut Cross-Entropy / Liger-Kernel) that never materialize the full logits matrix in HBM!

---

## On One Napkin: Chapter 2 Cheat Sheet

- **The Mental Model:** *The Shipping Container Yard* — BPE packs frequent byte runs into standardized integer crates. It cuts sequence length ~4× (saving 4× decode steps and 16× attention math over raw bytes), but blinds the model to characters welded inside each crate (`"strawberry"`).
- **The Vocabulary Trade-Off:**
  - **Too small (32K):** Long sequences, brutal multilingual token fertility, higher KV cache & decode step counts.
  - **Too big (128K–256K+):** Bloated `embed` and `lm_head` tables (1–4+ GB), heavier final softmax, and risk of under-trained "glitch tokens" (`SolidGoldMagikarp`).
- **Modern Best Practices (2024–2026):** Byte-level UTF-8 BPE (zero `<UNK>`), `128K–256K` vocabularies, regex-isolated digits (1–3 digits or single-digit splitting), weight tying on small models (<4B–9B), and chunked cross-entropy during training so logits don't OOM HBM.

---

*Now that your text has survived the container yard and entered the GPU as crisp activation rows, let's step inside one of the 32 workstations on the assembly line. Everyone says modern LLMs still use the 2017 Transformer—so why does a 2026 transformer block look almost nothing like the original paper's diagram? On to Chapter 3.*
