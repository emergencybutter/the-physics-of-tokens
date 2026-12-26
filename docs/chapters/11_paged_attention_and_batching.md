# Chapter 11: Virtual Memory for Tokens (PagedAttention, Continuous Batching & Prefix Caching)

> *"AI systems engineering is what happens when someone notices that a \$30,000 GPU is making the exact same memory-allocation mistake operating systems solved in 1962."*
> — The hidden thesis behind vLLM and SGLang

*In which twelve users crash an 80-gigabyte GPU while 70% of its memory sits empty, an OSDI 2022 scheduler kills static-batching bubbles, UC Berkeley imports 1960s virtual memory into CUDA attention kernels, and a radix tree makes multi-turn agent prompts nearly free.*

---

## `CUDA Out Of Memory` at 25% Utilization

You have built a sleek inference server around a 32B model. You remember Chapter 1's golden rule—*batching is the only way to climb the roofline*—so you point load traffic at the box and watch your dashboard.

Only twelve users connect. GPU compute utilization is loafing at **25%**. Then User #13 sends a prompt—and the server explodes with `CUDA Out Of Memory`.

Wait: how can you be out of memory when barely a dozen users are talking?

In September 2023, UC Berkeley PhD student **Woosuk Kwon** and colleagues (**vLLM / PagedAttention**, SOSP 2023) ran a memory profiler on the leading production serving engines of the day—including Hugging Face, FasterTransformer, and Orca. What they uncovered was jaw-dropping:

Only **20.4% to 38.2%** of the GPU's allocated KV cache memory actually held real tokens. The other **60% to 80% of HBM was wasted on empty air**.

Why? Because early LLM servers committed two classic computer-systems sins: **static batching** (locking fast users behind slow stragglers) and **contiguous worst-case memory allocation** (reserving massive uninterrupted slabs of HBM up front for tokens that would never be written).

Fixing those two sins—and adding a third trick, **prefix caching**—turned raw PyTorch loops into modern production serving engines (**vLLM**, **SGLang**, **TensorRT-LLM**) that look far more like **operating systems** than neural networks.

---

## Sin #1: Static Batching (and How Orca Killed the Straggler Bubble)

Suppose four users send requests at the same second. Under classic **static batching** (the way image-classification servers worked for a decade), the server packs all four requests into one fixed tensor batch `[4, ...]` and runs them together until *every* request finishes:

```text
  STATIC BATCHING (GPU slots sit dead waiting for the longest reply!)
  User 1: [Prefill][tok][tok][EOS] .................................. (idle!)
  User 2: [Prefill][tok][tok][tok][tok][tok][tok][tok][tok][tok][EOS] (slow straggler)
  User 3: [Prefill][tok][EOS] ....................................... (idle!)
  User 4: [Prefill][tok][tok][tok][EOS] ............................. (idle!)
  User 5: (stuck in waiting queue until User 2 finally finishes!)
```

User 3 wanted `"Yes."` (2 tokens). User 2 asked for a 500-token essay. Under static batching, User 3's slot sits locked and empty for 498 wasted decode steps, while User 5 waits outside the door.

In 2022, Gyeong-In Yu and colleagues published **Orca** (*OSDI 2022*), introducing **iteration-level scheduling**—now universally called **Continuous Batching** (or *in-flight batching*):

Instead of scheduling at the *request* level, schedule at the **single-token iteration level**. At the end of *every single decode step*, the scheduler checks who emitted an `<EOS>` stop token:
- The instant User 3 finishes at Step 2, evict User 3 immediately and slide **User 5** straight into that open slot at Step 3!

```text
  CONTINUOUS BATCHING (Orca / vLLM — zero dead slots!)
  Slot 1: [User 1 ... EOS][User 6 .................. EOS]
  Slot 2: [User 2 .................................. EOS]
  Slot 3: [User 3 EOS][User 5 ............. EOS][User 8.]
  Slot 4: [User 4 ...... EOS][User 7 ............... EOS]
```

*(How does the GPU handle mixing sequences of different lengths in the same batch? Notice that the Feed-Forward Network and linear projections operate independently on each token row—so you simply flatten all active tokens into one packed 2D matrix! Only the Attention kernel needs a small array of sequence lengths so each token reads its own KV cache!)*

Continuous batching alone delivered **2× to 10× higher throughput** under real, skewed user workloads. Yet even with Orca running, memory waste was *still* stuck at 60–80%!

---

## Sin #2: The Hotel with Non-Contiguous Rooms (PagedAttention)

Why was Orca still wasting two-thirds of GPU RAM?

Because standard CUDA attention kernels expected every request's KV cache to live in **one single contiguous slice of memory**. And when a user submits a prompt, the server has **no idea** how long the reply will be! It might stop after 15 tokens; it might ramble for 4,096 tokens.

So existing engines played it safe and **pre-allocated a contiguous slab for the maximum possible sequence length** (e.g., 4,096 or 32,768 tokens) the second a request arrived!

Picture a hotel manager who doesn't know how many nights a guest will stay—so the instant a guest checks in, the manager ropes off an entire contiguous **100-room wing** of the hotel just in case they stay 100 nights. Three types of memory waste explode immediately:
1. **Reserved waste:** The guest checks out after 2 nights; 98 rooms sat roped off and empty.
2. **Internal fragmentation:** Even if you guess a smaller upper bound, the tail stays unused.
3. **External fragmentation:** Odd-sized gaps left between checked-in guests can't fit a new contiguous reservation.

Kwon et al. (SOSP 2023) stared at that hotel mess and asked: **how did operating systems solve contiguous-memory fragmentation sixty years ago? Virtual Memory Paging!**

**PagedAttention** imports OS virtual memory directly into the GPU's KV cache manager:

1. **Chop GPU RAM into fixed-size physical KV blocks** (e.g., each block holds the Keys & Values for exactly **16 tokens**).
2. **Allocate blocks on demand, anywhere in HBM:** When a guest checks in with a 20-token prompt, hand them just **2 blocks** (32 token slots)—say Physical Block `#7` and Physical Block `#42`, which do *not* need to be adjacent in memory!
3. **Track the mapping in a tiny Block Table** (just like an OS page table!): Logical Block 0 → Physical Block `#7`; Logical Block 1 → Physical Block `#42`. When token 33 arrives, allocate any free block—say `#19`—and append it to the table.
4. **Modify the CUDA attention kernel** so that as it loops over past Keys and Values, it looks up each 16-token block's physical address in the Block Table on the fly!

```text
  REQUEST A (Logical KV Blocks)       BLOCK TABLE          PHYSICAL HBM POOL (16-tok blocks)
  ┌──────────────────────────┐        ┌──────────┐         ┌───────┬───────┬───────┬───────┐
  │ Block 0: "The capital.." │───────►│ 0 -> #7  │────┐    │ #0    │ ...   │ #7 [A0]│ #8   │
  │ Block 1: "is Paris, ..." │───────►│ 1 -> #42 │──┐ │    ├───────┼───────┼───────┼───────┤
  └──────────────────────────┘        └──────────┘  │ │    │ #19   │ ...   │ #42[A1]│ #43  │
                                                    │ └───►└───────┴───────┴───────┴───────┘
  Max waste per active request: < 1 block (at most 15 token slots -> under 4% waste!)
```

Look what happens overnight:
- **KV memory waste plummets from 60–80% down to under 4%** (only the partially filled *last* block of each active sequence)!
- **Copy-on-Write (CoW) sharing becomes free!** Suppose you ask the model to generate 4 candidate answers in parallel (`n = 4` sampling, or beam search, or GRPO rollouts in Chapter 10!). All 4 branches share the *exact same physical prompt blocks* (`ref_count = 4`)—**zero duplicate HBM!** The moment Branch 1 and Branch 2 diverge inside the final shared block, the engine performs a standard OS Copy-on-Write on just that 1 block.
- **Result in SOSP 2023:** **vLLM** lifted serving throughput **2× to 4×** over FasterTransformer and Orca at comparable latency—simply because recovering 65% of wasted HBM let the engine pack **3× bigger batches** and climb Chapter 1's roofline!

> [!NOTE]
> **Historical Detour — Tom Kilburn's 1962 Manchester Atlas**
>
> In 1962, Professor Tom Kilburn's team at the University of Manchester switched on the **Ferranti Atlas**, the world's first supercomputer with hardware **paged virtual memory**. Atlas sliced physical core memory into fixed 512-word pages and mapped virtual addresses through a page-address register so multiple programs could share scarce RAM without contiguous allocation gaps. Sixty-one years later, vLLM took Tom Kilburn's exact page-table blueprint—down to reference counts and Copy-on-Write—and bolted it onto an 80 GB NVIDIA GPU running 128K-token transformers. Good systems ideas never die; they just wait for faster hardware.

---

## Sin #3: Recomputing the Exact Same Prompt a Thousand Times (RadixAttention & Prefix Caching)

Now look at how real 2025–2026 LLM workloads actually behave:
- **Multi-turn chat:** Turn 1 sends 500 tokens. Turn 2 re-sends those exact 500 tokens + Turn 1's reply + 100 new tokens. Turn 10 re-sends the first 9 turns all over again!
- **Coding agents & tool-use harnesses:** Every single tool call re-sends the exact same **8,000-token system prompt + tool JSON schemas + repo summary**!
- **Enterprise APIs:** 10,000 users all hit the same customer-support prompt template prefix.

Remember Chapter 0's causal masking law: **the Keys and Values of tokens 1 through 8,000 depend *only* on tokens 1 through 8,000!** If Request B starts with the exact same 8,000-token system prompt as Request A, its KV cache for those 8,000 tokens is **bit-for-bit identical**!

Yet early servers threw away Request A's KV blocks the instant Request A finished—forcing the GPU to painfully re-prefill the exact same 8,000 tokens over and over again!

In late 2023 / NeurIPS 2024, **Lianmin Zheng** and colleagues introduced **SGLang** and **RadixAttention** (and vLLM quickly added **Automatic Prefix Caching** using block content hashing):

Instead of deleting KV blocks when a request finishes, **keep finished KV blocks alive in HBM organized inside a Radix Tree (prefix trie)**—just like an operating system's **file-system page cache**!

```text
                         [ Root ]
                            │
             [ System Prompt + Tool Schemas (8,000 tok) ]   ◄── Computed ONCE, shared by ALL users!
                    ╱                        ╲
     [ User A: Turn 1 (600 tok) ]      [ User B: Turn 1 (400 tok) ]
            │
     [ User A: Turn 2 (120 tok) ]   ◄── Only prefills 120 NEW tokens! (98.6% cache hit!)
```

When a new request arrives:
1. Walk down the **Radix Tree** matching token IDs against cached prefixes.
2. Hit an 8,600-token prefix match? **Zero prefill FLOPs for those 8,600 tokens!** Just point the new request's Block Table straight at those immutable cached physical KV blocks and prefill *only* the 120 brand-new tokens!
3. When GPU RAM fills up, evict the **Least Recently Used (LRU)** leaf nodes from the Radix Tree (or offload warm prefixes to cheap host CPU DRAM / NVMe SSD via KV cache tiering!).

*(Quick practical prompt-engineering tip straight from silicon physics: **never put a dynamic timestamp down to the second—like `"Current time: 11:42:07"`—at the very top of your system prompt!** Changing even ONE token at position 5 invalidates the entire 8,000-token prefix hash downstream and destroys your prefix cache hit rate! Always put static instructions and tool schemas first, and dynamic per-request variables last.)*

---

## Back-of-the-Envelope Lab: Putting the OS Together

**Setup:** You serve an agentic coding assistant using **Llama 3 8B** (`128 KB/token` KV cache, `60 GB` HBM available for KV blocks on 1× H100). Every agent loop sends a shared **10,000-token system + repo prefix** plus **500 unique tokens** per turn.

1. **Without PagedAttention (naive 32K contiguous pre-allocation):**
   - Each request reserves $32{,}768 \times 128 \text{ KB} = \mathbf{4.0 \text{ GB}}$ up front.
   - Max concurrent requests: $60 / 4.0 = \mathbf{15 \text{ requests}}$.
2. **With PagedAttention (16-token blocks, no prefix caching):**
   - Each request actually uses only $10{,}500 \times 128 \text{ KB} = \mathbf{1.28 \text{ GB}}$.
   - Max concurrent requests jumps to $60 / 1.28 \approx \mathbf{46 \text{ requests}}$ (**3× higher concurrency!**).
3. **With PagedAttention + RadixAttention Prefix Caching (shared 10,000-token prefix stored ONCE!):**
   - The shared 10,000-token prefix eats **1.22 GB total** across the entire server!
   - Each additional concurrent agent only consumes its **500 unique tokens**: $500 \times 128 \text{ KB} = \mathbf{64 \text{ MB}}$!
   - Max concurrent agents on the exact same single H100: $(60 - 1.22) / 0.064 \approx \mathbf{918 \text{ concurrent agents}}$—AND Time-to-First-Token drops **20×** because you prefill 500 tokens instead of 10,500!

---

## On One Napkin: Chapter 11 Cheat Sheet

- **An LLM Server Is an Operating System:**
  1. **Scheduler = Continuous Batching (Orca):** Swap finished requests out and new ones in at every single token step—zero straggler bubbles.
  2. **Virtual Memory = PagedAttention (vLLM):** Slice KV caches into non-contiguous 16-token physical blocks mapped via a Block Table (*The Hotel with Non-Contiguous Rooms*)—cutting memory waste from 60–80% to <4% and enabling Copy-on-Write sharing.
  3. **Page Cache = RadixAttention / Prefix Caching (SGLang / vLLM):** Keep completed KV blocks in an LRU Radix Tree so shared system prompts and multi-turn histories skip prefill completely.
- **Golden Prompt Rule:** Keep static content strictly at the *front* of your prompt and dynamic timestamps/user inputs at the *end*, or you bust the prefix cache on every call.

---

*We just packed hundreds of concurrent users onto one GPU with near-zero memory waste. Now watch what breaks the instant ONE of those users pastes a 64,000-token PDF into the chat: every other user on the server suddenly freezes for two full seconds. Welcome to Chapter 12: Splitting the Brain.*
