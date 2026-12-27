# Chapter 10: From Next-Token Predictor to Reasoner (Post-Training, RLVR & Test-Time Compute)

> *"Wait, wait. Wait. That's an aha moment I can flag here."*
> — DeepSeek-R1-Zero, spontaneously interrupting its own algebra derivation mid-rollout after pure reinforcement learning (January 2025)

*In which a raw pre-trained model tries to autocomplete your question with more questions, human-preference training hits a sycophancy wall, and a critic-free reinforcement learning algorithm unlocks models that spend thousands of inference tokens thinking before they answer.*

---

## Why a Base Model Won't Answer Your Question

Finish spending \$50 million pre-training a 405-billion-parameter base model on 15 trillion tokens of internet text, code, and books. Boot it up and type:

`What is the capital of France?`

A raw **base model** is just as likely to reply:

```text
What is the capital of Germany?
What is the capital of Spain?
What is the capital of Italy?
(See Answer Key on page 42.)
```

Nothing is broken. The base model did *exactly* what pre-training paid it to do: predict the most statistically plausible continuation of an internet document—and `"What is the capital of France?"` looks suspiciously like Question #1 on a middle-school geography worksheet!

Pre-training builds the **engine and the library**—raw world knowledge, syntax, coding patterns, and mathematical intuition compressed into static weights. Turning that wild autocomplete engine into a helpful assistant—and then into a genuine multi-step **reasoner**—is the job of **Post-Training**.

And in 2024–2026, a quiet pivot inside post-training completely rewrote the economics of LLM serving.

---

## The Three Eras of Post-Training

Think of post-training through one sticky contrast: **The Flight Simulator vs. The Grading Rubric**.

### Era 1: Supervised Fine-Tuning (SFT) — *Watching Videos of Good Pilots*
The first fix (popularized by OpenAI's **InstructGPT**, Ouyang et al., March 2022) is **Supervised Fine-Tuning (SFT)**. Hire human writers—or distill high-quality synthetic dialogues—to create tens of thousands of clean `(User Prompt → Ideal Assistant Reply)` transcripts, and continue standard next-token training on those examples for a few epochs.

SFT is remarkably effective at teaching **format, style, and persona** (*"when a user asks a question, answer directly instead of printing Question #2"*). What SFT *cannot* do well is teach deep reasoning beyond the quality of its demonstrations: imitating transcripts teaches a student to look like a smart pilot, not to recover when an engine flames out in a crosswind.

### Era 2: Preference Alignment (RLHF/PPO & DPO) — *Asking Passengers How the Landing Felt*
To make models genuinely helpful, harmless, and concise, labs added a second stage: **RLHF (Reinforcement Learning from Human Feedback)**.

1. Have the SFT model generate two replies (`A` and `B`) to the same prompt; ask human raters which one they prefer.
2. Train a separate **Reward Model** to predict human preference scores.
3. Optimize the LLM (**Policy / Actor**) using **PPO (Proximal Policy Optimization)** to maximize the Reward Model's score while staying close to the original SFT model (**Reference Model**) via a KL-divergence penalty so it doesn't collapse into gibberish.

Look at the brutal **GPU memory nightmare of PPO**: during training, you have to keep **four massive neural networks alive in GPU RAM simultaneously**—the **Actor** (trainable), the **Reference Model** (frozen copy), the **Reward Model** (frozen), and a giant trainable **Critic (Value Network)** of the *exact same size as the LLM* whose job is estimating expected future reward at every single token! On a 70B model, PPO demands 2× the trainable parameters and optimizer states—burning entire clusters just to run alignment.

In May 2023, Rafael Rafailov and colleagues at Stanford offered a huge relief with **DPO (Direct Preference Optimization)**: a neat closed-form mathematical substitution that eliminated both the Reward Model and the RL Critic completely, training directly on `(chosen, rejected)` pairs using a simple classification-like loss!

Yet *both* RLHF and DPO share the same fundamental ceiling: **human preference is fuzzy, noisy, and easy to game**. Humans routinely upvote long, confident, politely formatted wrong answers over terse correct ones (**sycophancy** and **reward hacking**). Worse, you cannot hire enough human PhDs to grade 10,000-token mathematical proofs or complex multi-file compiler bugs!

### Era 3: RLVR & GRPO (2024–2026) — *Putting the Pilot in an Unforgiving Physics Simulator*
Wait: in math, coding, formal logic, and tool-using software engineering, you **don't need a fuzzy human preference model at all!**

- Did the generated Python patch pass all 47 pytest unit tests? **1.0** or **0.0**.
- Does the boxed final algebra answer match the symbolic ground truth? **1.0** or **0.0**.
- Did the SQL query execute and return the exact expected rows? **1.0** or **0.0**.

That shift—from fuzzy human-rated reward models to deterministic, programmatic verifiers—is called **RLVR (Reinforcement Learning with Verifiable Rewards)**. And its workhorse algorithm is **GRPO (Group Relative Policy Optimization)**, introduced by Zhihong Shao et al. in *DeepSeekMath* (February 2024) and vaulted into global fame by **DeepSeek-R1** (January 2025).

Look how **GRPO** kills PPO's giant Critic network with a brilliant systems shortcut:

Instead of training a separate 671B-parameter Critic model to guess whether a reply was "better than average," **just sample a group of $G$ candidate replies** (say, $G = 16$ or $64$) from the current model for the exact same prompt! Grade all $G$ replies with the deterministic verifier ($r_1, r_2, \dots, r_G$), and compute each reply's **advantage** directly against its own group's mean and standard deviation:

$$A_i = \frac{r_i - \text{mean}(r_1, \dots, r_G)}{\text{std}(r_1, \dots, r_G) + \epsilon}$$

```python
# Core GRPO advantage calculation (zero Critic network needed!)
import numpy as np

def grpo_advantages(rewards: list[float], eps: float = 1e-8) -> np.ndarray:
    """Given verifier scores (0.0 or 1.0) for G sampled completions of one prompt,
    reinforce the winners above the group baseline and suppress the losers."""
    r = np.array(rewards, dtype=np.float32)
    return (r - r.mean()) / (r.std() + eps)

# Suppose 3 of 8 sampled proofs passed the math verifier (1.0) and 5 failed (0.0):
print(grpo_advantages([1, 0, 0, 1, 0, 1, 0, 0]).round(2))
# -> [ 1.29, -0.77, -0.77,  1.29, -0.77,  1.29, -0.77, -0.77 ]
```

Zero Critic network—cutting RL training VRAM roughly in half! Every completion that solved the problem gets pushed up (`+1.29`); every completion that stumbled gets pushed down (`-0.77`).

```mermaid
flowchart LR
    Q["Verifiable Prompt (Math / Code / Logic)"] --> GEN["Generate Group of G Rollouts (Inference Engine: vLLM / SGLang!)"]
    GEN --> VER["Deterministic Verifier (Unit Tests / Math Grader -> 0 or 1)"]
    VER --> ADV["Group-Relative Advantage: (r_i - mean) / std (No Critic Model!)"]
    ADV --> UPD["Policy Gradient Update (Clipped Objective + KL Penalty)"]
    UPD -->|"Updated Weights"| GEN
```

---

## DeepSeek-R1-Zero and the Emergence of Test-Time Compute

In January 2025, DeepSeek ran one of the cleanest experiments in modern AI history: **DeepSeek-R1-Zero**.

They took their raw pre-trained **DeepSeek-V3-Base** checkpoint, **skipped Supervised Fine-Tuning completely**, gave it only two trivial rule-based rewards—(1) put your scratchpad inside `<think>...</think>` tags, and (2) get the verifiable final answer right—and turned GRPO loose for thousands of RL steps.

Watch what happened on the **AIME 2024** Olympiad math benchmark:
- Starting `pass@1` accuracy: **15.6%**.
- After pure RLVR: **71.0%** (`pass@1`)—and **86.7%** with majority voting across multiple samples, matching or beating OpenAI's o1-0912!

Even wilder than the score jump was **how** the model got there. Nobody ever showed R1-Zero a single human example of how to double-check its work or backtrack. Yet purely from maximizing verifiable accuracy under GRPO, two behaviors emerged spontaneously:
1. **Spontaneous self-verification & backtracking ("the aha moment"):** Midway through an algebra derivation, the model began writing *"Wait, wait. Wait. Let's re-evaluate this step..."*, catching its own sign errors, abandoning dead-end paths, and trying fresh approaches.
2. **Test-time compute scaling:** As RL progressed, the model's average `<think>` length grew organically from a few hundred tokens to **thousands of tokens** on hard problems—discovering on its own that spending extra **inference-time decode tokens** acts like an external scratchpad that dramatically increases effective intelligence!

*(Real-world engineering footnote: pure R1-Zero had hilarious warts—it sometimes switched mid-sentence between English and Chinese inside `<think>` tags and produced hard-to-read formatting. For the flagship **DeepSeek-R1**, DeepSeek simply prepended a small **cold-start SFT** stage of a few thousand clean reasoning examples before running RLVR + general helpfulness alignment. And then they uncovered an equally huge surprise: **distilling** DeepSeek-R1's generated reasoning traces via plain SFT into small 7B, 14B, and 32B dense models **crushed** running direct RLVR on those small models from scratch!)*

> [!NOTE]
> **Historical Detour — AlphaZero for Language (Eight Years Later)**
>
> In 2017, DeepMind's **AlphaZero** stunned the world by discarding human grandmaster games entirely and learning Go, chess, and shogi from pure self-play against an exact, uncheatable rulebook. For seven years, AI researchers wondered why that exact same magic didn't work for LLMs. The missing piece wasn't the neural network—it was the **rulebook**. Free-form conversation has no exact win/loss detector, so RLHF got stuck optimizing squishy human ratings. The moment labs focused RL onto domains with **machine-verifiable truth** (math, code tests, formal proofs, executable environments), AlphaZero finally arrived for language.

---

## Side-by-Side: PPO vs. DPO vs. GRPO

| Method | Separate Reward Model? | Separate Critic Network? | Online Rollouts Needed? | VRAM Cost (Relative to SFT) | Best Use Case |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **RLHF (PPO)** | Yes (frozen) | **Yes (trainable, full LLM size!)** | Yes | **~3–4×** | Nuanced subjective alignment with learned reward models |
| **DPO** | No | No | No (offline pairs) | **~1.5–2×** | Fast, stable style & preference alignment from static datasets |
| **RLVR (GRPO)** | No (deterministic verifier) | **No** (group mean/std baseline) | Yes ($G$ rollouts/prompt) | **~1.5–2×** *(plus rollout engine)* | Math, coding, logic, tool use & test-time reasoning scaling |

---

## The Systems Plot Twist: RLVR Turns Training Into an Inference Problem!

Look back at that Mermaid diagram of GRPO above—and notice the massive infrastructure earthquake it caused inside every AI lab in 2025–2026:

1. **During RLVR training, 70%–85% of your GPU-hours are spent *generating rollouts* (decoding!)**, not doing backpropagation! To train a reasoning model with $G = 16$ rollouts averaging 8,000 thinking tokens each, your training cluster suddenly has to run a blazing-fast production inference engine (vLLM or SGLang) to generate millions of long decode trajectories, pause, sync updated weights over NVLink/InfiniBand, and repeat!
2. **During production serving, reasoning models blow up decode length by 10×–30×!** A standard chat model answers `"What's wrong with this SQL query?"` in 150 tokens (~3 seconds). A reasoning model spends 4,000 `<think>` tokens exploring edge cases before printing the 150-token answer!

Now connect that straight back to **Chapter 1's Bandwidth Wall** and **Chapter 5's KV Cache Crisis**:

When every user query suddenly generates **4,000 to 16,000 decode tokens**, **inference speed IS intelligence**. If your serving stack runs at 25 tok/s, a 5,000-token reasoning trace forces the user to stare at a spinner for **3.3 minutes**! If your serving stack runs at 250 tok/s, they get their verified answer in **20 seconds**.

And that launches us straight into **Part IV: Production Inference Engines**.

---

## On One Napkin: Chapter 10 Cheat Sheet

- **The Mental Model:** *The Flight Simulator vs. The Grading Rubric* — SFT watches pilot videos (format); RLHF asks passengers how smooth the landing felt (helpful, but hackable); RLVR flies thousands of landings against an unforgiving physics verifier until self-correction emerges.
- **How GRPO Saves Half the Cluster:** Drops PPO's giant Critic network by sampling $G$ rollouts per prompt and scoring each completion relative to its own group's mean and standard deviation.
- **The Big Trade-Off Shift:** Reasoning models trade **pre-training parameters** for **test-time decode tokens**—turning high-throughput, low-latency inference engineering (Part IV) into the centerpiece of modern AI.

---

*Part III is complete. Now open the doors to the production serving fleet. In Part IV, we see how systems engineers turned raw transformer checkpoints into machines capable of serving thousands of concurrent users without wasting 70% of their GPU RAM on empty air. Welcome to Chapter 11: Virtual Memory for Tokens.*
