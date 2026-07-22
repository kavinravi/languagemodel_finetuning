# TrumpGPT — teaching a 538M language model to talk like Donald Trump

A write-up of how a small, from-scratch GPT was fine-tuned to answer in the voice of
Donald Trump: arrogant, decisive, grammatically loose, superlative-heavy, and stopping
cleanly. The interesting part is not the subject — it's that the **method is a general
recipe for persona / style transfer** onto a base language model, and every lever here
transfers to a different target voice by swapping the corpus and regenerating the data.

> **What this repo is.** The Trump-specific *data* and the *method* used to install the
> voice. The base model itself (a 538M GPT pretrained from scratch on general web text)
> and its 2 GB checkpoints live elsewhere; they are inputs to this pipeline, not part of
> it. Nothing here retrains the base model from scratch.

---

## TL;DR

- **Base:** a 538M-parameter decoder-only GPT, pretrained from scratch on general web
  text (FineWeb / Wikipedia / PG-19). It answers in a neutral, encyclopedic voice.
- **Goal:** make its *default* voice Trump's, on any topic, while still stopping after a
  short answer instead of rambling.
- **Recipe (three levers):**
  1. **Style immersion** — domain-adaptive continued pretraining on ~52k cleaned real
     tweets, so the model's default voice shifts *everywhere*, not just in answers.
  2. **Masked stopping-SFT** — a short supervised pass on ~17.5k question/answer pairs
     (real tweets as verbatim answers + synthetic Trump-voice answers), with the loss
     **masked to the answer tokens only**, which re-installs the Q/A format and clean
     stopping without dragging the voice back toward neutral.
  3. **Few-shot priming at inference** — a base model has no system prompt, so a few
     punchy real Q/A exemplars are prepended to the user's question. This is the
     "system prompt" equivalent and nudges the tone markers up.
- **Result (measured on 60 held-out questions):** 100% clean stopping; exclamation and
  superlative density match real Trump; ALL-CAPS emphasis is present but below his
  punchiest tweets; the diction, targets, and cadence are unmistakably his.

The first, naive attempt (a plain low-LR SFT) barely moved the voice. The sections below
explain why it failed and what fixed it.

---

## 1. The base model

| | |
|---|---|
| Parameters | ~538M |
| Architecture | decoder-only GPT, pre-norm, GELU MLP |
| `d_model` / heads / layers | 1280 / 20 / 24 |
| `d_ff` | 5120 |
| Context length | 2048 |
| Attention | causal SDPA with **QK-normalization** (RMSNorm on per-head q,k) |
| Embeddings | learned positional; input/output embeddings weight-tied |
| Tokenizer | 50k-vocab byte-level BPE |
| Special tokens | `<pad>`=0, `<bos>`=1, `<eos>`=2, `<unk>`=3 |
| Pretraining | from scratch on FineWeb / Wikipedia / PG-19 |

**Q/A format convention.** Every training example, at every stage, is packed as:

```
{question tokens} <bos> {answer tokens} <eos>
```

`<bos>` is used as the "now answer" turn separator (not a sequence-start token), and
`<eos>` is the stop signal. Multi-turn context is just this pattern repeated:
`q1 <bos> a1 <eos> q2 <bos> a2 <eos> …`, which is why feeding recent conversation turns
back in at inference is exactly in-distribution.

---

## 2. Why the naive approach failed

The obvious first attempt was a standard supervised fine-tune: take the base model, show
it a few thousand `{question} <bos> {Trump answer} <eos>` pairs, train at a low learning
rate. It barely changed anything — ask it about windmills and it still returned a calm,
encyclopedic paragraph with a faint hint of opinion.

Four root causes, each of which the final recipe addresses directly:

1. **The voice lived only in the answer spans**, fighting a fully-converged neutral
   prior. A few thousand answer tokens can't overpower hundreds of millions of neutral
   pretraining steps.
2. **The learning rate and epoch count were homeopathic** (3e-5, a few dozen steps) —
   enough to learn the *format*, not enough to move the *style*.
3. **The question tokens were unmasked**, so the model was actively trained to produce
   generic, neutral question-like text — quietly teaching the very voice we were trying
   to remove.
4. **~90% of the available Trump corpus went unused** — only the curated Q/A answers were
   touched; the tens of thousands of raw tweets sat idle.

---

## 3. The data

Everything used to install the voice is in [`data/`](data/), organized by source. Numbers
below are the exact counts produced by the build scripts (recomputed for this write-up).

### 3.1 Real tweets — the primary voice source → [`data/tweets/`](data/tweets/)

`trump_tweets_dataset.csv`: **90,554** posts (Truth Social / Twitter, `realDonaldTrump`),
with text, timestamps, engagement, and URL/flag metadata.

Cleaning pipeline for the immersion corpus (tweets-only, "v2b"):
- drop reposts / `RT @…` (**15,809** removed);
- truncate at the first URL and strip bare domains (the raw dump injects spaces into
  URLs, e.g. `https:// justthenews.com/…`, which pollutes the text);
- collapse whitespace, trim dangling punctuation;
- keep 3–80 word tweets; exact-dedup;
- **prefix-cap**: at most 40 tweets may share the same 3-word lowercase opening
  (**1,344** capped out). This stops "Thank you to…", "This week's…" openers from
  dominating and being regurgitated as canned intros.

→ **52,637** tweets, **~1.77M tokens**. Tone of the kept corpus: **CAPS 4.74**,
**exclamations 3.39** per 100 words.

### 3.2 Speeches — secondary, and a cautionary tale → [`data/speeches/`](data/speeches/)

`Trump_Labeled_Combined_Rev_Speeches_Final_9-24-2024.json`: **506** rally / official
transcripts (~17.3M characters), lowercased.

These were used in the earlier immersion variants but **dropped from the shipped model**:
the lowercase transcripts *diluted* the ALL-CAPS signal and injected a rally-template
tic (the model started opening answers with "This must have been an incredible weekend in
North Carolina…"). They're included here for completeness and for anyone who wants to
experiment with a speech-flavored variant.

### 3.3 Backtranslated real Q/A — authentic answers → [`data/backtranslated_qa/`](data/backtranslated_qa/)

The supervised stage needs *questions*, but real tweets are answers with no questions.
Rather than paraphrase tweets (which would destroy the authentic voice), the questions
were generated by **backtranslation**:

> The **real tweet is the verbatim answer**. A separate model (Claude Haiku) was shown
> each tweet and asked only to **write a question that the tweet would be a natural reply
> to** — grounded in the topic, standalone, not leaking the answer. See
> [`GENERATE_QUESTIONS.md`](data/backtranslated_qa/GENERATE_QUESTIONS.md).

- `trump_batches.json` — the tweets, sharded, each item's `text` is the verbatim answer.
- `questions_shard_*.tsv` (259 shards) — the generated question for each item.
- After length filtering and dedup: **15,540** pairs; **300 held out** for evaluation,
  **15,240** for training.
- `trump_heldout.json` — the 300 held-out pairs (used as the eval set below).

Because the answers are real tweets and the loss is masked to answers only, the model
only ever learns to *produce Trump* and never learns to produce the (synthetic) questions.

### 3.4 Synthetic Trump-voice Q/A — topical breadth → [`data/synthetic_qa/`](data/synthetic_qa/)

Real tweets skew political / news. Trained on those alone, the model rambled or went
off-topic on everyday questions ("explain photosynthesis", "is a hot dog a sandwich").
The fix was a batch of **synthetic** Trump-voice pairs on everyday topics, generated by
Haiku under an explicit voice spec (arrogance, decisiveness, ALL-CAPS emphasis, loose
grammar, "believe me / nobody knows more about X than me", 15–60 words, end on a punch —
see [`GENERATE_TRUMP.md`](data/synthetic_qa/GENERATE_TRUMP.md)).

- `synth_batches.json` — the generation plan (190 topics × registers × question styles).
- `synth_shard_*.tsv` (52 shards) — **2,586** raw pairs → **2,219** after filter/dedup.
- These are **12.7%** of the 17,459-pair training mix; real stays the majority.
- Deliberately *hotter* than real (synthetic CAPS **13.21**, excl **9.49** / 100w) to
  drag the voice up and generalize "I know more about X than anybody" to any topic.

Example synthetic pairs:

```
whats the deal with pizza anyway → Pizza is TREMENDOUS, the BEST Italian food nobody
    makes better. I know everything about pizza, believe me. Fantastic stuff!
whats your take on hot dogs → Hot dogs are INCREDIBLE - I know more about hot dogs than
    anyone, believe me. Perfect food. Simple, beautiful, the BEST. Everybody loves them!
```

---

## 4. The method

Two training phases plus an inference-time trick. All hyperparameters below are the exact
values that produced the shipped model.

### Phase A — Style immersion (domain-adaptive continued pretraining)

Continue *pretraining* the base model on the raw tweet corpus as plain text (no Q/A
format), so every gradient step is Trump and the model's **default** distribution shifts.

| Setting | Value |
|---|---|
| Init from | base pretraining checkpoint (`best.pt`) |
| Objective | plain next-token LM on `<eos>`-separated tweets |
| Learning rate | **1e-4** → 1e-5 cosine (v1 used 3e-5 and barely moved — this is a real dose) |
| Epochs | 4, **best-by-val** (overfits after ~2 epochs) |
| Warmup | 40 steps |
| Batch | micro-batch 8 × grad-accum 4, seq 2048 |
| Replay | **15%** general web text mixed in, to preserve coherence on non-political topics |
| Output | `trump_lm2_best.pt` (the "immersed base") |

The 15% replay matters: tweets-only immersion loses the topical breadth that keeps
neutral answers coherent, so a little general web text is interleaved.

### Phase B — Masked stopping-SFT

On top of the immersed base, a short supervised pass re-installs the `{q} <bos> {a} <eos>`
format and clean stopping. The key detail is the **loss mask**:

```python
# per training pair, build the token stream and a parallel 0/1 weight mask:
ids_stream  += q_ids + [BOS] + a_ids + [EOS]
mask_stream += [0]*(len(q_ids)+1) + [1]*(len(a_ids)+1)   # supervise answer + <eos> ONLY

# masked cross-entropy — question/<bos> tokens contribute zero gradient:
ce = F.cross_entropy(logits.view(-1, V), y.view(-1), reduction='none')
loss = (ce * w.view(-1)).sum() / w.sum().clamp(min=1.0)
```

| Setting | Value |
|---|---|
| Init from | `trump_lm2_best.pt` (the immersed base) |
| Data | 15,240 real backtranslated pairs + 2,219 synthetic (12.7%) |
| Loss | masked to **answer tokens + `<eos>`** (question + `<bos>` weight 0) |
| Learning rate | 5e-5 → 5e-6 cosine |
| Epochs | 3, best-by-val |
| Warmup | 10 steps |
| Batch | micro-batch 8 × grad-accum 4, seq 2048 |
| Output | `tone4_best.pt` (**shipped**, best val at step 29) |

Because the base voice is *already* Trump and the answers are *real tweets*, tone and
format reinforce each other instead of fighting — the exact opposite of the v1 failure.

### Inference — Few-shot priming (the "system prompt")

A base LM has no system prompt. The equivalent is to prepend a few punchy real Q/A
exemplars, in the native `q <bos> a <eos>` format, before the user's question:

```
<media/economy/opponent exemplars, in format> + {user question} <bos> → generate → <eos>
```

Sampling settings that matter:
- **temperature 0.8** — the sweet spot. Hotter *rambles into rally templates and drops
  CAPS*; cooler goes flat.
- **top-k 50**.
- **repetition penalty 1.2** — stops the primed model from looping.

Priming (`prime=True`) trades a little coherence for a hotter voice; `prime=False` is
cleaner and less shouty.

---

## 5. Evaluation

Measured on the **300 held-out** real questions (60-question sample shown), generating
with the shipped inference settings (temp 0.8, top-k 50, rep-penalty 1.2). Tone is scored
lexically — cheap, reproducible proxies for "voice":

- **CAPS** = ALL-CAPS words (≥3 letters) per 100 words
- **excl** = exclamation marks per 100 words
- **super** = superlative/absolutist lexicon hits per 100 words (`great, greatest,
  tremendous, disaster, best, worst, total, nobody, huge, …`)

| Configuration | CAPS | excl | super | clean stop | median length |
|---|---|---|---|---|---|
| Real Trump (held-out answers) | **6.49** | **2.46** | **2.07** | — | — |
| Shipped model, **primed** | 2.14 | 2.70 | 2.31 | **100%** | 33 tok |
| Shipped model, **unprimed** | 1.60 | 2.40 | 2.12 | **100%** | 33 tok |

**Honest reading of the numbers.** Exclamation and superlative density land right on the
real-Trump baseline (even slightly above). ALL-CAPS emphasis is clearly present and
priming lifts it, but the model **under-produces the SHOUTING** relative to his punchiest
tweets — it learned the *diction, targets, and cadence* of the voice more than the
capslock density. Stopping is perfect (no rambling), and the neutral-topic problem is
fixed: photosynthesis / hot-dog / sky-blue answers went from off-topic encyclopedic
rambles to on-voice. This is a lexical eval, not a human study — it's a proxy, not proof.

Representative real outputs (shipped model):

```
Q: what's the deal with windmills?
A: He who controls the windmills makes all of these fools of a president cry.
   They don't have a clue!

Q: settle this: is a hot dog a sandwich?
A: Hot dogs are probably what people think of when they hear hot dog country - pure
   baste! But it's got many healthy ingredients, like cheese...

Q: (held-out) what's going on with Adam Schiff?
A: The Do Nothing Democrats are doing everything they can to put their pet "rebel"
   Adam Schiff, in jail right now for the illegal and massive campaign he is involved
   with. I wonder if he'll be released?
```

---

## 6. Checkpoint lineage

```
best.pt  (base pretraining, general voice)
   │
   │  Phase A: style immersion  (config `immerse2`, lr 1e-4, 4 ep, 15% replay)
   ▼
trump_lm2_best.pt  (immersed base — default voice is now Trump, raw continuations)
   │
   │  Phase B: masked stopping-SFT  (config `tone4`, lr 5e-5, 3 ep, answer-masked)
   ▼
tone4_best.pt  ★ SHIPPED
```

Siblings kept for A/B comparison during development: `tone3` (real-only, no synthetic —
rambles more on neutral topics), `tone2` (tweets **+** speeches immersion — the diluted-
CAPS variant), `tone` (the v1 weak SFT that barely moved the voice).

---

## 7. Reproducing / retargeting to a different voice

The pipeline is voice-agnostic. To point it at a *different* persona:

1. **Phase A corpus** — replace the tweet corpus with raw text in the target voice.
2. **Phase B data** — regenerate Q/A: backtranslate real quotes (real text = answer,
   generate the question) and/or synthesize new pairs with a rewritten voice spec
   (`GENERATE_*.md`). Keep real as the majority; synthetic adds topical breadth.
3. **Priming exemplars** — swap in a few on-voice Q/A pairs.

Everything else — the answer-masking, the two-phase order (immerse, then masked SFT), the
replay fraction, the hyperparameters, and the lexical eval — carries over unchanged. That
generality is the actual point of the project; Trump is just a target with an abundant,
highly recognizable corpus that makes success easy to hear.

### What's included vs not

- **Included:** all Trump-specific source data, the generation prompts, the held-out eval
  set, and this method write-up.
- **Not included:** the base model weights (2 GB), the general pretraining corpus, and the
  general-knowledge "stopping" SFT data — those belong to the base-model repo and are
  inputs to, not products of, this work.

---

## 8. Limitations

- **Single-turn.** Training pairs are standalone; the model tracks a back-and-forth only
  loosely. Genuine multi-turn coherence needs synthetic multi-turn conversations added to
  Phase B.
- **Lexical eval only.** The tone metrics are proxies; there's no human preference study.
- **It confidently makes things up.** At 538M parameters, factual accuracy is not the
  goal — the model invents specifics. That's on-brand for the persona but not reliable.
- **It's a parody / style-transfer demonstration**, not an endorsement of anyone.
