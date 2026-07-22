# backtranslated_qa/ — real tweets as answers, questions written by backtranslation

The **majority** of the Phase B supervised fine-tuning data. Every *answer* here is a
**verbatim real tweet**; only the *questions* are generated.

## How it was built (backtranslation)

Real tweets are answers with no questions. Instead of paraphrasing tweets (which would
destroy the authentic voice), each tweet was kept verbatim as the **answer**, and a
separate model (Claude Haiku) was shown the tweet and asked only to **write a question it
would be a natural reply to** — grounded in the topic, standalone, not leaking the answer.
The generation prompt is [`GENERATE_QUESTIONS.md`](GENERATE_QUESTIONS.md).

## Files

- `trump_batches.json` — the tweets, sharded into batches. Each item's `text` field is the
  verbatim answer; `shard` + item index are the join key.
- `questions_shard_*.tsv` — 259 shards. Each line: `<item number>\t<generated question>`,
  joining to the same-numbered item in the matching `trump_batches.json` shard.
- `trump_heldout.json` — 300 `{question, answer}` pairs held out from training and used as
  the evaluation set (`[{"question": ..., "answer": <real tweet>}]`).

## Counts

15,540 pairs after length filtering and dedup → **300 held out**, **15,240 train**.

## How it's consumed

Packed as `question <bos> answer <eos>`, with the loss **masked to the answer + `<eos>`
only** — so the model learns to *produce Trump* and never learns to produce the
(synthetic) question text.
