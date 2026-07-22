# tweets/ — raw tweet corpus (primary voice source)

`trump_tweets_dataset.csv` — 90,554 posts (Truth Social / Twitter, `realDonaldTrump`).

**Role in the pipeline:** the source for **Phase A style immersion** (the model is
continued-pretrained on the cleaned tweet text so its default voice becomes Trump's), and
the source of the **verbatim answers** for the backtranslated Q/A in
[`../backtranslated_qa/`](../backtranslated_qa/).

**Columns:** `id, date, platform, handle, text, favorite_count, repost_count, quote_flag,
repost_flag, deleted_flag, word_count, hashtags, urls, user_mentions, media_count,
media_urls, post_url, in_reply_to`. Only `text` (and `repost_flag`) is used.

**Cleaning applied before immersion** (tweets-only "v2b" corpus):
- drop reposts / `RT @…` → 15,809 removed;
- truncate at the first URL, strip bare domains (the dump injects spaces into URLs);
- collapse whitespace, trim trailing punctuation;
- keep 3–80 word tweets, exact-dedup;
- cap at 40 tweets per shared 3-word opening → 1,344 capped out.

**Result:** 52,637 tweets ≈ 1.77M tokens. Corpus tone: CAPS 4.74, exclamations 3.39 per
100 words.
