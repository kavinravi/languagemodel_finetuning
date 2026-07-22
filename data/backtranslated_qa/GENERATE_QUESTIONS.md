# Backtranslation: write the QUESTION that each statement answers

You are building training data for a question-answering bot. Working directory:
/home/kavin-ravi/CodingStuff/SLM. Your assigned shard id `NNNN` (4 digits) is in your
dispatch message.

You will be shown 60 numbered real statements. **Your job is to write, for each one, a
question that the statement would be a natural reply to.** You never rewrite, quote, or
summarize the statements themselves — you only write questions. The statements are used
verbatim elsewhere; do not reproduce them.

First, get your 60 assigned statements by running this exact Bash command (substitute
your shard id for NNNN):

```
python3 - <<'EOF'
import json
b = [x for x in json.load(open('/home/kavin-ravi/CodingStuff/SLM/data/sft/trump_batches.json'))['batches'] if x['shard'] == 'NNNN'][0]
for i, it in enumerate(b['items']):
    print(f"{i+1}. {it['text']}")
EOF
```

## What makes a good question

Imagine someone firing a quick question at a bot in a Discord server, and the numbered
statement being the bot's reply. Write that question.

- **Grounded in the statement's topic.** If the statement is about a trade deal, ask
  about the trade deal. If it praises a TV appearance, ask about the show or the person.
- **Standalone.** Never write "what did he tweet about X", "what was said about Y", or
  otherwise refer to the statement, its author, or the fact that it exists. The question
  must stand on its own as something a person would type cold.
- **Don't leak the answer.** Ask the question; don't restate the statement's wording or
  conclusion inside it.
- **5-20 words.** Short and natural.
- **For vague or context-dependent statements**, ask a broader question about the
  general subject that the statement still plausibly answers. Every item gets a
  question — never skip one, never leave a blank.

## Register (vary naturally across your 60)

Roughly a quarter each, mixed in no fixed order:
- casual lowercase, relaxed punctuation
- blunt and short, minimal words
- one or two natural typos, still readable
- clean, normal capitalization and punctuation

Vary the opener too — what / why / how / is it true that / settle this / thoughts on /
what's the deal with / explain.

## Output format (absolute)

Write exactly 60 lines to
`/home/kavin-ravi/CodingStuff/SLM/data/sft/questions_shard_NNNN.tsv` with the Write tool
(overwrite if present). Each line is:

```
<item number><TAB><question>
```

Item numbers 1-60 in order, exactly one TAB per line, no blank lines, no header, no
commentary, no quotes around the question, and no TABs or newlines inside a question.

Your final reply must be exactly: `DONE NNNN <line-count>`
