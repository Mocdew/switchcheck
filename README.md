# switchcheck

Should you switch to another model? `switchcheck` answers **switch**, **don't switch** or **not enough data yet**, from your own questions. It also says how likely more questions are to settle it.

A **vote** is the new model's score minus the old model's on one topic. With pass or fail scoring it is 1, 0 or -1.

**Status:** it asks both models your questions, scores the answers by rules or with a third model as judge, and stops when the verdict is settled. It also reads results you already have, on the command line or on [a page in your browser](#use-it-in-a-browser).

**Try the page:** [switchcheck-six.vercel.app](https://switchcheck-six.vercel.app)

`run` has only been tested against a fake host so far, never a real one.

## Compare two models

**1. Write your questions**, one JSON object per line:

```json
{"prompt": "How long do I have to return an item?", "expect": ["30 days"], "group": "returns-policy"}
{"prompt": "Do you ship to Norway?", "expect": [["yes", "we do"], "5 to 7 days"]}
{"prompt": "Why was my refund smaller than the price?", "reference": "Return shipping of $5 is taken off the refund."}
```

- **`expect`** lists the facts a right answer contains. All of them must appear, as whole words. An inner list holds different ways to say one fact.
- **`reference`** is a right answer in your own words. A [judge](#use-a-judge) compares each answer with it. If a question has both, `expect` decides and the judge is not asked.
- **`group`** is optional. Questions about the same document share one vote.

Rules only look for the words, so "it is not 30 days" would pass. Choose facts that a wrong answer would not contain.

**2. Lock a plan.** This asks nothing. It shows the odds, the most it can cost and which hosts your questions go to. Leave out `--bar` to see only the odds:

```bash
uv run switchcheck plan checks/small --questions questions.jsonl --old groq/openai/gpt-oss-120b --new groq/openai/gpt-oss-20b --bar -0.05
```

Add `--old-price IN OUT` and `--new-price IN OUT`, in dollars per million tokens, to see costs.

**3. Run it.** This calls the models and can cost money. It needs the host's key in your environment, here `GROQ_API_KEY`. Try a few questions first:

```bash
uv run switchcheck run checks/small --limit 10
```

```bash
uv run switchcheck run checks/small
```

Stop it whenever you like. Every answer is saved as it arrives, and a saved answer is never paid for again.

| To do this | Use |
| :--- | :--- |
| Read the saved answers again, with no model calls | `switchcheck verdict checks/small` |
| Add questions, on new topics only | `switchcheck plan checks/small --add more.jsonl` |
| Try a third model, or another bar, without asking again | `switchcheck plan` with a new folder and `--reuse checks/small` |
| Measure the scoring against your own judgment | `switchcheck review checks/small` |
| Use a host that is not built in | `--host NAME=URL`, with its key in `NAME_API_KEY` |

Built-in hosts are `cerebras`, `groq`, `ollama`, `openai` and `openrouter`.

`run` and `verdict` exit with 0 for switch, 10 for don't switch, 20 for not enough data yet, and 2 for a problem you can fix.

## Use a judge

Questions with a `reference` but no `expect` need a third model as judge. Name it in the plan:

```bash
uv run switchcheck plan checks/judged --questions questions.jsonl --old groq/openai/gpt-oss-120b --new groq/openai/gpt-oss-20b --judge groq/qwen/qwen3.8-27b --bar -0.05
```

- **It is blind.** It sees the question, your reference and one answer, never the model's name.
- **It is tested first**, on up to 20 right and 20 wrong answers made from your references. One mistake stops the run before either model is asked, and the report names the lines.
- **It cannot be one of the two models.**

**Then review it.** The test only catches a judge that is plainly careless. A judge that lets some wrong answers pass makes the models look alike, and that reads as "switch":

```bash
uv run switchcheck review checks/judged
```

You mark every question where the scores differ and 20 where they match, without seeing the model or the score. Then the bar shrinks to make up for the mistakes you found, so a settled check may need more questions: run it again. If the scoring hides more than half of any difference, the check gives no verdict.

In simulation, a judge that misses 4 in 10 wrong answers gave a wrong "switch" 43% of the time without a review, and 5% with one. **Until you review, the 5% limit does not hold for judged answers.**

## Compare answers side by side

If you have no facts and no reference answers, give only the `prompt`:

```json
{"prompt": "Write a friendly reminder about an unpaid invoice."}
```

The plan is the same as [with a judge](#use-a-judge), and the judge then says which of the two answers is better. It looks twice, with the answers swapped, and a preference counts only if both looks agree.

```bash
uv run switchcheck plan checks/letters --questions prompts.jsonl --old groq/openai/gpt-oss-120b --new groq/openai/gpt-oss-20b --judge groq/qwen/qwen3.8-27b --bar -0.10
```

- **The bar means something else.** `-0.10` accepts that the new model's answers are preferred up to 10 points less often than the old one's. That is why these questions need a check of their own.
- **It takes many more questions.** If one answer is preferred on half of the questions, a 10-point bar settles 67% of checks within 500 questions, and a 5-point bar only 19%. `plan` shows the table.
- **The judge is tested first**, on pairs where one answer belongs to another question. It must prefer the one that fits, in both orders, in at least 18 of 20 pairs. The answers come from the old model, so the first 20 questions are asked before the test.
- **Review it too.** You pick the better answer in 20 pairs where the judge had a preference and 20 where it had none.

Use facts or references where you can. They say whether an answer is right. A preference only says which one the judge likes, and two bad answers can be liked equally.

## Read results you already have

Put the scores in a CSV file, one question per row, in the order they were asked:

```text
old,new,group
1,1,returns-policy
1,0,returns-policy
0,1,shipping
```

- **Scores** go from 0 to 1. A missing or unreadable score is an error, never a guess.
- **`group`** is optional. Questions with the same group share one vote. Use it for questions about the same document.
- **Other columns** are ignored. If your score columns have other names, give them with `--old` and `--new`.

This reads the published results that come with the tests:

```bash
uv run switchcheck verdict tests/data/v1_results.csv --old top --new cheap --bar -0.05
```

```text
NOT ENOUGH DATA YET   top → cheap

Your bar        up to 5 points worse is fine
So far          81.1% → 77.4% passed (-3.7 points), 111 questions on 95 topics
Both failed     15 of 111 questions
True change     between -14.9 and +6.9 points
More questions  250 on new topics: 13% chance of a verdict | 500: 30% | 1,000: 46% | 2,000: 60%
                about 1,200 for an even chance
```

**To keep the guarantee**, choose the bar before you look at the results. When you add questions, put them at the end of the file and on new topics, then run it again. With a CSV file, the command cannot check either of these for you.

If the old model scores under 50%, it never says switch: questions that both models fail look like agreement.

## Use it in a browser

The page needs no statistics and no commands. It opens with an example:

1. **Set your limit:** how many fewer right answers in 100 you would accept from the new AI.
2. **Mark who got each question right** by tapping, or open a CSV file.
3. **Read the answer:** "Yes, switch", "No, don't switch" or "Too early to tell".

The menu at the top leads to how it works, the evidence, the exact figures and common questions.

It cannot ask the AIs for you. Marks are lost when you close the page, so save them to a file first.

It is live at [switchcheck-six.vercel.app](https://switchcheck-six.vercel.app). A push does not update it: build the page again and deploy it.

Building it needs Rust's WebAssembly target once, a 23 MB download that takes 84 MB of disk:

```bash
rustup target add wasm32-unknown-unknown
```

```bash
uv run python web/build.py
```

This writes `web/dist/switchcheck.html`, one file of about 350 kB with everything in it. Open it from your disk, or copy it to any site.

- **Your scores stay in your browser.** The page's own security rule blocks every connection, so it could not send them even by mistake.
- **It decides exactly as the command does.** Both use the same Rust code, and the tests compare their reports word for word. The page puts the answer in plainer words and keeps the report under "The exact figures".
- **It warns you** if you change your limit after seeing a result.

## Use it from Python

```python
from switchcheck import Rule, forecast, read

rule = Rule(bar=-0.05)  # up to 5 points worse is fine
votes = [0] * 60 + [-1, 0, 1, 0, 0]  # in the order the questions were asked

reading = read(rule, votes)
reading.verdict  # 'not_enough_data'
reading.at_least, reading.at_most  # -0.09 and 0.09: up to 9 points worse or better

ahead = forecast(rule, votes, more=[50, 100, 500])
ahead.chance_by  # chance of a verdict within 50 more votes: 34%, 100: 59%, 500: 86%
ahead.even_chance_at  # 79
```

## Set it up

You need [uv](https://docs.astral.sh/uv/) and Rust. Homebrew's `rustup` leaves Rust off your path, so add it first:

```bash
export PATH="/opt/homebrew/opt/rustup/bin:$PATH"
```

```bash
uv sync
```

## Test it

The Rust tests include 24 simulations of 20,000 checks each, which show that wrong verdicts stay under the limit:

```bash
cargo test
```

The Python tests compare the Rust code with a second version written in NumPy, replay published results, and test the commands against a fake host, killing `run` at random moments:

```bash
uv run pytest
```

`uv run` rebuilds the Rust code when it has changed. The tests of the browser page also need Node and the WebAssembly target, and are skipped without them.

## Where things are

| Path | What it holds |
| :--- | :--- |
| `crates/core` | The maths, in Rust. No input or output |
| `crates/python` | The bindings that let Python call it |
| `crates/web` | The bindings that let the browser page call it |
| `python/switchcheck` | The Python package and the commands |
| `web` | The browser page, its font (Geist, under the SIL Open Font License) and the script that builds it |
| `tests` | The NumPy version, the replay, the fake host and the tests of the commands and the page |
| `experiments` | The scripts behind the design's simulated numbers |
| `DESIGN.md` | How it works and why |
