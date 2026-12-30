# Design: model-switch checker

**Status: all six steps of the [build order](#build-order) are built: the verdict maths in Rust, `verdict`, `plan`, `run`, the blind judge, `review`, side-by-side judging and the browser page.** `run` has not met a real host yet. Written 29 December 2026. `switchcheck` is a working name.

You give it your own questions, the model you use now and a model you are considering. It answers **switch**, **don't switch** or **not enough data yet**, and says how likely more questions are to settle it.

## In short

- **You set one number, the bar.** It is how much worse the new model may be ("up to 5 points fewer passes is fine") or how much better it must be ("at least 2 points more").
- **Python talks to the outside world. Rust decides.** Python calls the models, scores the answers and saves them. Rust turns the scores into a verdict and never touches a network, file or clock.
- **It asks in small batches and stops by itself** once the verdict is settled.
- **Checking again after adding questions is safe.** Ordinary tests lose their guarantee when you do that.
- **"Not enough data yet" will be a common answer.** Small differences take hundreds of questions, so the tool shows the odds before you spend anything.

## What you would see

```text
NOT ENOUGH DATA YET   gpt-oss-120b → gpt-oss-20b

Your bar        up to 5 points worse is fine
So far          81.1% → 77.4% passed (-3.7 points), 111 questions on 95 topics
Both failed     15 of 111 questions
True change     between -14.9 and +6.9 points
Cost            45% less per question (Groq list prices, 29 December 2026)
More questions  250 on new topics: 13% chance of a verdict | 500: 30% | 1,000: 46% | 2,000: 60%
                about 1,200 for an even chance
```

These numbers are real. They are the published v1 answers, run through the engine in this folder, and [a test](tests/test_replay.py) replays them. None of v1's three switches to a cheaper model is settled at a 5-point bar. At a 10-point bar, about 105 more questions would give this one an even chance.

The cost needs token counts, so it only appears for answers that `run` saved. For a CSV file, the names are the score columns, here `top` and `cheap`.

Four commands:

| Command | Purpose |
| :--- | :--- |
| `plan` | Check the inputs, show the odds and the cost, lock the rules. **Built** |
| `run` | Ask, score and stop when settled. Safe to kill and rerun. **Built** |
| `verdict` | Read saved results, with no model calls. **Built**, for a check's folder or a CSV file of old and new scores |
| `review` | Let a person mark some answers, to measure the scoring. **Built** |

`run` and `verdict` exit with 0 for switch, 10 for don't switch and 20 for not enough data yet. Errors keep 1 and 2, so a crash in CI can never pass for a verdict.

## The rule

Each question gives one **vote**: the new model's score minus the old model's. With pass/fail scoring that is +1, 0 or -1. Questions about the same document share one vote, their average.

The **true change** is what the average vote would be over every question your users could ask.

| Verdict | Meaning |
| :--- | :--- |
| Switch | The votes rule out that the new model misses the bar |
| Don't switch | The votes rule out that it clears the bar |
| Not enough data yet | Neither is ruled out |

If the new model really misses the bar, the chance that the tool *ever* says "switch" is at most 5%, however often you check. The same holds the other way round. Both rely on a fair sample of questions and sound scoring, which is what [the guards below](#what-would-fool-it) protect.

```text
for_switch = average, over 48 bet sizes u from 1/96 to 95/96, of
             the product over all votes of  1 + u * (vote - bar) / (1 + bar)
for_stay   = the same average of
             the product over all votes of  1 - u * (vote - bar) / (1 - bar)

switch         when for_switch first reaches 1 / 0.05 = 20
don't switch   when for_stay   first reaches 20
```

Think of 48 gamblers who each bet a different share of their money that the new model clears the bar. If it does not, none of them can expect to get richer, so together they reach 20 times their stake at most 1 time in 20. This is the "testing by betting" method of [Waudby-Smith and Ramdas](https://arxiv.org/abs/2010.09686).

**Why not reuse the bootstrap in [comparison.py](https://github.com/Mocdew/rag-aware-routing/blob/main/src/rag_router/eval/comparison.py)?** It suits v2, which looks once at a fixed set of questions. Here people look, add questions and look again. In simulation, with a new model exactly at the bar:

| Method | Wrong "switch" |
| :--- | ---: |
| Ordinary 95% interval, rerun every 25 questions up to 2,000 | 20% to 40% |
| The same, first look at 100 questions, then every 50 | 15% to 16% |
| This rule, checked after every question up to 5,000 | 4.3% at most |

An ordinary interval also breaks when the models agree. Five identical results give an interval of zero width, so it would say "switch" after five questions. This rule needs 88 at a 5-point bar.

**The price of safety.** In the 5-point case below, half of checks settle by 319 questions. A test that looks only once needs 312. But 1 check in 5 needs more than 622.

## How many questions it takes

Chance of a verdict if the two models are equally good and disagree on 1 question in 8, as top and cheap did in v1:

| Bar | 100 questions | 200 | 300 | 500 | 1,000 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Up to 10 points worse | 58% | 89% | 98% | 100% | 100% |
| Up to 5 points worse | 16% | 33% | 47% | 70% | 95% |
| Up to 3 points worse | 8% | 14% | 19% | 30% | 53% |
| Up to 2 points worse | 5% | 8% | 11% | 15% | 26% |

`plan` prints this table before the first call. **There is no default bar.** Only you know what a lost point is worth, and the table shows what each choice costs in questions.

Quota is likely to limit you before money does. At Groq list prices, 500 questions of v1's size cost about $0.50 for top and cheap together, before judging. Groq's free plan allows 100 requests per model per day, so they take 5 days.

**The forecast.** Once answers arrive, a forecast replaces the table. It simulates 10,000 ways the check could continue, starting from the votes so far plus a cautious guess worth 30 votes (2 lost, 26 equal, 2 won). The guess shapes only the forecast, never the verdict.

In 1,080 simulated checks the forecast was slightly optimistic. It gave a 35% chance of settling within 250 more questions, and 33% did. For 1,000 more it said 60%, and 57% did.

The report leads with chances because a single number misleads. For the example above, an even chance takes about 1,200 more questions, but even 2,000 more leave a 40% chance of no verdict.

## Architecture

```mermaid
flowchart TB
    IN["Your questions, two models, your bar"] --> PLAN
    subgraph PY["Python: talks to the outside world"]
        PLAN["Plan<br/>locks the rules"] --> ASK["Ask<br/>both models, same question"]
        ASK --> SCORE["Score<br/>rules, then a blind judge"]
    end
    subgraph RS["Rust: decides"]
        VERDICT["Verdict"]
        FORECAST["Forecast"]
    end
    SCORE -- "votes, in asking order" --> VERDICT
    VERDICT -- "settled" --> DONE["Switch or don't switch"]
    VERDICT -- "not settled" --> FORECAST
    FORECAST --> MORE["Not enough data yet"]
    MORE -- "next batch" --> ASK
```

| Part | Language | Job | Start from |
| :--- | :--- | :--- | :--- |
| `plan` | Python | Check inputs, show the odds, lock the rules | Built |
| `client`, `run` | Python | Call both models within their limits, resume after a stop | Built |
| `score`, `judge`, `review` | Python | Rules or a blind judge, and a person to check them | Built, from [checks.py](https://github.com/Mocdew/rag-aware-routing/blob/main/src/rag_router/labeling/checks.py). For the judge: [judge.py](https://github.com/Mocdew/rag-aware-routing/blob/main/src/rag_router/labeling/judge.py) |
| `store` | Python | Append-only files with one writer | Built, from [jsonl.py](https://github.com/Mocdew/rag-aware-routing/blob/main/src/rag_router/jsonl.py) |
| `core` | Rust | Verdict, range, forecast and odds | Built, in `crates/core` |
| `results` | Python | Read a CSV file of scores you already have | Built |
| `report`, `cli` | Python | Show the result | Built |
| `web` | JavaScript | A page that reads a CSV file of scores | Built. It calls `core` as WebAssembly |

**Copy those pieces, do not import them.** `rag_router` is built around three fixed tiers, and the unfinished v2 run depends on it staying as it is.

### Why Rust only decides

**Speed is not the reason.** A forecast takes 0.2 seconds in Rust on an M2 Mac. NumPy takes 5 if it also looks after every vote, but only 0.7 if it looks every 25, and that is close enough for a forecast.

The reason is **one engine wherever a verdict is needed**: the Python package, a [browser page](#the-browser-page) and perhaps a small program for CI. In the browser it runs as WebAssembly, so nobody's results leave it. If you will only ever use the Python package, plain Python is enough.

Calling models stays in Python. Provider limits set the pace there, not the language. It uses only the standard library: Groq, OpenAI, Cerebras, OpenRouter and Ollama all speak the same chat format, so LiteLLM and its many dependencies are not needed. It has no pacer to set up either. It waits as long as the host asks when a limit is hit.

### The browser page

One HTML file with the engine, the code, a font and an example inside. It is for people who know no statistics: set a limit, mark who got each question right, read the answer. It opens with the v1 answers as an example. One line shows the range of the true change next to the limit. A menu leads to how it works, the evidence, common questions and the exact figures: the report of `verdict`, how the range narrowed and the table of odds from `plan`. The numbers under Evidence are copied from this document by hand, so change both together. It cannot call models or read a check's folder.

- **Bindings:** `crates/web` passes plain lists of numbers, so it needs no `wasm-bindgen` and no extra packages.
- **Plain words:** the page says "limit" for the bar and "Too early to tell" for not enough data yet. Votes, topics and points appear only under "The exact figures".
- **Marking by hand** writes the same text as a CSV file, in the order of the taps, so there is one copy of the results and one way to read them.
- **Written twice:** reading the file, the under-half guard and the wording exist in both Python and JavaScript. The tests hold the two together.
- **Private:** its content security policy allows no connection at all.
- **Speed:** browsers run it on one core, so a forecast takes a second or two. The work happens in the background, and the verdict appears first.
- **Placing it:** on the existing static site it would go into the folder of public files, as it is.

### The Rust core

```rust
let rule = Rule::new(-0.05, 0.05)?; // up to 5 points worse is fine, wrong verdicts at most 5%

pub enum Verdict { Switch, DontSwitch, NotEnoughData }

pub struct Reading {
    pub verdict: Verdict,
    pub settled_at: Option<usize>, // later votes cannot undo a settled verdict
    pub change: Option<f64>,       // None without votes
    pub at_least: f64,             // 95% sure the true change is above this
    pub at_most: f64,              // 95% sure it is below this
}

pub struct Forecast {
    pub chance_by: Vec<(usize, f64)>,  // (extra votes, chance of a verdict)
    pub even_chance_at: Option<usize>, // None when 10,000 more votes are not enough
}

pub struct Odds { pub votes: usize, pub switch: f64, pub dont_switch: f64 }

/// `votes` are in asking order, each between -1 and 1.
pub fn read(rule: &Rule, votes: &[f64]) -> Result<Reading, BadInput>;
pub fn forecast(rule: &Rule, votes: &[f64], more: &[usize], seed: u64) -> Result<Forecast, BadInput>;
/// For `plan`, before anything is asked: `mix` says how common each vote really is.
pub fn odds(rule: &Rule, mix: &[(f64, f64)], sizes: &[usize], seed: u64) -> Result<Vec<Odds>, BadInput>;
```

- **Bindings:** PyO3 and maturin, exposed as `switchcheck._core`. The `abi3-py311` feature gives one wheel per system for Python 3.11 and later.
- **Threads:** simulations use all cores through rayon and release Python's lock, so Python keeps running.
- **Repeatable:** every simulated check has its own `ChaCha12Rng` stream, so a seed gives the same answer on any number of threads. `StdRng` may change between library versions.

### The loop

```python
while True:
    topics, dropped = check.counted()  # asking order, up to the first unfinished question
    if decide(rule, topics, len(dropped)).final or not (batch := check.unfinished()[:10]):
        break  # settled, or out of questions
    asker.ask(batch)
```

`run --limit` caps the questions in one run.

The verdict is always worked out again from the saved files. There is no hidden state to lose or corrupt.

### Files

```text
checks/gpt-oss-20b/
  plan.json        the bar, models, settings and prices, locked before the first call
  questions.jsonl  your questions, in asking order
  answers.jsonl    one line per model call: text, tokens, time, model ID returned
  scores.jsonl     one line per judge call: pass or fail, reason, tokens. Rules are free, so they run again each time
  review.jsonl     your marks, and what each finished review found
```

- **Order:** groups are shuffled once, when the plan is locked. A group's vote counts when all its questions are finished. Questions added later go to the end and must be on new topics.
- **Reuse:** answers are saved under model, prompt and settings. `plan --reuse` copies the ones that fit from another check, so testing a third model does not ask the old one again.
- **Cost:** worked out from saved token counts and dated list prices when the report is made. A price change needs no new calls: prices are the one part of `plan.json` that is not locked.
- **Privacy:** questions go to the two models' hosts and the judge's host, nowhere else. `plan` names them first. Keys come from the environment and are never saved here.

## Questions and scoring

```json
{"prompt": "How long do I have to return an item?", "expect": ["30 days"], "reference": "You can return items within 30 days.", "group": "returns-policy"}
```

Only `prompt` is required. For RAG, put the retrieved text in the prompt so both models read the same text.

1. **`expect`:** the listed facts must appear. Free, no judge. Built.
2. **`reference`:** a judge passes or fails each answer without knowing which model wrote it. Built. Each answer gets its own call, so two answers with the same words always get the same score. If a question also has `expect`, that decides and the reference only helps to test the judge.
3. **Neither:** a judge compares the two answers side by side, twice, with the order swapped. The vote counts only if both rounds agree. Otherwise it is 0. Built.

The first two can be mixed. Side by side needs its own check, because there the bar means "how often the new answer is preferred", not "how often it passes".

### Side by side

- **What gets a vote without the judge:** an unusable answer loses to a usable one. Two answers with the same words, or two unusable ones, are a tie. If most questions have no usable answer from either model, there is no "switch".
- **Testing the judge:** there are no references, so each of the first 20 answers of the old model is set beside its answer to another question. The judge must prefer the one that fits, in both orders. This catches a judge that always picks the first answer: its two rounds cancel out, so every vote would be 0, and that reads as "switch". Two pairs in 20 are forgiven, because an old answer may really be no better than one beside the point.
- **How far the bar shrinks:** if the judge shares a person's preference with chance `a` and has the opposite one with chance `b`, a true difference shrinks to `a - b` of its size. `review` measures both on 20 pairs with a preference and 20 without, weighted to stand for all of them. With a new model exactly at a 10-point bar:

| The judge shares a preference | and reverses it | Wrong "switch" without a review | With one |
| ---: | ---: | ---: | ---: |
| 95% | 1% | 4.8% | 4.0% |
| 80% | 2% | 13.6% | 4.5% |
| 65% | 5% | 49.2% | 4.6% |

*Within 2,000 questions, of which one answer is really preferred on half.*

- **It takes more questions,** because votes other than 0 are far more common than with pass or fail. Chance of a verdict if both models are liked equally:

| Bar | 100 questions | 200 | 300 | 500 | 1,000 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Preferred up to 15 points less often | 38% | 66% | 84% | 97% | 100% |
| Preferred up to 10 points less often | 19% | 32% | 45% | 67% | 94% |
| Preferred up to 5 points less often | 8% | 11% | 14% | 19% | 33% |

- **Early forecasts are too hopeful here.** The cautious guess behind them is mostly ties, as with pass or fail. After 20 votes the forecast gave a 60% chance of settling within 250 more questions, and 42% did. After 100 votes it said 55%, and 51% did.
- **What it cannot see:** two bad answers can be liked equally, and judges tend to like long answers and those of related models. The prompt tells it that length does not count, but only a review shows whether it listens.

## What would fool it

| Trap | Guard |
| :--- | :--- |
| **A careless judge.** Its mistakes make the models look alike, and "alike" reads as "switch". If it is right 90% of the time, a true 6-point drop looks like 4.8 and clears a 5-point bar | The judge is neither model. First it must fail 20 answers to the wrong question and pass 20 reference answers. After `review`, [the bar shrinks](#how-far-the-bar-shrinks) to match its measured mistakes. Built |
| **Questions both models fail.** They look like agreement | Always show the share both failed (15 of 111 for top and cheap in v1). No "switch" if the old model passes under half: it reports "not enough data yet" and says why. Built |
| **Repeated topics.** In simulation, counting groups of three closely related questions separately raised wrong "switch" verdicts to 16% | One vote per group |
| **Fast answers arriving first.** They may be the easy ones | Count votes in asking order, up to the first unfinished question |
| **Moving the bar after seeing results** | The plan is locked. A new bar starts a new check that reuses the answers, and the report says so |
| **Questions unlike your real traffic** | No test can detect this. The report says the verdict covers questions like these |

The judge matters most. In v1, all 14 questions where top and cheap differed depended at least partly on the judge, and in 12 of them the top model graded its own answer. `review` therefore shows every question where the results differ, plus 20 random ones where they match, to catch mistakes in both directions. It hides the model and the score, so that the person is blind too.

### How far the bar shrinks

If the scoring passes a right answer with chance `a` and fails a wrong one with chance `b`, a true difference shrinks to `a + b - 1` of its size. The bar must shrink as much. For a judge that is right 90% of the time on both, 5 points become 4.

One figure for accuracy is not enough. A lenient judge can be right 90% of the time and still miss most wrong answers. Three judges, all right 90% of the time, with a new model exactly at a 5-point bar:

| Judge | Bar left alone | Shrunk by accuracy | Shrunk by `a + b - 1` |
| :--- | ---: | ---: | ---: |
| Even-handed | 11.9% | 3.8% | 3.8% |
| Lenient: passes every right answer, fails 43% of wrong ones | 99.7% | 84.8% | 3.7% |
| Strict: passes 88% of right answers, fails every wrong one | 6.8% | 2.9% | 3.8% |

*Wrong "switch" verdicts within 5,000 questions.*

- **The sample is weighted.** The 20 matching questions stand for all the matching ones. With 300 questions and four kinds of judge, wrong "switch" verdicts stayed between about 3.5% and 5.5%, against 5% to 43% without a review.
- **The result is fixed** when a review is finished, so the bar does not move while questions are asked. A new review replaces it.
- **Below one half, there is no verdict.** Scoring that hides more than half of any difference needs replacing.
- **It assumes that the scoring treats both models alike.** Being blind helps, but a judge that prefers one model's style would still bend the result.

## When things go wrong

| Event | Response |
| :--- | :--- |
| Rate limit or daily quota | Pause that model, keep everything saved, continue on the next `run` |
| Timeout or server error after retries | Leave the question unfinished and try it again in the next batch. After 3 rounds, drop it for both models and list it. More than 2% dropped blocks a verdict |
| Several questions in a row get no answer | Ask one that the host has answered before. If that fails too, the host is down: stop, and drop nothing |
| Refusal, empty answer or cut-off answer | Counts as a fail for that model, as it would for your users |
| Unreadable judge reply | Retry, then leave unfinished. Never guess a score |
| Killed while writing | Ignore the partial last line, as `jsonl.py` already does |
| Provider changes the model behind a name | Compare the model ID returned with each answer. Stop and say so. The fingerprint is only saved, because hosts that spread the load return several |
| Plan or questions edited after locking | The hash no longer matches. Refuse, and ask for a new check |

## Tests

Built in step 1:

- **Wrong verdicts:** simulate 20,000 checks with the true change exactly at the bar, looking after every vote, for 12 mixes of votes. Fail above the error rate. Each takes about half a second.
- **Twin:** a second version in NumPy must reach the same verdict at the same vote on 1,500 random checks. For forecasts it works out the exact chances, which the simulated ones must match.
- **Mirror:** swapping the models and flipping the bar's sign must swap the verdict.
- **Replay:** the published v1 answers must reproduce the example above, with no model calls.

Built in step 2:

- **Command:** each verdict, its exit code and its report, the under-half guard, and files it must refuse.

Built in step 3, against a fake host on the same machine:

- **Crash:** kill `run` at random points. The rerun must reach the same verdict and repeat no saved call.
- **Trouble:** rate limits, quotas, bad keys, outages, questions that never get an answer and a model swapped behind its name.
- **Rules:** answers that contain a fact, and answers that only seem to.

Built in step 4:

- **Judge:** it is blind, a careless one is turned away before anything else is paid, unreadable replies are never guessed at, and killed runs never pay it twice.
- **Review:** it finds the mistakes of a lenient judge, leaves the bar alone for a perfect one, can stop and go on, and gives nothing away on the screen.

Built in step 5:

- **Side by side:** a vote needs the same winner in both orders, a judge that looks only at the place is turned away, unreadable replies are never ties, killed runs reach the same verdict, and a review measures a judge that misses some differences.

Still to come, with the first real calls:

- **Same model twice:** a live check of a model against itself, with a bar below zero, should not end in "don't switch".

Built in step 6:

- **Page:** its engine, taken from the built file, must print the same report as the command, word for word, for random files, odd files and the v1 answers. It must hold no web address but the link to this code, and no folder name from the machine that built it.

## Where it lives

In its own folder, separate from [rag-aware-routing](https://github.com/Mocdew/rag-aware-routing):

```text
Cargo.toml            the Rust workspace
crates/core/          the maths, no input or output, with its tests
crates/python/        PyO3 bindings
crates/web/           WebAssembly bindings
pyproject.toml        the Python package, built by maturin
python/switchcheck/   the package: plan.py, client.py, run.py, score.py, judge.py, review.py, store.py, results.py, report.py, cli.py
web/                  the browser page and build.py, which makes it one file
tests/                the NumPy twin, the v1 replay, the fake host and the tests of the commands and the page
experiments/          the scripts behind the simulated numbers here
```

Nothing in `rag-aware-routing` changes, so its container, its Vercel function and the unfinished v2 run never need a Rust compiler. When this folder becomes a repository, CI should run the formatter, Clippy and both test suites.

## Build order

1. **Rust core**, its NumPy twin and the simulation tests. **Built.** Wrong verdicts stay under 5% and the v1 replay matches.
2. **`verdict` on results you already have**, from a file with old and new scores. Useful by itself, with no model calls. **Built**, for CSV files.
3. **`plan` and `run`** with rule-scored questions. **Built**, but not yet tried on a real host.
4. **The blind judge**, its checks and `review`. **Built**, but not yet tried on a real host.
5. **Side-by-side judging** for questions without a reference answer. **Built**, but not yet tried on a real host.
6. **The browser page.** **Built**, as one file. It is live at [switchcheck-six.vercel.app](https://switchcheck-six.vercel.app).

## What already exists

Two young open-source tools come close, as described in their own docs on 29 December 2026:

- **[evalsig](https://github.com/vtensor/evalsig)** reads finished result files and returns allow, reject or inconclusive, with exit codes for CI. Its `gate` is a one-look test, yet its docs suggest collecting more data and running it again. Its repeat-safe `watch` tests only against zero.
- **[paired-eval](https://github.com/alloevil/paired-eval)** runs both models and a judge, and plans sample sizes. Its README and site do not mention repeated looks or a bar other than zero.

Neither mentions price in its verdict. What this design adds is a bar you choose, a verdict that is safe to check again, a run that stops itself and a live forecast. If you only need a CI gate on results you already have, try evalsig first.

## Not in the first version

- More than two models at once. For three candidates, run three checks and divide the 5% error rate by three.
- Splitting live traffic between models.
- Verdicts per question type. The report shows them as information only.
- A server, accounts or dashboards.

---

*Simulated numbers come from the engine in this folder, except the two rows for ordinary intervals, which come from an earlier [prototype](experiments/README.md#the-prototype). [experiments](experiments/README.md) has the scripts. Tables use at least 20,000 runs per case. In the first, row 1 covers bars of 2 to 5 points worse, row 2 covers 3 to 5, and row 3 covers the 12 cases in [simulations.rs](crates/core/tests/simulations.rs).*
