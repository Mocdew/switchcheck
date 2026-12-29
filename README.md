# switchcheck

Should you switch to another model? `switchcheck` answers **switch**, **don't switch** or **not enough data yet**, from votes on your own questions. It also says how likely more questions are to settle it.

A **vote** is the new model's score minus the old model's on one topic. With pass or fail scoring it is 1, 0 or -1.

**Status:** it reads results you already have, from a file or from Python. Calling the models and scoring their answers come next: see the [build order](DESIGN.md#build-order).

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

It exits with 0 for switch, 10 for don't switch, 20 for not enough data yet, and 2 for input it cannot use.

**To keep the guarantee**, choose the bar before you look at the results. When you add questions, put them at the end of the file and on new topics, then run it again. The command cannot check either of these for you.

If the old model scores under 50%, it never says switch: questions that both models fail look like agreement.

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

The Python tests compare the Rust code with a second version written in NumPy, replay published results and test the command:

```bash
uv run pytest
```

`uv run` rebuilds the Rust code when it has changed.

## Where things are

| Path | What it holds |
| :--- | :--- |
| `crates/core` | The maths, in Rust. No input or output |
| `crates/python` | The bindings that let Python call it |
| `python/switchcheck` | The Python package and the command |
| `tests` | The NumPy version, the replay and the command's tests |
| `experiments` | The scripts behind the design's simulated numbers |
| `DESIGN.md` | How it works, why, and what comes next |
