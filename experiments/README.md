# Experiments

The scripts behind the simulated numbers in [DESIGN.md](../DESIGN.md). Nothing in the package depends on them.

| Script | What it measures | Takes |
| :--- | :--- | ---: |
| `design_numbers.py` | How many questions a verdict takes, and what happens when questions share topics | 15 seconds |
| `forecast_honesty.py` | What the forecast says, against what then happens | 5 minutes |
| `judge_mistakes.py` | How often a judge's mistakes lead to a wrong "switch" | 10 seconds |
| `review_sample.py` | Whether a review of 20 matching questions is enough | 1 minute |
| `side_by_side.py` | The same for side-by-side checks, and how many questions they take | 1 minute |
| `numpy_speed.py` | A forecast in Rust and in NumPy | 20 seconds |

```bash
uv run python experiments/design_numbers.py
```

The highest rate of wrong verdicts comes from the Rust tests:

```bash
cargo test --test simulations -- --nocapture
```

## The prototype

`prototype/` holds the rough scripts that the design was first worked out with, before the Rust core existed. They are the only source for the two rows on ordinary intervals (`t2_peek.py` and `t3_need.py`) and for the effect of a careless judge (`t8_traps.py`).

They need NumPy, SciPy and one compiled file. Those that import `pairs.py` also read the v1 run in the `Rag aware routing ` folder.

```bash
cd experiments/prototype && clang -O3 -mcpu=native -ffast-math -shared -fPIC core.c -o core.dylib
```
