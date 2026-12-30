"""The browser page must say exactly what the command says. This runs the built page's own engine in
Node, so it is skipped without Node or Rust's WebAssembly target."""

from __future__ import annotations

import csv
import json
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from switchcheck import Rule, odds, read
from switchcheck.report import EQUALLY_GOOD, EQUALLY_LIKED, SIZES, _bar, report
from switchcheck.results import load

ROOT = Path(__file__).parent.parent
V1 = ROOT / "tests/data/v1_results.csv"


def has_target() -> bool:
    if not (shutil.which("node") and shutil.which("cargo") and shutil.which("rustc")):
        return False
    command = ["rustc", "--print=target-libdir", "--target=wasm32-unknown-unknown"]
    found = subprocess.run(command, check=False, capture_output=True, text=True)
    return found.returncode == 0 and Path(found.stdout.strip()).is_dir()


pytestmark = pytest.mark.skipif(not has_target(), reason="needs Node and the WebAssembly target")


@pytest.fixture(scope="module")
def page() -> Path:
    subprocess.run([sys.executable, ROOT / "web/build.py"], check=True)
    return ROOT / "web/dist/switchcheck.html"


@pytest.fixture(scope="module")
def ask(page):
    def run(jobs: list[dict]) -> list:
        command = ["node", ROOT / "tests/page_engine.js", page]
        done = subprocess.run(
            command, input=json.dumps(jobs), check=True, stdout=subprocess.PIPE, encoding="utf-8"
        )
        return json.loads(done.stdout)

    return run


def in_python(path: Path, text: str, bar: float, old: str = "old", new: str = "new") -> str:
    path.write_text(text, encoding="utf-8", newline="")
    try:
        return report(Rule(bar), load(path, old, new), old, new).text
    except (ValueError, csv.Error) as problem:
        return f"problem: {problem}"


def random_file(rng: random.Random) -> str:
    kind = rng.choice([[0, 1], [0, 0.5, 1], [0, 0.1, 0.25, 0.3, 0.7, 1], None])
    better, topics = rng.uniform(-0.4, 0.4), rng.choice([3, 1_000])
    rows = ["old,new,group"]
    for _ in range(rng.choice([1, 2, 7, 40, 200, 600])):
        scores = [rng.choice(kind) if kind else rng.random() for _ in range(2)]
        if rng.random() < abs(better):
            scores = [0, 1] if better > 0 else [1, 0]
        elif rng.random() < 0.6:
            scores[1] = scores[0]
        group = rng.choice(["", f"t{rng.randrange(topics)}"])
        rows.append(f"{scores[0]},{scores[1]},{group}")
    return "\n".join(rows) + "\n"


def test_reports_are_the_same_text(ask, tmp_path):
    rng = random.Random(6)
    bars = [-0.1, -0.05, -0.02, 0.0, 0.01, 0.05, -0.3, -0.125]
    jobs = [
        {"kind": "report", "bar": rng.choice(bars), "text": random_file(rng)} for _ in range(40)
    ]
    jobs.append({"kind": "report", "bar": -0.05, "text": V1.read_text(), "old": "top"})
    jobs[-1]["new"] = "cheap"
    for job in jobs:
        job.setdefault("old", "old")
        job.setdefault("new", "new")
    seen = set()
    for job, said in zip(jobs, ask(jobs), strict=True):
        path = tmp_path / "scores.csv"
        assert said == in_python(path, job["text"], job["bar"], job["old"], job["new"])
        seen.add(said.split("   ")[0])
        seen.add("held back" if "Held back" in said else "")
    assert seen >= {"SWITCH", "DON'T SWITCH", "NOT ENOUGH DATA YET", "held back"}


@pytest.mark.parametrize(
    "text",
    [
        "",
        "old,new\n",
        "old,mine\n1,1\n",
        "old,new\n1,\n",
        "old,new\n1\n",
        "old,new\n1,2\n",
        "old,new\n1,nan\n",
        "old,new\n1,yes\n",
        "old,new\n1,1,1\n",
        "old,new\n1,0\n\n1,-0.1\n",
        'old,new,note\n1,0,"two\nlines"\n1,x,\n',
        "\ufeffold,new\r\n1,0\r\n0.5,.5\r\n1.,1e-1\r\n",
        'old,new,"a ""note"""\n1, 1 ,"x,y"\n"1",0,\n',
        "old,new,group\n1,0, a \n1,1,a\n1,1,\n1,1",
    ],
)
def test_odd_files_are_read_or_refused_alike(ask, tmp_path, text):
    said = ask([{"kind": "report", "bar": -0.05, "text": text, "old": "old", "new": "new"}])
    assert said == [in_python(tmp_path / "scores.csv", text, -0.05)]


def test_the_same_column_twice_is_refused(ask):
    job = {"kind": "report", "bar": 0, "text": "a,b\n1,1\n", "old": "a", "new": "a"}
    assert ask([job]) == ["problem: the old and new scores are the same column, 'a'"]


def test_the_table_of_odds(ask):
    jobs = [
        {"kind": "odds", "bar": bar, "mix": mix}
        for mix in ("scores", "side_by_side")
        for bar in (-0.1, -0.05, 0.02)
    ]
    for job, chances in zip(jobs, ask(jobs), strict=True):
        votes = EQUALLY_GOOD if job["mix"] == "scores" else EQUALLY_LIKED
        expected = [
            after.switch + after.dont_switch for after in odds(Rule(job["bar"]), votes, SIZES)
        ]
        assert chances == expected


def test_the_chart_shows_what_each_look_would_have_said(ask, tmp_path):
    job = {"kind": "parts", "bar": -0.05, "text": V1.read_text(), "old": "top", "new": "cheap"}
    [parts] = ask([job])
    votes = [topic.vote for topic in load(V1, "top", "cheap")]
    assert parts["history"][-1][0] == len(votes)
    for size, *numbers in parts["history"]:
        reading = read(Rule(-0.05), votes[:size])
        expected = [reading.change, reading.at_least, reading.at_most]
        assert numbers == pytest.approx(expected, abs=1e-12)


def test_numbers_and_bars_are_written_alike(ask):
    rng = random.Random(1)
    numbers = [n / 8 for n in range(-40, 41)] + [rng.uniform(-100, 100) for _ in range(300)]
    jobs = [{"kind": "fixed", "number": n, "digits": d} for n in numbers for d in (0, 1)]
    expected = [f"{job['number']:z.{job['digits']}f}" for job in jobs]
    assert ask(jobs) == expected

    bars = [0, -0.01, 0.01, -0.05, 0.025, -0.125, 0.3]
    jobs = [{"kind": "bar", "bar": b, "side_by_side": s} for b in bars for s in (True, False)]
    assert ask(jobs) == [_bar(job["bar"], job["side_by_side"]) for job in jobs]


def test_the_file_stands_alone_and_gives_nothing_away(page):
    text = page.read_text(encoding="utf-8")
    assert "{{" not in re.sub(r"<script.*?</script>", "", text, flags=re.DOTALL)
    code = "https://github.com/Mocdew/switchcheck"  # A link to follow, not something to load
    assert set(re.findall(r"https?://[^\"' ]+", text)) == {"http://www.w3.org/2000/svg", code}
    assert not re.search(r"\bsrc=|<link\b", text)
    links = set(re.findall(r'\bhref="([^"]*)"', text))
    pages = {f"#{page}" for page in re.findall(r'data-page="(\w+)"', text)}
    assert links == pages | {code}  # Every page is in the menu, and no link leads nowhere
    assert "default-src 'none'" in text and "connect-src" not in text
    core = (ROOT / "target/wasm32-unknown-unknown/release/switchcheck_web.wasm").read_bytes()
    assert str(Path.home()).encode() not in core and str(Path.home()) not in text
