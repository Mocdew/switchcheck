"""The `verdict` command, from a file to its report and exit code."""

from __future__ import annotations

import os
import subprocess
import sysconfig
from pathlib import Path

import pytest

from switchcheck.cli import main

V1 = Path(__file__).parent / "data/v1_results.csv"


@pytest.fixture
def check(tmp_path, capsys):
    """Run the command on some CSV text. Returns the exit code and what it printed."""

    def run(text: str, *options: str, bar: str = "-0.05") -> tuple[int, str]:
        path = tmp_path / "results.csv"
        path.write_text(text, encoding="utf-8")
        try:
            code = main(["verdict", str(path), "--bar", bar, *options])
        except SystemExit as stop:
            code = stop.code
        printed = capsys.readouterr()
        return code, printed.out + printed.err

    return run


def test_the_example_in_the_design(capsys):
    code = main(["verdict", str(V1), "--bar", "-0.05", "--old", "top", "--new", "cheap"])
    text = capsys.readouterr().out
    assert code == 20
    assert text.startswith("NOT ENOUGH DATA YET   top → cheap\n")
    assert "up to 5 points worse is fine" in text
    assert "81.1% → 77.4% passed (-3.7 points), 111 questions on 95 topics" in text
    assert "15 of 111 questions" in text
    assert "between -14.9 and +6.9 points" in text
    assert "250 on new topics: 13% chance of a verdict" in text
    assert "about 1,200 for an even chance" in text


def test_the_installed_command_works_where_arrows_do_not_print():
    command = Path(sysconfig.get_path("scripts")) / "switchcheck"
    done = subprocess.run(
        [command, "verdict", V1, "--bar", "-0.05", "--old", "top", "--new", "cheap"],
        env={**os.environ, "PYTHONIOENCODING": "ascii"},
        check=False,
        capture_output=True,
        text=True,
    )
    assert (done.returncode, done.stderr) == (20, "")
    assert "top ? cheap" in done.stdout


def test_switch(check):
    code, text = check("old,new\n" + "1,1\n" * 100)
    assert code == 0
    assert text.startswith("SWITCH ")
    assert "88 questions on 88 topics" in text
    assert "after 88 topics. The 12 later topics cannot undo it" in text


def test_dont_switch(check):
    code, text = check("old,new\n" + "1,0\n" * 30)
    assert code == 10
    assert text.startswith("DON'T SWITCH ")


def test_no_switch_when_the_old_model_fails_most_questions(check):
    code, text = check("old,new\n" + "0,0\n" * 60 + "1,1\n" * 40)
    assert code == 20
    assert text.startswith("NOT ENOUGH DATA YET ")
    assert "the votes say switch, but old scores under 50%" in text


def test_a_group_shares_one_vote_and_blank_groups_do_not(check):
    grouped = "old,new,group\n" + "1,1,a\n" * 100
    assert "100 questions on 1 topic\n" in check(grouped)[1]
    assert check("old,new,group\n" + "1,1,\n" * 100)[0] == 0


def test_part_marks_and_files_saved_by_excel(check):
    code, text = check("\ufeffold,new\r\n0.5,0.75\r\n1,1\r\n")
    assert code == 20
    assert "75.0% → 87.5% average score (+12.5 points)" in text


@pytest.mark.parametrize(
    ("text", "options", "problem"),
    [
        ("old,new\n1,1\n1,\n", [], "line 3: 'new' must be a score from 0 to 1 (got '')"),
        ("old,new\n1\n", [], "line 2: 'new' must be a score"),
        ("old,new\n4,5\n", [], "line 2: 'old' must be a score"),
        ("old,new\nnan,1\n", [], "line 2: 'old' must be a score"),
        ("old,new\npass,fail\n", [], "(got 'pass')"),
        ("question,old,new\nHi, there,1,1\n", [], "line 2 has more cells than the header"),
        ("old,new\n", [], "the file has no scores"),
        ("", [], "no column 'old'"),
        ("top,cheap\n1,1\n", [], "no column 'old'. The file has: top, cheap"),
        ("old,new\n1,1\n", ["--new", "old"], "the same column"),
    ],
)
def test_bad_files_are_refused(check, text: str, options: list[str], problem: str):
    code, printed = check(text, *options)
    assert code == 2
    assert problem in printed


def test_bad_options_are_refused(check, capsys):
    code, printed = check("old,new\n1,1\n", bar="-5")
    assert code == 2 and "5 points is 0.05" in printed
    for missing in (["verdict", str(V1)], ["verdict", "no-such-file.csv", "--bar", "-0.05"]):
        assert main(missing) == 2
        assert "switchcheck: " in capsys.readouterr().err


@pytest.mark.parametrize(
    ("bar", "words"),
    [
        ("0", "at least as good"),
        ("0.02", "at least 2 points better"),
        ("-0.01", "up to 1 point worse"),
    ],
)
def test_the_bar_in_words(check, bar: str, words: str):
    assert words in check("old,new\n1,1\n", bar=bar)[1]
