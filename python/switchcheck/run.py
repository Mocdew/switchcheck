"""Ask, score and stop when the check is settled."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from switchcheck import client
from switchcheck._core import Rule
from switchcheck.client import CallError
from switchcheck.plan import Look, Question
from switchcheck.report import decide, judge_failed
from switchcheck.store import SIDES, Answer, Check, Choice, Grade

BATCH = 10  # Questions between looks at the verdict
BACKOFF = (1.0, 4.0)  # Seconds before each new try after an error
MAX_LIMITED = 10  # Rate limits in a row for one question before giving up
MAX_WAIT = 120.0  # A longer wait than this is a quota, not a rate limit
SUSPICIOUS = 3  # Questions in a row without an answer before checking on the host


@dataclass
class _Host:
    """What the calls to one model have in common."""

    resume_at: float = 0.0
    failed_in_a_row: int = 0
    failures: list[tuple[str, str]] = field(default_factory=list)


def run(
    check: Check, *, limit: int | None, parallel: int, progress: Callable[[str], None]
) -> str | None:
    """Ask in small batches until the check is settled. Returns why it stopped early, if it did."""
    for model in check.plan.models.values():
        client.api_key(model)  # Fail before the first call, not halfway through
    rule = Rule(check.plan.bar)
    with check.writing():
        asker = _Asker(check, parallel)
        already = len(check.unfinished())
        if stopped := _test_judge(check, asker, limit, progress):
            return stopped
        while True:
            topics, dropped = check.counted()
            if decide(rule, topics, len(dropped), check.trust, check.plan.side_by_side).final:
                return None
            waiting = check.unfinished()
            asked = already - len(waiting)
            batch = waiting[: BATCH if limit is None else min(BATCH, limit - asked)]
            if not waiting:
                return None
            if not batch:
                return f"asked {asked:,} questions, the --limit for this run"
            asker.answers(batch)
            asker.grades([look for question in batch for look in check.ungraded(question)])
            left = len(check.unfinished())
            progress(f"{len(check.questions) - left:,} of {len(check.questions):,} questions done")
            if asker.stopped:
                return asker.stopped


def _test_judge(
    check: Check, asker: _Asker, limit: int | None, progress: Callable[[str], None]
) -> str | None:
    """Give the judge answers that are known to be right and wrong, before paying for any others.
    Returns why the run cannot go on, if so."""
    asked = 0
    while (needed := check.unanswered(check.test_pool())) and not asker.stopped:
        if limit is not None and asked >= limit:
            return f"asked {asked:,} questions, the --limit for this run"
        batch = needed[: BATCH if limit is None else min(BATCH, limit - asked)]
        progress(f"Getting {len(needed)} pairs of answers to test the judge with")
        asker.answers(batch)
        asked += len(batch)
    if asker.stopped:
        return asker.stopped
    if check.test_pool() and not check.judge_tests():
        return (
            "the judge cannot be tested, because the old model's first answers are unusable or "
            "too alike. Look at them in answers.jsonl"
        )
    waiting = [look for look, _ in check.judge_tests() if not check.grade(look)]
    if waiting:
        progress(f"Testing the judge {len(waiting)} times where the right reply is known")
        asker.grades(waiting)
    if asker.stopped:
        return asker.stopped
    mistakes = check.judge_mistakes()
    if mistakes is None:
        return "the judge did not finish its test. Run it again to go on"
    return judge_failed(check, mistakes) if mistakes else None


@dataclass(frozen=True)
class _Call:
    """One call to make. `role` is old, new or judge."""

    role: str
    key: str
    make: Callable[[], Answer | Grade | Choice]


class _Asker:
    def __init__(self, check: Check, parallel: int) -> None:
        self.check = check
        self.parallel = parallel
        self.stopped: str | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._hosts = {role: _Host() for role in check.plan.models}
        self._ids: dict[str, str | None] = {}
        for side in SIDES:
            saved = (check.answer(side, question) for question in check.questions)
            self._ids[side] = next((a.model_id for a in saved if a and a.model_id), None)
        judge = check.plan.judge
        grades = (g for g in check.grades.values() if judge and g.judge == judge.name)
        self._ids["judge"] = next((g.model_id for g in grades if g.model_id), None)

    def answers(self, batch: list[Question]) -> None:
        """Get both models' answers."""
        self._make(
            [
                self._answer(side, question)
                for question in batch
                for side in SIDES
                if not self.check.answer(side, question)
            ]
        )

    def grades(self, looks: list[Look]) -> None:
        """Get the judge's word."""
        self._make([self._grade(look) for look in looks])

    def _answer(self, side: str, question: Question) -> _Call:
        plan = self.check.plan
        key = plan.key(side, question.prompt)
        return _Call(side, key, lambda: client.ask(plan, side, question.prompt))

    def _grade(self, look: Look) -> _Call:
        plan = self.check.plan
        return _Call("judge", plan.look_key(look), lambda: client.grade(plan, look))

    def _make(self, calls: list[_Call]) -> None:
        """Make the calls. Each result is saved as soon as it arrives."""
        if self.stopped or not calls:
            return
        pools = {role: ThreadPoolExecutor(self.parallel) for role in self._hosts}
        jobs = [pools[call.role].submit(self._try, call) for call in calls]
        try:
            for job in jobs:
                job.result()
        except BaseException:  # Ctrl-C too: let the calls in flight finish and be saved
            self._stop.set()
            raise
        finally:
            for pool in pools.values():
                pool.shutdown(cancel_futures=self._stop.is_set())
        for role, host in self._hosts.items():
            if host.failed_in_a_row and not self.stopped:
                self._check_on_host(role)
        for role, host in self._hosts.items():
            if not self.stopped:
                for key, error in host.failures:
                    self.check.strike(role, key, error)
            host.failures.clear()

    def _halt(self, reason: str) -> None:
        with self._lock:
            self.stopped = self.stopped or reason
        self._stop.set()

    def _try(self, call: _Call) -> None:
        host, name = self._hosts[call.role], self.check.plan.models[call.role].name
        tries = limited = 0
        while not self._stop.is_set():
            if (wait := host.resume_at - time.monotonic()) > 0:
                self._stop.wait(wait)
                continue
            try:
                result = call.make()
            except CallError as error:
                if error.status == 429:
                    limited += 1
                    pause = error.wait if error.wait is not None else 2.0 ** min(limited, 6)
                    if _is_quota(str(error)) or pause > MAX_WAIT or limited > MAX_LIMITED:
                        return self._halt(f"{name} has reached a limit ({error})")
                    host.resume_at = max(host.resume_at, time.monotonic() + pause + 0.05)
                    continue
                if error.status in (401, 402, 403, 404) or 300 <= (error.status or 0) < 400:
                    return self._halt(f"{name} refused the call ({error})")
                worth_another_try = error.status in (None, 200, 408) or error.status >= 500
                if worth_another_try and tries < len(BACKOFF):
                    self._stop.wait(BACKOFF[tries])
                    tries += 1
                    continue
                if error.status is None:
                    return self._halt(f"{name}: {error}")
                return self._no_result(call, str(error))
            with self._lock:
                expected = self._ids[call.role] = self._ids[call.role] or result.model_id
                host.failed_in_a_row = 0
            if result.model_id and result.model_id != expected:
                return self._halt(
                    f"the host changed the model behind {name}, from {expected} to "
                    f"{result.model_id}. Results from both cannot be mixed: start a new check"
                )
            return self.check.save(result)
        return None

    def _no_result(self, call: _Call, error: str) -> None:
        host = self._hosts[call.role]
        with self._lock:
            host.failures.append((call.key, error))
            host.failed_in_a_row += 1
            suspicious = host.failed_in_a_row % SUSPICIOUS == 0
        if suspicious:
            self._check_on_host(call.role)

    def _known(self, role: str) -> _Call | None:
        """A call that this host has answered before."""
        check = self.check
        if role != "judge":
            answered = (q for q in check.questions if check.answer(role, q))
            return next((self._answer(role, q) for q in answered), None)
        tests = (look for look, _ in check.judge_tests() if check.grade(look))
        return next((self._grade(look) for look in tests), None)

    def _check_on_host(self, role: str) -> None:
        """Is the host down, or are these questions the trouble? Ask one it has answered before.

        This costs one call, but without it an outage would drop good questions, or a few bad ones
        would look like an outage and block the check for ever.
        """
        host, name = self._hosts[role], self.check.plan.models[role].name
        known = self._known(role)
        try:
            if known:
                known.make()
        except CallError as error:
            # A host that says "too many", or a judge that rambles, is at least up
            if error.status not in (200, 429):
                return self._halt(f"{name} is not answering ({error})")
        if not known:
            _, error = host.failures[-1]
            return self._halt(f"{name} has not given a single usable answer ({error})")
        with self._lock:
            host.failed_in_a_row = 0
        return None


def _is_quota(message: str) -> bool:
    text = message.lower()
    return any(sign in text for sign in ("per day", "(rpd)", "(tpd)", "insufficient_quota"))
