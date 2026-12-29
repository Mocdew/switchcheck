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
from switchcheck.plan import Question
from switchcheck.report import decide
from switchcheck.store import SIDES, Check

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
    failures: list[tuple[Question, str]] = field(default_factory=list)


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
        while True:
            topics, dropped = check.counted()
            if decide(rule, topics, len(dropped)).final:
                return None
            waiting = check.unfinished()
            asked = already - len(waiting)
            batch = waiting[: BATCH if limit is None else min(BATCH, limit - asked)]
            if not waiting:
                return None
            if not batch:
                return f"asked {asked:,} questions, the --limit for this run"
            asker.ask(batch)
            left = len(check.unfinished())
            progress(f"{len(check.questions) - left:,} of {len(check.questions):,} questions done")
            if asker.stopped:
                return asker.stopped


class _Asker:
    def __init__(self, check: Check, parallel: int) -> None:
        self.check = check
        self.parallel = parallel
        self.stopped: str | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._hosts = {side: _Host() for side in SIDES}
        self._ids: dict[str, str | None] = {}
        for side in SIDES:
            saved = (check.answer(side, question) for question in check.questions)
            self._ids[side] = next((a.model_id for a in saved if a and a.model_id), None)

    def ask(self, batch: list[Question]) -> None:
        """Get both models' answers. Each one is saved as soon as it arrives."""
        pools = {side: ThreadPoolExecutor(self.parallel) for side in SIDES}
        jobs = [
            pools[side].submit(self._answer, side, question)
            for question in batch
            for side in SIDES
            if not self.check.answer(side, question)
        ]
        try:
            for job in jobs:
                job.result()
        except BaseException:  # Ctrl-C too: let the calls in flight finish and be saved
            self._stop.set()
            raise
        finally:
            for pool in pools.values():
                pool.shutdown(cancel_futures=self._stop.is_set())
        for side, host in self._hosts.items():
            if host.failed_in_a_row and not self.stopped:
                self._check_on_host(side)
        for side, host in self._hosts.items():
            if not self.stopped:
                for question, error in host.failures:
                    self.check.strike(side, question, error)
            host.failures.clear()

    def _halt(self, reason: str) -> None:
        with self._lock:
            self.stopped = self.stopped or reason
        self._stop.set()

    def _answer(self, side: str, question: Question) -> None:
        host, name = self._hosts[side], self.check.plan.models[side].name
        tries = limited = 0
        while not self._stop.is_set():
            if (wait := host.resume_at - time.monotonic()) > 0:
                self._stop.wait(wait)
                continue
            try:
                answer = client.ask(self.check.plan, side, question.prompt)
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
                worth_another_try = error.status is None or error.status >= 500
                if (worth_another_try or error.status == 408) and tries < len(BACKOFF):
                    self._stop.wait(BACKOFF[tries])
                    tries += 1
                    continue
                if error.status is None:
                    return self._halt(f"{name}: {error}")
                return self._no_answer(side, question, str(error))
            with self._lock:
                expected = self._ids[side] = self._ids[side] or answer.model_id
                host.failed_in_a_row = 0
            if answer.model_id and answer.model_id != expected:
                return self._halt(
                    f"the host changed the model behind {name}, from {expected} to "
                    f"{answer.model_id}. Answers from both cannot be mixed: start a new check"
                )
            return self.check.save(answer)
        return None

    def _no_answer(self, side: str, question: Question, error: str) -> None:
        host = self._hosts[side]
        with self._lock:
            host.failures.append((question, error))
            host.failed_in_a_row += 1
            suspicious = host.failed_in_a_row % SUSPICIOUS == 0
        if suspicious:
            self._check_on_host(side)

    def _check_on_host(self, side: str) -> None:
        """Is the host down, or are these questions the trouble? Ask one it has answered before.

        This costs one call, but without it an outage would drop good questions, or a few bad ones
        would look like an outage and block the check for ever.
        """
        host, name = self._hosts[side], self.check.plan.models[side].name
        known = next((q for q in self.check.questions if self.check.answer(side, q)), None)
        try:
            if known:
                client.ask(self.check.plan, side, known.prompt)
        except CallError as error:
            if error.status != 429:  # Only a host that is up can say "too many"
                return self._halt(f"{name} is not answering ({error})")
        if not known:
            _, error = host.failures[-1]
            return self._halt(f"{name} has not answered a single question ({error})")
        with self._lock:
            host.failed_in_a_row = 0
        return None


def _is_quota(message: str) -> bool:
    text = message.lower()
    return any(sign in text for sign in ("per day", "(rpd)", "(tpd)", "insufficient_quota"))
