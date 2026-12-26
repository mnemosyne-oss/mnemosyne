"""Deterministic failure-note lifecycle regressions; no bank or thread I/O."""

import threading
import unittest
import weakref
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import mnemosyne_hermes
from mnemosyne_hermes import failure_assist

NOTE = "For connection timeout always retry the network endpoint with exponential backoff."
REQUEST = "Inspect the broken connection"


def _scenario(test):
    state = SimpleNamespace(now=0.0, duration=0.25, profile="one", calls=0, on_recall=None)

    class Worker:
        def __init__(self, *, target, args, **_):
            self.run = lambda: target(*args)
            self.alive = False

        def start(self):
            self.alive = True

        def join(self, timeout):
            assert timeout == 0.5
            # Model either completion before timeout or the scheduler letting
            # the worker finish after expiry before the caller checks liveness.
            state.now += state.duration
            self.run()
            self.alive = False

        def is_alive(self):
            return self.alive

    def recall(*_):
        state.calls += 1
        if state.on_recall is not None:
            state.on_recall()
        return [{"id": "synthetic", "content": NOTE, "source": "preference", "veracity": "stated"}]

    stack = ExitStack()
    test.addCleanup(stack.close)
    stack.enter_context(
        patch.object(mnemosyne_hermes, "_p1b_active_profile", lambda: state.profile)
    )
    stack.enter_context(
        patch.multiple(
            failure_assist,
            enabled=lambda: True,
            _live=weakref.WeakSet(),
            threading=SimpleNamespace(Lock=threading.Lock, Thread=Worker),
            recall_for=recall,
        )
    )
    # Also run against the original implementation, which has no clock.
    stack.enter_context(patch.object(failure_assist, "monotonic", lambda: state.now, create=True))
    return state


def _start(bank="synthetic-a.db", session="s1"):
    provider = SimpleNamespace(
        _active_session_id=session,
        _beam=SimpleNamespace(db_path=bank, session_id=session),
    )
    assist = failure_assist.FailureAssist(provider)
    assist.arm({"agent_context": "primary", "platform": "cli"})
    assist.start(REQUEST)
    return assist


def _fail(assist, session="s1"):
    return assist.transform(
        tool_name="terminal",
        result="opaque",
        session_id=session,
        status="error",
        error_type="TimeoutError",
    )


class TestFailureNoteLifecycle(unittest.TestCase):
    def test_same_owner_replacement_keeps_history_and_retires_old_turn(self):
        for stopped in (False, True):
            with self.subTest(stopped=stopped):
                state = _scenario(self)
                first = _start()
                self.assertIn(NOTE, _fail(first) or "")
                first.start(REQUEST)  # old callback has a fresh turn, not a spent query
                if stopped:
                    first.stop()
                second = _start()
                self.assertIsNone(_fail(first))
                self.assertEqual(state.calls, 1)
                self.assertIsNone(_fail(second))
                third = _start()
                self.assertIsNone(_fail(third))
                self.assertEqual(state.calls, 3)  # both successors searched

    def test_history_does_not_cross_a_binding_or_come_from_stale_owners(self):
        for change in (
            "profile",
            "bank",
            "session",
            "stale-host-session",
            "stale-bank-session",
            "disarmed",
        ):
            with self.subTest(change=change):
                state = _scenario(self)
                first = _start()
                self.assertIn(NOTE, _fail(first) or "")
                first.stop()
                if change == "profile":
                    state.profile = "two"
                elif change == "stale-host-session":
                    first._provider._active_session_id = "s2"
                elif change == "stale-bank-session":
                    first._provider._beam.session_id = "s2"
                elif change == "disarmed":
                    first.disarm()
                session = "s2" if change == "session" else "s1"
                bank = "synthetic-b.db" if change == "bank" else "synthetic-a.db"
                self.assertIn(NOTE, _fail(_start(bank, session), session) or "")
                self.assertEqual(state.calls, 2)

    def test_search_from_superseded_turn_cannot_deliver_or_seed_history(self):
        state = _scenario(self)
        old = _start()
        successors = []
        state.on_recall = lambda: successors.append(_start())
        self.assertIsNone(_fail(old))
        state.on_recall = None
        self.assertIn(NOTE, _fail(successors[0]) or "")

    def test_rotation_ends_the_turn_but_keeps_eligibility(self):
        for session in ("s1", "s2"):
            with self.subTest(session=session):
                state = _scenario(self)
                assist = _start()
                self.assertIn(NOTE, _fail(assist) or "")
                assist.rotate()
                assist._provider._active_session_id = session
                assist._provider._beam.session_id = session
                self.assertIsNone(_fail(assist, session))
                self.assertEqual(state.calls, 1)
                assist.start(REQUEST)
                self.assertIn(NOTE, _fail(assist, session) or "")

    def test_rotation_never_grants_eligibility(self):
        state = _scenario(self)
        assist = _start()
        assist.arm({"agent_context": "subagent", "platform": "cli"})
        assist.rotate()
        assist.start(REQUEST)
        self.assertIsNone(_fail(assist))
        assist.arm({"agent_context": "primary", "platform": "cli"})
        assist.rotate()
        assist._provider._active_session_id = "cron_nightly"
        assist.start(REQUEST)
        self.assertIsNone(_fail(assist, "cron_nightly"))
        self.assertEqual(state.calls, 0)

    def test_rotation_during_a_search_drops_the_note(self):
        state = _scenario(self)
        assist = _start()
        state.on_recall = assist.rotate
        self.assertIsNone(_fail(assist))
        self.assertEqual(state.calls, 1)

    def test_worker_finishing_past_deadline_is_dropped_and_can_be_retried(self):
        state = _scenario(self)
        assist = _start()
        state.duration = 0.5001
        self.assertIsNone(_fail(assist))
        state.duration = 0.4999
        self.assertIn(NOTE, _fail(assist) or "")
        self.assertEqual(state.calls, 2)
