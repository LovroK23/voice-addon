import asyncio
import sys
from pathlib import Path

import pytest
from acp.schema import PermissionOption

from voice_addon.harness import AcpHarness, pick_option

FAKE_AGENT = [sys.executable, str(Path(__file__).with_name("fake_agent.py"))]


def run(coro):
    return asyncio.run(asyncio.wait_for(coro, timeout=15))


async def until(predicate, timeout=5.0):
    loop = asyncio.get_running_loop()
    end = loop.time() + timeout
    while not predicate():
        if loop.time() > end:
            raise TimeoutError("condition not met")
        await asyncio.sleep(0.02)


class Harness:
    """Start the fake agent, collect events, always close."""

    def __init__(self):
        self.events = []
        self.h = AcpHarness(FAKE_AGENT, on_event=self.events.append)

    async def __aenter__(self):
        await self.h.start()
        return self

    async def __aexit__(self, *exc):
        await self.h.close()

    def of(self, kind):
        return [e for e in self.events if e["type"] == kind]


def test_submit_returns_result():
    async def go():
        async with Harness() as t:
            task = await t.h.submit("summarise the notes")
            await t.h.wait(task)
            [result] = t.of("result")
            assert result["task"] == task
            assert result["text"] == "done: summarise the notes"
            assert t.h.tasks()[0].status == "done"

    run(go())


def test_several_tasks_run_in_their_own_sessions():
    async def go():
        async with Harness() as t:
            a = await t.h.submit("first")
            b = await t.h.submit("second")
            assert a != b
            await t.h.wait(a)
            await t.h.wait(b)
            texts = {e["task"]: e["text"] for e in t.of("result")}
            assert texts == {a: "done: first", b: "done: second"}

    run(go())


def test_question_is_asked_and_answer_goes_back():
    async def go():
        async with Harness() as t:
            task = await t.h.submit("ask before deleting")
            await until(lambda: t.of("question"))
            [question] = t.of("question")
            assert question["text"] == "Delete the old branch?"
            assert question["options"] == ["Allow", "Reject"]
            assert t.h.tasks()[0].status == "needs_you"
            assert await t.h.answer(question["question"], "yeah go ahead")
            await t.h.wait(task)
            assert t.of("result")[0]["text"] == "chose: yes"

    run(go())


def test_unclear_answer_is_not_taken():
    async def go():
        async with Harness() as t:
            task = await t.h.submit("ask something")
            await until(lambda: t.of("question"))
            qid = t.of("question")[0]["question"]
            assert not await t.h.answer(qid, "hmm, what was that")
            assert await t.h.answer(qid, "no, don't")
            await t.h.wait(task)
            assert t.of("result")[0]["text"] == "chose: no"

    run(go())


def test_cancel_calls_off_without_a_result():
    async def go():
        async with Harness() as t:
            task = await t.h.submit("slow job")
            await until(lambda: len(t.of("progress")) >= 2)
            await asyncio.sleep(0.1)
            assert [e["text"] for e in t.of("progress")] == ["Working slowly", "grep -rn TODO"]
            await t.h.cancel(task)
            await t.h.wait(task)
            assert t.h.tasks()[0].status == "called_off"
            assert t.of("result") == []

    run(go())


def test_steer_cancels_the_turn_and_prompts_again():
    async def go():
        async with Harness() as t:
            task = await t.h.submit("slow job")
            await until(lambda: t.of("progress"))
            await t.h.steer(task, "make it short")
            await t.h.wait(task)
            [result] = t.of("result")
            assert result["text"] == "done: make it short"

    run(go())


def test_agent_error_marks_task_failed():
    async def go():
        async with Harness() as t:
            task = await t.h.submit("boom")
            await t.h.wait(task)
            assert t.h.tasks()[0].status == "failed"
            assert t.of("failed")[0]["task"] == task

    run(go())


def test_pick_option():
    options = [
        PermissionOption(option_id="a1", name="Allow once", kind="allow_once"),
        PermissionOption(option_id="a2", name="Always allow", kind="allow_always"),
        PermissionOption(option_id="r1", name="Reject", kind="reject_once"),
    ]
    assert pick_option("sure", options) == "a1"
    assert pick_option("Yeah, go ahead.", options) == "a1"
    assert pick_option("always allow", options) == "a2"
    assert pick_option("no, don't do it", options) == "r1"
    assert pick_option("don't allow it", options) == "r1"
    assert pick_option("what?", options) is None


def test_pick_option_fails_closed():
    options = [
        PermissionOption(option_id="a1", name="Allow once", kind="allow_once"),
        PermissionOption(option_id="a2", name="Always allow", kind="allow_always"),
        PermissionOption(option_id="r1", name="Reject", kind="reject_once"),
    ]
    # doubt, delay or negation never grants
    for reply in [
        "it's not okay",
        "never allow that",
        "yes, but wait",
        "hold on",
        "I'm not sure",
        "maybe",
        "okay no",
        "I can't allow it",
    ]:
        assert pick_option(reply, options) == "r1", reply
    # vague or partial replies are asked again, not granted
    for reply in ["", "hmm", "okay so what does it delete", "yes and also check the logs"]:
        assert pick_option(reply, options) is None, reply
    # a plain yes never picks "always allow"
    assert pick_option("yes", options) == "a1"
    # without a reject option a no just asks again
    only_allow = [options[0]]
    assert pick_option("no", only_allow) is None


def test_safe_strips_control_and_format_characters():
    from voice_addon.text import safe, safe_block

    assert safe("ok\x1b[2J\x1b]0;title\x07 done") == "ok[2J]0;title done"
    assert safe("a\u202eb\u200bc") == "abc"  # bidi override and zero-width space
    assert safe("line one\n[2] asks: fake") == "line one [2] asks: fake"
    assert safe_block("first\n[2] asks: fake") == "    first\n    [2] asks: fake"


def test_answer_goes_only_to_the_open_question():
    async def go():
        async with Harness() as t:
            a = await t.h.submit("ask first")
            b = await t.h.submit("ask second")
            await until(lambda: len(t.of("question")) == 2)
            qa, qb = (
                next(e["question"] for e in t.of("question") if e["task"] == x) for x in (a, b)
            )
            assert [q.id for q in t.h.questions()] == [e["question"] for e in t.of("question")]
            assert await t.h.answer(qb, "no")
            await t.h.wait(b)
            # the answered question is closed: a second answer cannot land anywhere
            try:
                await t.h.answer(qb, "yes")
            except ValueError:
                pass
            else:
                raise AssertionError("closed question took an answer")
            assert t.h.tasks()[0].status == "needs_you"
            await t.h.cancel(a)
            await t.h.wait(a)
            assert t.h.questions() == []
            try:
                await t.h.answer(qa, "yes")  # cancelled with its task
            except ValueError:
                pass
            else:
                raise AssertionError("cancelled question took an answer")
            texts = {e["task"]: e["text"] for e in t.of("result")}
            assert texts == {b: "chose: no"}

    run(go())


def test_the_client_can_choose_the_agents_login():
    async def go(auth_method):
        h = AcpHarness(FAKE_AGENT, auth_method=auth_method)
        await h.start()
        try:
            task = await h.submit("login?")
            await asyncio.wait_for(h.wait(task), 10)
            return h.auth_methods, h.tasks()[0].text
        finally:
            await h.close()

    assert asyncio.run(go(None)) == (["api-key"], "login: none")
    assert asyncio.run(go("api-key")) == (["api-key"], "login: api-key")


def test_a_login_the_agent_does_not_offer_is_refused():
    async def go():
        h = AcpHarness(FAKE_AGENT, auth_method="oauth")
        try:
            with pytest.raises(ValueError, match="It offers: api-key"):
                await h.start()
        finally:
            await h.close()

    asyncio.run(go())


def test_an_agent_in_this_process_works_the_same():
    from fake_agent import FakeAgent

    async def go():
        events = []
        h = AcpHarness(agent=FakeAgent(), on_event=events.append)
        await h.start()
        try:
            task = await h.submit("summarise the notes")
            await h.wait(task)
            assert [e["text"] for e in events if e["type"] == "result"] == [
                "done: summarise the notes"
            ]
            asking = await h.submit("ask before deleting")
            await until(lambda: h.questions(asking))
            assert await h.answer(h.questions(asking)[0].id, "yes")
            await h.wait(asking)
            assert h.tasks()[1].text == "chose: yes"
        finally:
            await h.close()

    run(go())


def test_the_harness_takes_a_command_or_an_agent_not_both():
    with pytest.raises(ValueError, match="either"):
        AcpHarness()
    with pytest.raises(ValueError, match="either"):
        AcpHarness(["agent"], agent=object())


def test_a_session_is_made_ahead_and_the_next_one_begun():
    async def go():
        async with Harness() as t:
            spare = t.h._spare
            assert spare is not None
            await spare
            task = await t.h.submit("hello")
            assert task == spare.result().session_id  # the one made ahead
            assert t.h._spare is not None and t.h._spare is not spare
            second = await t.h.submit("hello")
            assert second != task

    run(go())


def test_the_agent_says_who_it_is():
    async def go():
        async with Harness() as t:
            assert t.h.agent_info.title == "Fake Agent"

    run(go())
