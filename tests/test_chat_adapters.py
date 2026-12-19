from types import SimpleNamespace as NS

from voice_addon.gemini import GeminiChat
from voice_addon.openai_chat import OpenAIChat, _Calls, chat_messages, chat_tools
from voice_addon.voice import ToolCall, ToolSpec

CALL = ToolCall("c1", "start_task", {"request": "look at the bills"})
HISTORY = [
    {"role": "user", "text": "look at my bills"},
    {"role": "assistant", "text": "", "calls": [CALL]},
    {"role": "tool", "call": CALL, "result": {"task": 1}},
    {"role": "user", "text": "[Task 1 finished]"},
]


def test_openai_messages():
    out = chat_messages("Be brief.", HISTORY)
    assert out[0] == {"role": "system", "content": "Be brief."}
    assert out[2] == {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "c1",
                "type": "function",
                "function": {"name": "start_task", "arguments": '{"request": "look at the bills"}'},
            }
        ],
    }
    assert out[3] == {"role": "tool", "tool_call_id": "c1", "content": '{"task": 1}'}
    assert out[4] == {"role": "user", "content": "[Task 1 finished]"}
    tool = chat_tools([ToolSpec("end_call", "End it.")])[0]
    assert tool["function"]["name"] == "end_call" and tool["type"] == "function"


def test_openai_tool_calls_are_put_together_from_pieces():
    calls = _Calls()

    def piece(index, id=None, name=None, arguments=None):
        function = NS(name=name, arguments=arguments)
        return NS(tool_calls=[NS(index=index, id=id, function=function)])

    calls.add(piece(0, id="a", name="start_", arguments='{"req'))
    calls.add(piece(0, name="task", arguments='uest": "x"}'))
    calls.add(piece(1, id="b", name="list_tasks", arguments=""))
    calls.add(NS(tool_calls=None))
    assert calls.done() == [
        ToolCall("a", "start_task", {"request": "x"}),
        ToolCall("b", "list_tasks", {}),
    ]


def test_openai_chat_keys(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "env")
    chat = OpenAIChat()
    assert chat.api_key == "env" and chat.model and chat.reasoning == "none"


def test_gemini_contents_pair_calls_and_results(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "env")
    chat = GeminiChat()
    chat._signatures["c1"] = b"sig"
    contents = chat.contents(HISTORY)
    assert [c.role for c in contents] == ["user", "model", "user"]
    call_part = contents[1].parts[0]
    assert call_part.function_call.name == "start_task" and call_part.thought_signature == b"sig"
    result, note = contents[2].parts
    assert result.function_response.id == "c1" and result.function_response.response == {"task": 1}
    assert note.text == "[Task 1 finished]"


def test_gemini_chunks_become_events(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "env")
    chat = GeminiChat()
    call = NS(id=None, name="start_task", args={"request": "x"})
    parts = [
        NS(thought=True, function_call=None, text="thinking..."),
        NS(thought=False, function_call=None, text="Sure."),
        NS(thought=False, function_call=call, text=None, thought_signature=b"s"),
    ]
    events = chat.events(NS(candidates=[NS(content=NS(parts=parts))]))
    assert events[0] == {"type": "text", "text": "Sure."}
    made = events[1]["call"]
    assert made.name == "start_task" and made.args == {"request": "x"} and made.id
    assert chat._signatures[made.id] == b"s"
    config = chat.config("Be brief.", [ToolSpec("end_call", "End it.")])
    assert config.system_instruction == "Be brief."
    assert config.tools[0].function_declarations[0].name == "end_call"
