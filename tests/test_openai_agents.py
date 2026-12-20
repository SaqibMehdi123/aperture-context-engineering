"""openai_agents_filter: a call_model_input_filter for the OpenAI Agents SDK."""

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any

import pytest

from aperture_lite import openai_agents_filter, validate_messages
from aperture_lite.adapters import _msg_digest

FACT = "Vault KX-7741 belongs to Maria Lopez."


@dataclass
class ModelData:
    input: list
    instructions: str | None = None


@dataclass
class Agent:
    tools: list = field(default_factory=list)


@dataclass
class Call:
    model_data: ModelData
    agent: Any = field(default_factory=Agent)
    context: Any = None


def user(text):
    return {"role": "user", "content": text}


def step(i, text):
    return [{"type": "reasoning", "id": f"r{i}", "summary": []},
            {"type": "function_call", "call_id": f"c{i}", "name": "read", "arguments": f'{{"batch": {i}}}'},
            {"type": "function_call_output", "call_id": f"c{i}", "output": text}]


def history(n=60, first="Audit the vaults. Never restart prod-db."):
    items = [user(first), *step(999, FACT)]
    for i in range(n):
        items += step(i, f"batch {i}: " + "routine status nominal " * 40)
    return items


def test_the_model_sees_a_curated_history():
    curate, items = openai_agents_filter(token_budget=3000), history()
    items.append(user("Who owns vault KX-7741?"))
    before = json.dumps(items)
    call = Call(ModelData(items, "Be brief."))
    out = curate(call)
    assert out is not call.model_data and out.instructions == "Be brief."
    assert json.dumps(items) == before and call.model_data.input is items  # what the SDK stores
    text = json.dumps(out.input)
    assert "Never restart prod-db" in text and "Maria Lopez" in text
    assert validate_messages(out.input)["ok"]
    assert curate.last_report.savings_frac > 0.5 and not curate.last_report.over_budget


def test_unchanged_items_are_the_sdks_own_objects():
    """The SDK tells by identity which items were delivered."""
    items = history()
    out = openai_agents_filter(token_budget=3000)(Call(ModelData(items))).input
    ids = {id(i) for i in items}
    known = {_msg_digest(i) for i in items}
    kept = [o for o in out if _msg_digest(o) in known]
    assert len(kept) > 5 and all(id(o) in ids for o in kept)


def test_tools_and_instructions_are_counted():
    @dataclass
    class Tool:
        name: str
        description: str = "Reads one batch. " * 20
        params_json_schema: dict = field(default_factory=lambda: {"type": "object", "properties": {}})
        is_enabled: bool = True

    def tokens(agent, instructions=None, **options):
        curate = openai_agents_filter(token_budget=8000, **options)
        curate(Call(ModelData(history(2), instructions), agent))
        return curate.last_report.tool_tokens

    one = tokens(Agent([Tool("a")]))
    assert one > 50 and tokens(Agent()) == 0
    assert tokens(Agent([Tool("a"), Tool("b", is_enabled=False)])) == one
    assert tokens(Agent([Tool("a")]), "Follow the manual. " * 20) > one + 50
    assert tokens(Agent(), tools=[Tool("a")]) == one


def test_a_history_kept_by_openai_is_sent_as_it_is():
    """With conversation_id the SDK sends only the new items; a tool output
    then has no call beside it."""
    data = ModelData([{"type": "function_call_output", "call_id": "c1", "output": "row " * 9000}])
    curate = openai_agents_filter(token_budget=2000)
    assert curate(Call(data)) is data and curate.last_report is None
    assert curate(Call(ModelData([]))).input == []


def test_agents_used_as_tools_do_not_reset_the_main_history():
    """They inherit the run config, so their calls come in between."""
    curate, items = openai_agents_filter(token_budget=3000), history(0)
    for i in range(30):
        items += step(i, f"batch {i}: " + "routine status nominal " * 40)
        curate(Call(ModelData(list(items))))
        curate(Call(ModelData([user(f"Summarize part {i % 3}."), *step(1, "ok")])))
    main = curate.curators[_msg_digest(items[0])]
    assert main.replays == 1 and len(curate.curators) == 4


def test_old_histories_are_dropped_first():
    curate = openai_agents_filter(token_budget=3000, max_histories=2)
    for name in "abac":
        curate(Call(ModelData([user(name)])))
    assert list(curate.curators) == [_msg_digest(user("a")), _msg_digest(user("c"))]


def test_a_real_run(monkeypatch):
    """Runner, sessions, tools and the archive tool of the installed SDK."""
    agents = pytest.importorskip("agents")
    from agents.models.interface import Model
    from openai.types.responses import ResponseFunctionToolCall, ResponseOutputMessage, ResponseOutputText

    agents.set_tracing_disabled(True)
    sent = []

    class Scripted(Model):
        """Reads 30 batches, then searches the archive, then answers."""

        async def get_response(self, system_instructions, input, *args, **kwargs):
            sent.append(input)
            n = len(sent)
            if n <= 31:
                name, arguments = ("read", {"batch": n}) if n <= 30 else ("archive_search", {"query": "vault KX-7741 owner"})
                out = ResponseFunctionToolCall(type="function_call", call_id=f"c{n}", name=name, arguments=json.dumps(arguments))
            else:
                out = ResponseOutputMessage(id="m", type="message", role="assistant", status="completed", content=[
                    ResponseOutputText(type="output_text", text="done", annotations=[])])
            return agents.ModelResponse(output=[out], usage=agents.Usage(), response_id=None)

        def stream_response(self, *args, **kwargs):
            raise NotImplementedError

    @agents.function_tool
    def read(batch: int) -> str:
        """Read one batch."""
        return FACT if batch == 1 else f"batch {batch}: " + "routine status nominal " * 40

    curate = openai_agents_filter(token_budget=3000)
    agent = agents.Agent(name="Ops", instructions="Be careful.", model=Scripted(), tools=[read, curate.archive_tool()])

    async def run():
        session = agents.SQLiteSession("s")
        result = await agents.Runner.run(agent, "Audit the batches.", session=session, max_turns=50,
                                         run_config=agents.RunConfig(call_model_input_filter=curate))
        return result, await session.get_items()

    result, stored = asyncio.run(run())
    assert result.final_output == "done"
    assert "Maria Lopez" not in json.dumps(sent[30])
    assert "Maria Lopez" in json.dumps(sent[31])  # found by the archive tool
    assert all(validate_messages(s)["ok"] for s in sent)
    assert len(sent[-1]) < len(stored) == 64
    assert curate.last_report.tool_tokens > 200 and not curate.last_report.over_budget
