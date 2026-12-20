"""claude_agent_archive: large results in the Claude Agent SDK."""

import asyncio
import json

import pytest

from aperture_lite import SQLiteArchive, claude_agent_archive, estimate_tokens

LOG = "\n".join(f"row {i}: service nominal latency {i * 7 % 113}ms" for i in range(3000))
LOG = LOG.replace("row 1500:", "ERROR disk full on node-7\nrow 1500:")


def bash(stdout, **more):
    return {"stdout": stdout, "stderr": "", "interrupted": False, "isImage": False, **more}


def after(archive, result, name="Bash"):
    """What Claude gets: the replacement, or the result itself."""
    hook_input = {"hook_event_name": "PostToolUse", "session_id": "x", "tool_name": name,
                  "tool_input": {}, "tool_response": result, "tool_use_id": "t"}
    out = asyncio.run(archive.shorten(hook_input, "t", {"signal": None}))
    if not out:
        return result
    assert out["hookSpecificOutput"]["hookEventName"] == "PostToolUse"
    return out["hookSpecificOutput"]["updatedToolOutput"]


def search(archive, query):
    from aperture_lite import bind_tools
    return bind_tools(archive.curator)[1]("archive_search", {"query": query}, max_tokens=4000)


def test_a_large_result_is_shortened_and_can_be_found():
    archive = claude_agent_archive()
    out = after(archive, bash(LOG, returnCodeInterpretation=None))
    assert {**out, "stdout": ""} == bash("", returnCodeInterpretation=None)
    text = out["stdout"]
    assert 2500 < estimate_tokens(text) <= 4000
    assert text.startswith("row 0:") and text.endswith(LOG[-100:]) and "ERROR disk full" in text
    assert 'archive_search with the query "s00001"' in text and "row 1499:" not in text
    assert "row 1499:" in search(archive, "s00001 row 1499")
    assert archive.curator.archive.recall("default", "s00001")[0].content == LOG
    assert archive.shortened == 1
    assert archive.tokens_removed == estimate_tokens(LOG) - estimate_tokens(text)


@pytest.mark.parametrize("result", [
    bash("ok"), bash(LOG[:12_000]), "done", None, 3,
    {**bash(LOG), "isImage": True},
    [{"type": "image", "data": "A" * 90_000, "mimeType": "image/png"}],
    {"mode": "files_with_matches", "filenames": [f"src/module_{i}.py" for i in range(2000)], "numFiles": 2000},
])
def test_other_results_are_left_alone(result):
    archive = claude_agent_archive()
    before = json.dumps(result)
    assert after(archive, result) is result and json.dumps(result) == before
    assert len(archive.curator.archive) == 0


def test_mcp_results_keep_their_shape():
    archive = claude_agent_archive(max_result_tokens=2000)
    assert isinstance(after(archive, LOG, "mcp__db__query"), str)
    blocks = [{"type": "text", "text": "2 tables"}, {"type": "text", "text": LOG}, {"type": "text", "text": LOG[::-1]},
              {"type": "image", "data": "A" * 9000, "mimeType": "image/png"}]
    out = after(archive, blocks, "mcp__db__query")
    assert [list(b) for b in out] == [list(b) for b in blocks]
    assert out[0] == blocks[0] and out[3] == blocks[3]
    assert sum(estimate_tokens(b["text"]) for b in out[:3]) <= 2000
    assert len(archive.curator.archive) == 3


def test_results_of_the_search_itself_are_not_archived_again():
    archive = claude_agent_archive(max_result_tokens=500)
    assert after(archive, [{"type": "text", "text": LOG}], "mcp__aperture__archive_search")[0]["text"] == LOG


def test_a_failure_leaves_the_result_as_it_is(caplog):
    archive = claude_agent_archive()
    archive.curator.archive.put = None
    result = bash(LOG)
    assert after(archive, result) is result
    assert "not shortened" in caplog.text and "row" not in caplog.text


def test_a_resumed_conversation_keeps_its_ids(tmp_path):
    def opened():
        return claude_agent_archive(archive=SQLiteArchive(tmp_path / "a.db"), session_id="s1")

    first = opened()
    after(first, bash(LOG))
    first.curator.archive.close()
    second = opened()
    assert '"s00002"' in after(second, bash(LOG[::-1]))["stdout"]
    assert second.curator.archive.recall("s1", "s00001")[0].content == LOG
    second.curator.archive.close()
    with pytest.raises(ValueError, match="session_id"):
        claude_agent_archive(archive=SQLiteArchive(tmp_path / "b.db"))


def test_with_the_sdk():
    sdk = pytest.importorskip("claude_agent_sdk")
    archive = claude_agent_archive()
    options = sdk.ClaudeAgentOptions(hooks={"PostToolUse": [archive.hook()]}, mcp_servers={"aperture": archive.server()})
    (matcher,) = options.hooks["PostToolUse"]
    assert matcher.hooks == [archive.shorten]
    assert options.mcp_servers["aperture"]["type"] == "sdk"
