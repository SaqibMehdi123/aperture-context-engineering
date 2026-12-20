"""A swapped or calibrated token counter is used everywhere."""

import asyncio
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from aperture_lite import (
    MessageCurator, calibrate_token_counter, claude_agent_archive, engine, reset_token_counter, set_token_counter)
from aperture_lite.integrations import ApertureHandle

LOG = "\n".join(f"row {i}: service nominal latency {i * 7 % 113}ms" for i in range(3000))


@pytest.fixture(autouse=True)
def reset():
    yield
    reset_token_counter()


def double():
    assert calibrate_token_counter([("abcd" * 100, 200)]) == 2.0


def test_recalls_are_counted_with_it():
    """Regression: integrations.py held on to the built-in counter."""
    handle = ApertureHandle(MessageCurator())
    handle._search({"query": "x"}, None)
    double()
    handle._search({"query": "x"}, None)
    assert handle.recalls[1]["tokens"] == 2 * handle.recalls[0]["tokens"]


@pytest.mark.parametrize("per_token", [1, 2, 3, 8, 16])
def test_text_is_cut_to_the_tokens_it_counts(per_token):
    """Regression: cuts were measured with the built-in counter, so a
    calibrated one got more than it asked for, or much less."""
    set_token_counter(lambda s: len(s) // per_token)
    short = engine._elided_text(LOG, 600, 300, keep_error_tokens=0)
    assert 890 <= engine.estimate_tokens(short) <= 900 + 80 // per_token
    out = asyncio.run(claude_agent_archive().shorten({"tool_name": "Bash", "tool_response": {"stdout": LOG * 3}}))
    assert 2900 < engine.estimate_tokens(out["hookSpecificOutput"]["updatedToolOutput"]["stdout"]) <= 4000


class FakeProviders:
    """The calls the recipes make, at one token per 3 characters plus a few
    per message."""

    def get_encoding(self, name):
        return SimpleNamespace(encode=lambda text, disallowed_special: [0] * (len(text) // 3))

    def Anthropic(self):
        return SimpleNamespace(messages=SimpleNamespace(count_tokens=lambda *, model, messages: SimpleNamespace(
            input_tokens=len(messages[0]["content"]) // 3 + 7)))

    def Client(self):
        return SimpleNamespace(models=SimpleNamespace(count_tokens=lambda *, model, contents: SimpleNamespace(
            total_tokens=len(contents) // 3 + 1)))


@pytest.mark.parametrize("provider", ["tiktoken", "anthropic", "google"])
def test_the_published_recipes_run(provider, tmp_path, monkeypatch, capsys):
    """The code in references/tuning.md, against fakes."""
    doc = Path(__file__).parents[1] / "references" / "tuning.md"
    section = doc.read_text(encoding="utf-8").split("## Calibrating token counts")[1].split("\n## ")[0]
    common, *recipes = re.findall(r"```python\n(.*?)```", section, re.DOTALL)
    (recipe,) = [r for r in recipes if re.search(rf"^(from|import) {provider}", r, re.MULTILINE)]
    fake = FakeProviders()
    monkeypatch.setitem(sys.modules, provider, SimpleNamespace(genai=fake) if provider == "google" else fake)
    with open(tmp_path / "session.jsonl", "w", encoding="utf-8") as f:
        for i in range(90):
            f.write(json.dumps({"role": "user", "content": f"message {i} " * (2 if i % 3 else 200)}) + "\n")
        f.write(json.dumps({"role": "assistant", "content": None}) + "\n")
    monkeypatch.chdir(tmp_path)
    exec(common + recipe, {})
    assert len(capsys.readouterr().out.splitlines()) == 10
    assert engine.estimate_tokens("word " * 3000) == pytest.approx(5000, rel=0.02)
