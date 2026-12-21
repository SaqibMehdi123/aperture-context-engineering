"""Shared by the tests that run a real SDK against a mocked server."""

import importlib


def http_module(sdk):
    """The HTTP library `sdk` is built on: `httpx`, or `httpx2` since
    anthropic 2 and openai 3. An SDK can reject a client from the other one."""
    return importlib.import_module(sdk.DefaultHttpxClient.__mro__[1].__module__.split(".")[0])
