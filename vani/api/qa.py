"""Compatibility import for the Vanilla RAG question-answering module."""

import importlib
import sys

_implementation = importlib.import_module("api.rag.vanilla.qa")
sys.modules[__name__] = _implementation
