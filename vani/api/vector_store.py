"""Compatibility import for the Vanilla RAG vector-store module."""

import importlib
import sys

_implementation = importlib.import_module("api.rag.vanilla.vector_store")
sys.modules[__name__] = _implementation
