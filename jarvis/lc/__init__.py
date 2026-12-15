"""LangChain-compatible layer over the Jarvis core (FailoverLLM, ToolExecutor).

Kept import-free so that importing ``jarvis.lc.prompts`` does not pull in LangChain.
Import submodules directly: ``jarvis.lc.chat_model``, ``jarvis.lc.tools``, ``jarvis.lc.prompts``.
"""
