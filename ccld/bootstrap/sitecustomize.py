"""Opt-in launcher entry point for training processes."""
import os

if (os.environ.get("CCLD_HANDOFF_PYTHON_ADAPTER") == "1" or
        os.environ.get("CCLD_HANDOFF_SHADOW_EVENTS") == "1" or
        os.environ.get("CCLD_HANDOFF_TRANSPARENT_WAITS") == "1"):
    from ccld.tools.transparent_handoff import install

    install()
