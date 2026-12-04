"""Minimal stand-in for ``tau_bench.envs.tool.Tool`` so the vendored tools import cleanly."""

from typing import Any, Dict


class Tool:
    @staticmethod
    def invoke(*args: Any, **kwargs: Any) -> str:  # pragma: no cover - overridden
        raise NotImplementedError

    @staticmethod
    def get_info() -> Dict[str, Any]:  # pragma: no cover - overridden
        raise NotImplementedError
