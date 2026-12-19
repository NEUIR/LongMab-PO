"""Version-safe helpers for optional vLLM execution."""

from __future__ import annotations

import dataclasses
import inspect
from typing import Any, Type

LEGACY_BEAM_KWARGS = frozenset(
    {"best_of", "use_beam_search", "length_penalty", "early_stopping"}
)


def build_sampling_params(sampling_params_cls: Type[Any], **kwargs: Any) -> Any:
    """Construct ``vllm.SamplingParams`` across vLLM v0.6.x and v1+ releases.

    Legacy beam-search arguments removed in vLLM >= 0.6.4 / v1+ are omitted
    automatically when not accepted by the installed ``SamplingParams``.
    """
    accepted_names = set()
    accepts_var_kw = False

    try:
        sig = inspect.signature(sampling_params_cls.__init__)
        for name, param in sig.parameters.items():
            if param.kind == inspect.Parameter.VAR_KEYWORD:
                accepts_var_kw = True
            elif name != "self":
                accepted_names.add(name)
    except (TypeError, ValueError):
        accepts_var_kw = True

    if dataclasses.is_dataclass(sampling_params_cls):
        for field in dataclasses.fields(sampling_params_cls):
            accepted_names.add(field.name)

    if accepts_var_kw:
        filtered = dict(kwargs)
    else:
        filtered = {
            k: v
            for k, v in kwargs.items()
            if k in accepted_names or k not in LEGACY_BEAM_KWARGS
        }
        filtered = {k: v for k, v in filtered.items() if k in accepted_names}

    try:
        return sampling_params_cls(**filtered)
    except TypeError:
        stripped = {k: v for k, v in filtered.items() if k not in LEGACY_BEAM_KWARGS}
        return sampling_params_cls(**stripped)
