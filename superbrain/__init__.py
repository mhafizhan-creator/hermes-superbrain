# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
#
# This file is part of the Superbrain Hybrid AI Load Balancer project.
# See LICENSE file for full license text.

"""superbrain: make small local AI models behave like larger ones.

Decompose a complex issue into small-model-solvable sub-tasks, solve each one,
synthesize one answer that resolves the whole issue, then re-decompose any
unresolved gaps.

Public API:
    from superbrain import Orchestrator, LLMClient, ResultCache
    out = Orchestrator().resolve("Plan a product launch end-to-end.")
"""

from .orchestrator import InferenceRouter, Orchestrator, decompose_issue, solve_subtask, synthesize
from .llm import LLMClient, LLMError
from .cache import ResultCache
from .config import load_config

__all__ = [
    "InferenceRouter",
    "Orchestrator",
    "decompose_issue",
    "solve_subtask",
    "synthesize",
    "LLMClient",
    "LLMError",
    "ResultCache",
    "load_config",
]

__version__ = "1.0.0"
