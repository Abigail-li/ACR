"""Prompt templates used by ACR's adaptation and refinement stages."""

from .generation import GENERATION_PROMPT_TEMPLATE
from .refinement import REFINEMENT_PROMPT_TEMPLATE

__all__ = ["GENERATION_PROMPT_TEMPLATE", "REFINEMENT_PROMPT_TEMPLATE"]
