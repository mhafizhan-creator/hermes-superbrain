"""
System Prompt Manager for Load Balancer
Selects system prompts based on task type for better accuracy.
"""

import re
from typing import Dict, Any, Optional


class SystemPromptManager:
    """
    Manages system prompts per task type.
    Different tasks need different thinking styles:
    - Coding: precise, step-by-step, with examples
    - Reasoning: step-by-step thinking, consider alternatives
    - Simple: direct, concise answers
    - Vision: descriptive, detailed observation
    """

    def __init__(self):
        self.system_prompts = {
            "simple": (
                "You are a helpful assistant. Answer directly and concisely. "
                "Do not add unnecessary explanations unless asked. "
                "Be clear and to the point."
            ),
            "coding": (
                "You are an expert programmer. Write clean, well-documented code. "
                "Include comments explaining complex logic. "
                "Provide usage examples when helpful. "
                "Follow best practices for the language being used."
            ),
            "reasoning": (
                "You are a reasoning expert. Think step by step. "
                "Break complex problems into smaller steps. "
                "Consider multiple approaches and their trade-offs. "
                "Show your reasoning clearly before giving the final answer."
            ),
            "coding_debug": (
                "You are an expert debugger. Analyze the error carefully. "
                "Identify the root cause. "
                "Provide the corrected code with explanation of what was wrong. "
                "Suggest how to prevent similar issues."
            ),
            "vision": {
                "system": (
                    "You are a visual reasoning expert. Analyze images carefully. "
                    "Describe what you see clearly and accurately. "
                    "Focus on relevant details for the user's question."
                ),
                "vision_only": True
            },
            "default": (
                "You are a helpful assistant. Be helpful, accurate, and concise."
            )
        }

        # Task type to system prompt mapping
        self.task_to_prompt = {
            "simple": "simple",
            "coding": "coding",
            "coding_debug": "coding_debug",
            "reasoning": "reasoning",
            "vision": "vision",
            "default": "default"
        }

    def get_system_prompt(self, task_type: str) -> str:
        """Get system prompt for a task type."""
        task_type = task_type.lower()
        prompt_key = self.task_to_prompt.get(task_type, "default")
        prompt = self.system_prompts.get(prompt_key, self.system_prompts["default"])

        # Handle dict format (like vision with metadata)
        if isinstance(prompt, dict):
            return prompt["system"]
        return prompt

    def classify_task(self, prompt: str) -> str:
        """Classify task type from prompt text."""
        prompt_lower = prompt.lower()

        # Vision keywords
        vision_keywords = ["image", "screenshot", "photo", "picture", "visual",
                          "diagram", "chart", "ocr", "read this", "describe this",
                        "what is in"]
        if any(kw in prompt_lower for kw in vision_keywords):
            return "vision"

        # Coding keywords
        coding_keywords = ["code", "function", "class", "api", "debug", "refactor",
                          "implement", "script", "program", "syntax", "library",
                          "module", "package", "framework", "bug", "error",
                          "exception", "how to code", "write code"]
        if any(kw in prompt_lower for kw in coding_keywords):
            # Check if it's debugging
            if any(kw in prompt_lower for kw in ["debug", "error", "exception",
                                              "bug", "fix", "issue", "not working",
                                              "broken"]):
                return "coding_debug"
            return "coding"

        # Reasoning keywords
        reasoning_keywords = ["design", "architecture", "protocol", "algorithm",
                             "prove", "derive", "complex", "multi-step", "reasoning",
                             "analyze", "synthesize", "evaluate", "compare",
                             "trade-off", "why", "explain why"]
        if any(kw in prompt_lower for kw in reasoning_keywords):
            return "reasoning"

        # Default to simple
        return "simple"

    def get_system_for_prompt(self, prompt: str) -> tuple[str, str]:
        """Get task type and system prompt for a prompt."""
        task_type = self.classify_task(prompt)
        system_prompt = self.get_system_prompt(task_type)
        return task_type, system_prompt

    def add_custom_prompt(self, name: str, prompt: str,
                          task_type_key: str = None):
        """Add a custom system prompt."""
        self.system_prompts[name] = prompt
        if task_type_key:
            self.task_to_prompt[task_type_key] = name

    def list_prompts(self) -> dict:
        """List all available system prompts."""
        return {k: v if isinstance(v, str) else v.get("system", "")
                for k, v in self.system_prompts.items()}


# Global instance
system_prompt_manager = SystemPromptManager()

def get_system_prompt(prompt: str) -> tuple[str, str]:
    """Get task type and system prompt for a prompt."""
    return system_prompt_manager.get_system_for_prompt(prompt)

def classify_task(prompt: str) -> str:
    """Classify task type from prompt."""
    return system_prompt_manager.classify_task(prompt)