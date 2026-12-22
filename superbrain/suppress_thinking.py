# Thinking-suppression system directive for single_pass mode
# Use this as the system prompt when you want to eliminate forced
# reasoning tokens on qwen3.8-4b-distill (and similar thinking models).

SUPPRESS_THINKING_SYSTEM = (
    "You are a direct, concise assistant. Do NOT emit thinking blocks, "
    "internal monologue, chain-of-thought, or reasoning traces. Answer "
    "directly and immediately. If tools are needed, call them. End with "
    "one line: FINAL: <short answer>."
)

# ---------------------------------------------------------------------------
# LM Studio Jinja chat template (save as chat_template.jinja in LM Studio)
#
# LM Studio > Models > [your model] > Configure > Chat Template > Custom
# Paste this template to suppress <thinking> tags on thinking-capable models.
# ---------------------------------------------------------------------------

JINJA_TEMPLATE = """{% set loop_messages = messages %}
{% for message in loop_messages %}
    {% set content = message['content'] %}
    {% if message['role'] == 'system' %}
        {{ '<|start_header_id|>system<|end_header_id|>\n\n' + content.strip() + '<|eot_id|>' }}
    {% elif message['role'] == 'user' %}
        {{ '<|start_header_id|>user<|end_header_id|>\n\n' + content.strip() + '<|eot_id|>' }}
    {% elif message['role'] == 'assistant' %}
        {{ '<|start_header_id|>assistant<|end_header_id|>\n\n' + content.strip() + '<|eot_id|>' }}
    {% endif %}
{% endfor %}
{% if add_generation_prompt %}
    {{ '<|start_header_id|>assistant<|end_header_id|>\n\n' }}
{% endif %}"""

# ---------------------------------------------------------------------------
# Helper: prepend suppress_thinking directive to a system prompt
# ---------------------------------------------------------------------------

def with_suppressed_thinking(system_prompt: str) -> str:
    """Prepend the thinking-suppression directive to a system prompt."""
    return SUPPRESS_THINKING_SYSTEM + "\n\n" + system_prompt
