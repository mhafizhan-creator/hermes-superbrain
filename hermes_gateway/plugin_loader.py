"""Plugin loader for Hermes SuperBrain."""
from __future__ import annotations
import logging


logger = logging.getLogger(__name__)

def register_plugin(plugin_id, entry_point=None):
    if not plugin_id.strip(): return {"status": "error", "message": "empty_or_invalid"}
    service_entry = f"license_service:{plugin_id}" if entry_point is None else f"{entry_point}:{plugin_id}"
    return {"status": "ok", "service_entry": service_entry}

# Register license-service on module load so Hermes finds it at startup
register_plugin("hermes-superbrain-license-service")
