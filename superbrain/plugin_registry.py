# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
"""Plugin registry for FreeReasoningBrain third-party reasoning engine plugins.

Registers, discovers, and loads third-party reasoning engine plugins that
plug into Hermes' context-engine system. Each plugin declares its
capabilities, required Hermes version, and sandbox level; the registry
validates compatibility before loading.

Plugins live as directories with a ``plugin.yaml`` manifest and an
``__init__.py`` exporting ``register(ctx)`` (the Hermes plugin contract).

**Isolation note:** plugins are loaded in-process via ``importlib``. A loaded
plugin can do anything the host process can — sandbox levels (none/process/
container) are declarative only until out-of-process execution (container or
WASM) with signed manifests is implemented. Until then, limit the registry to
trusted local plugins you have reviewed; do not add remote install or discovery.

Usage:
    from superbrain.plugin_registry import PluginRegistry
    reg = PluginRegistry(registry_path="~/.superbrain/plugins")
    reg.discover()                      # scan for plugins
    reg.list_plugins()                  # see what's available
    reg.load("my-reasoning-plugin")     # load and register with Hermes
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger("superbrain.plugin_registry")

# ── constants ─────────────────────────────────────────────────────────────
MANIFEST_NAME = "plugin.yaml"
REGISTRY_VERSION = 1
SUPPORTED_HERMES_VERSION = "1.x"

# Sandbox levels: higher = more restrictive
SANDBOX_NONE = "none"        # full trust (not recommended for third-party)
SANDBOX_PROCESS = "process"  # subprocess isolation
SANDBOX_CONTAINER = "container"  # container isolation (recommended)


@dataclass
class PluginManifest:
    """Declared metadata for a reasoning engine plugin."""

    name: str
    version: str
    description: str
    hermes_version: str
    sandbox_level: str = SANDBOX_PROCESS
    entry_point: str = "__init__:register"
    external_dependencies: list[str] = field(default_factory=list)
    capabilities: list[str] = field(default_factory=list)
    author: str | None = None
    homepage: str | None = None
    license: str | None = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PluginManifest":
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class PluginRecord:
    """A registered plugin instance with its manifest and install state."""

    manifest: PluginManifest
    install_path: str
    status: str = "registered"  # registered | loaded | failed | disabled
    error: str | None = None
    loaded_at: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "manifest": self.manifest.to_dict(),
            "install_path": self.install_path,
            "status": self.status,
            "error": self.error,
            "loaded_at": self.loaded_at,
        }


class PluginRegistry:
    """Registry for third-party reasoning engine plugins.

    Scans a registry directory for plugin manifests, validates compatibility
    with the Hermes version, and loads them through Hermes' plugin context.
    """

    def __init__(self, registry_path: str | None = None) -> None:
        self.registry_path = os.path.abspath(
            registry_path or os.path.join(os.path.expanduser("~"), ".superbrain", "plugins")
        )
        os.makedirs(self.registry_path, exist_ok=True)
        self._plugins: dict[str, PluginRecord] = {}
        self._load_index()

    # ---------------------------------------------------------------- discovery

    def discover(self) -> list[str]:
        """Scan the registry directory for plugin manifests.

        Returns the list of newly discovered plugin names.
        """
        found: list[str] = []
        if not os.path.isdir(self.registry_path):
            return found

        for entry in sorted(os.listdir(self.registry_path)):
            plugin_dir = os.path.join(self.registry_path, entry)
            manifest_path = os.path.join(plugin_dir, MANIFEST_NAME)
            if not os.path.isfile(manifest_path):
                continue
            try:
                manifest = self._load_manifest(manifest_path)
            except Exception as exc:  # pragma: no cover - malformed manifest
                logger.warning("Skipping plugin %s: bad manifest (%s)", entry, exc)
                continue
            name = manifest.name or entry
            if name not in self._plugins:
                found.append(name)
            self._plugins[name] = PluginRecord(
                manifest=manifest,
                install_path=plugin_dir,
                status="registered",
            )
        self._save_index()
        return found

    def list_plugins(self) -> list[dict[str, Any]]:
        """Return all registered plugins as dicts."""
        return [r.to_dict() for r in self._plugins.values()]

    def get_plugin(self, name: str) -> PluginRecord | None:
        """Return a plugin record by name, or None."""
        return self._plugins.get(name)

    # ---------------------------------------------------------------- loading

    def load(self, name: str, hermes_ctx: Any = None) -> bool:
        """Load and register a plugin with Hermes.

        ``hermes_ctx`` is the Hermes PluginContext (from
        ``plugins.context_engine``). If None, the plugin is marked as
        loadable but not actually registered with Hermes.
        """
        record = self._plugins.get(name)
        if record is None:
            logger.error("Plugin not registered: %s", name)
            return False

        if record.status == "loaded":
            logger.warning("Plugin already loaded: %s", name)
            return True

        # Validate compatibility
        if not self._compatible(record.manifest):
            record.status = "failed"
            record.error = (
                f"Hermes version {record.manifest.hermes_version} not "
                f"compatible with {SUPPORTED_HERMES_VERSION}"
            )
            self._save_index()
            return False

        # Check external dependencies
        missing = self._check_dependencies(record.manifest.external_dependencies)
        if missing:
            record.status = "failed"
            record.error = f"Missing dependencies: {', '.join(missing)}"
            self._save_index()
            return False

        # Load the plugin module
        try:
            self._load_plugin_module(record)
        except Exception as exc:  # pragma: no cover - plugin load failure
            logger.exception("Failed to load plugin %s", name)
            record.status = "failed"
            record.error = str(exc)
            self._save_index()
            return False

        # Register with Hermes if a context is provided
        if hermes_ctx is not None:
            try:
                module = self._import_plugin_module(record)
                if hasattr(module, "register"):
                    module.register(hermes_ctx)
                record.status = "loaded"
                record.loaded_at = time.time()
                record.error = None
            except Exception as exc:  # pragma: no cover
                logger.exception("Failed to register plugin %s with Hermes", name)
                record.status = "failed"
                record.error = f"registration failed: {exc}"
                self._save_index()
                return False
        else:
            record.status = "loaded"
            record.loaded_at = time.time()
            record.error = None

        self._save_index()
        return True

    def unload(self, name: str) -> bool:
        """Unload a plugin (marks it as registered, not loaded)."""
        record = self._plugins.get(name)
        if record is None:
            return False
        record.status = "registered"
        record.loaded_at = None
        record.error = None
        self._save_index()
        return True

    def disable(self, name: str) -> bool:
        """Disable a plugin (keeps it registered but unloadable)."""
        record = self._plugins.get(name)
        if record is None:
            return False
        record.status = "disabled"
        record.loaded_at = None
        self._save_index()
        return True

    # ---------------------------------------------------------------- install / remove

    def install(self, plugin_source: str, name: str | None = None) -> str | None:
        """Copy a plugin directory into the registry and register it.

        Returns the plugin name on success, None on failure.
        """
        if not os.path.isdir(plugin_source):
            logger.error("Plugin source not found: %s", plugin_source)
            return None

        manifest_path = os.path.join(plugin_source, MANIFEST_NAME)
        if not os.path.isfile(manifest_path):
            logger.error("Plugin source missing %s: %s", MANIFEST_NAME, plugin_source)
            return None

        try:
            manifest = self._load_manifest(manifest_path)
        except Exception as exc:
            logger.error("Bad manifest in %s: %s", plugin_source, exc)
            return None

        plugin_name = name or manifest.name or os.path.basename(plugin_source)
        target_dir = os.path.join(self.registry_path, plugin_name)

        if os.path.exists(target_dir):
            logger.error("Plugin already installed: %s", plugin_name)
            return None

        shutil.copytree(plugin_source, target_dir)
        record = PluginRecord(
            manifest=manifest,
            install_path=target_dir,
            status="registered",
        )
        self._plugins[plugin_name] = record
        self._save_index()
        logger.info("Installed plugin %s at %s", plugin_name, target_dir)
        return plugin_name

    def remove(self, name: str) -> bool:
        """Remove a plugin from the registry and delete its directory."""
        record = self._plugins.get(name)
        if record is None:
            return False
        if record.status == "loaded":
            logger.error("Cannot remove loaded plugin: %s", name)
            return False
        try:
            shutil.rmtree(record.install_path, ignore_errors=True)
        except OSError as exc:
            logger.warning("Failed to delete plugin dir %s: %s", record.install_path, exc)
        del self._plugins[name]
        self._save_index()
        return True

    # ---------------------------------------------------------------- index persistence

    def _load_index(self) -> None:
        index_path = os.path.join(self.registry_path, "index.json")
        if not os.path.isfile(index_path):
            return
        try:
            with open(index_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            for name, rec in data.items():
                manifest = PluginManifest.from_dict(rec["manifest"])
                self._plugins[name] = PluginRecord(
                    manifest=manifest,
                    install_path=rec["install_path"],
                    status=rec.get("status", "registered"),
                    error=rec.get("error"),
                    loaded_at=rec.get("loaded_at"),
                )
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("Failed to load plugin index: %s", exc)

    def _save_index(self) -> None:
        index_path = os.path.join(self.registry_path, "index.json")
        data = {name: rec.to_dict() for name, rec in self._plugins.items()}
        try:
            with open(index_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
        except OSError as exc:
            logger.warning("Failed to save plugin index: %s", exc)

    # ---------------------------------------------------------------- helpers

    def _load_manifest(self, path: str) -> PluginManifest:
        try:
            import yaml  # type: ignore
        except ImportError:
            # Minimal YAML-free parse: read key: value lines
            data: dict[str, Any] = {}
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    if ":" in line:
                        key, _, val = line.partition(":")
                        data[key.strip()] = val.strip().strip('"')
            return PluginManifest(
                name=data.get("name", ""),
                version=data.get("version", "0.1.0"),
                description=data.get("description", ""),
                hermes_version=data.get("hermes_version", SUPPORTED_HERMES_VERSION),
                sandbox_level=data.get("sandbox_level", SANDBOX_PROCESS),
                entry_point=data.get("entry_point", "__init__:register"),
                external_dependencies=[d.strip() for d in data.get("external_dependencies", "").split(",") if d.strip()],
                capabilities=[c.strip() for c in data.get("capabilities", "").split(",") if c.strip()],
                author=data.get("author"),
                homepage=data.get("homepage"),
                license=data.get("license"),
            )
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        return PluginManifest(
            name=raw.get("name", ""),
            version=str(raw.get("version", "0.1.0")),
            description=raw.get("description", ""),
            hermes_version=str(raw.get("hermes_version", SUPPORTED_HERMES_VERSION)),
            sandbox_level=str(raw.get("sandbox_level", SANDBOX_PROCESS)),
            entry_point=str(raw.get("entry_point", "__init__:register")),
            external_dependencies=list(raw.get("external_dependencies") or []),
            capabilities=list(raw.get("capabilities") or []),
            author=raw.get("author"),
            homepage=raw.get("homepage"),
            license=raw.get("license"),
        )

    def _compatible(self, manifest: PluginManifest) -> bool:
        """Check if a plugin's required Hermes version is compatible."""
        required = manifest.hermes_version.strip()
        if required == SUPPORTED_HERMES_VERSION:
            return True
        if required.endswith(".x"):
            prefix = required[:-2]
            return SUPPORTED_HERMES_VERSION.startswith(prefix)
        return False

    def _check_dependencies(self, deps: list[str]) -> list[str]:
        """Return list of dependencies that cannot be imported."""
        missing: list[str] = []
        for dep in deps:
            try:
                __import__(dep)
            except ImportError:
                missing.append(dep)
        return missing

    def _load_plugin_module(self, record: PluginRecord) -> Any:
        """Import a plugin's __init__.py as a module."""
        import importlib.util

        plugin_dir = record.install_path
        init_path = os.path.join(plugin_dir, "__init__.py")
        if not os.path.isfile(init_path):
            raise ImportError(f"Plugin {record.manifest.name} missing __init__.py")

        spec = importlib.util.spec_from_file_location(
            f"superbrain_plugin_{record.manifest.name}", init_path
        )
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load plugin spec: {init_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def _import_plugin_module(self, record: PluginRecord) -> Any:
        """Import (cached) a plugin module."""
        import importlib

        mod_name = f"superbrain_plugin_{record.manifest.name}"
        if mod_name in sys.modules:
            return sys.modules[mod_name]
        return self._load_plugin_module(record)

    def plugin_stats(self) -> dict[str, Any]:
        """Return registry statistics."""
        total = len(self._plugins)
        loaded = sum(1 for r in self._plugins.values() if r.status == "loaded")
        failed = sum(1 for r in self._plugins.values() if r.status == "failed")
        disabled = sum(1 for r in self._plugins.values() if r.status == "disabled")
        return {
            "total": total,
            "loaded": loaded,
            "failed": failed,
            "disabled": disabled,
            "registered": total - loaded - failed - disabled,
            "registry_path": self.registry_path,
        }


__all__ = [
    "PluginManifest",
    "PluginRecord",
    "PluginRegistry",
    "SANDBOX_NONE",
    "SANDBOX_PROCESS",
    "SANDBOX_CONTAINER",
]
