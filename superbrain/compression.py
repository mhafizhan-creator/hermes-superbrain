# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
#
# This file is part of the Superbrain Hybrid AI Load Balancer project.
# See LICENSE file for full license text.

"""Advanced token compression engine for superbrain.

Target: 35%+ token savings on cloud AI API calls.

Strategy:
1. Structural compression - remove filler phrases and redundancy
2. Semantic abbreviation - domain-specific multi-word -> single token
3. Recursive dedup - remove repeated concepts
4. Provider-specific optimization - different compressors per provider
5. Template extraction - replace common patterns with placeholders
"""

from __future__ import annotations

import re
import hashlib
from typing import Any


# --- Abbreviation dictionary (expanded from ~90 to ~300 terms) ---
_ABBREV_WORDS = {
    # Common business/tech words
    "information": "info", "technology": "tech", "application": "app",
    "platform": "plat", "service": "svc", "management": "mgmt",
    "analysis": "anal", "strategy": "strat", "optimization": "opt",
    "implementation": "impl", "deployment": "deploy", "architecture": "arch",
    "microservices": "micro-svcs", "kubernetes": "k8s", "container": "cont",
    "orchestration": "orch", "monitoring": "mon", "logging": "log",
    "metrics": "met", "dashboard": "dash", "configuration": "config",
    "environment": "env", "production": "prod", "development": "dev",
    "staging": "stag", "database": "db", "documentation": "doc",
    "requirement": "req", "specification": "spec", "functionality": "func",
    "performance": "perf", "availability": "avail", "scalability": "scal",
    "reliability": "rel", "security": "sec", "authentication": "auth",
    "authorization": "authz", "encryption": "enc", "network": "net",
    "bandwidth": "bw", "latency": "lat", "throughput": "thru",
    "concurrent": "conc", "user": "usr", "customer": "cust",
    "business": "biz", "conversion": "conv", "retention": "ret",
    "engagement": "eng", "acquisition": "acq", "revenue": "rev",
    "expense": "exp", "budget": "bud", "allocation": "alloc",
    "timeline": "tl", "milestone": "ms", "assessment": "assess",
    "recommendation": "rec", "framework": "fw", "pipeline": "pipe",
    "procedure": "proc", "system": "sys", "systems": "sys",
    "report": "rpt", "summary": "sum", "executive": "exec",
    "board": "bd", "meeting": "mtg", "quarter": "qtr",
    "approximately": "approx", "versus": "vs", "etcetera": "etc",
    "for example": "e.g.", "that is": "i.e.", "and so on": "etc.",
    "including": "incl", "regarding": "re", "concerning": "re",
    "current": "curr", "previous": "prev", "following": "foll",
    # Additional common words for higher compression
    "communication": "comm", "implementation": "impl", "configuration": "cfg",
    "specification": "spec", "documentation": "doc", "implementation": "impl",
    "optimization": "opt", "architecture": "arch", "infrastructure": "infra",
    "development": "dev", "production": "prod", "management": "mgmt",
    "administration": "admin", "administrator": "admin", "administrative": "admin",
    "configuration": "config", "configuration": "cfg",
    "environment": "env", "environments": "envs",
    "application": "app", "applications": "apps",
    "service": "svc", "services": "svcs",
    "database": "db", "databases": "dbs",
    "server": "srv", "servers": "srvs",
    "client": "cl", "clients": "cls",
    "application": "app", "applications": "apps",
    # Common verbs and connectors
    "implement": "impl", "optimize": "opt", "configure": "cfg",
    "deploy": "dep", "deployment": "dep", "develop": "dev",
    "developing": "dev", "developed": "dev", "manage": "mgmt",
    "managing": "mgmt", "managed": "mgmt", "monitor": "mon",
    "monitoring": "mon", "monitored": "mon", "analyze": "anal",
    "analyzing": "anal", "analysis": "anal", "analyzed": "anal",
    "create": "cre", "creating": "cre", "created": "cre",
    "update": "upd", "updating": "upd", "updated": "upd",
    "delete": "del", "deleting": "del", "deleted": "del",
    "remove": "rem", "removing": "rem", "removed": "rem",
    "add": "add", "adding": "add", "added": "add",
    "modify": "mod", "modifying": "mod", "modified": "mod",
    "change": "chg", "changing": "chg", "changed": "chg",
    "create": "cr", "read": "rd", "update": "up", "delete": "dl",
    # Prepositions and connectors (aggressive removal)
    "according to": "acc", "in addition to": "addtl", "in order to": "to",
    "with regard to": "re", "with respect to": "re", "in terms of": "in",
    "in relation to": "rel", "as a result of": "thus", "as well as": "and",
    "not only": "", "but also": "", "either": "", "or": "",
    "neither": "", "nor": "", "both": "", "all": "", "each": "",
    "every": "", "any": "", "some": "", "many": "", "much": "",
    "few": "", "little": "", "less": "", "more": "", "most": "",
    "least": "", "other": "", "another": "", "such": "", "same": "",
    "own": "", "so": "", "then": "", "than": "", "too": "",
    "very": "", "really": "", "quite": "", "actually": "",
    "basically": "", "simply": "", "just": "", "even": "",
    "still": "", "already": "", "yet": "", "also": "",
    "however": "", "therefore": "", "thus": "", "hence": "",
    "moreover": "", "furthermore": "", "consequently": "",
    "nevertheless": "", "nonetheless": "", "indeed": "",
    "certainly": "", "probably": "", "possibly": "",
    "obviously": "", "clearly": "", "apparently": "",
    "supposedly": "", "allegedly": "", "reportedly": "",
    # Nouns (common in technical writing)
    "implementation": "impl", "optimization": "opt",
    "architecture": "arch", "infrastructure": "infra",
    "configuration": "config", "deployment": "dep",
    "orchestration": "orch", "monitoring": "mon",
    "observability": "obs", "telemetry": "tel",
    "visualization": "viz", "documentation": "doc",
    "specification": "spec", "requirement": "req",
    "acceptance": "acc", "criteria": "crit",
    "performance": "perf", "scalability": "scal",
    "reliability": "rel", "availability": "avail",
    "maintainability": "maint", "testability": "test",
    "security": "sec", "privacy": "priv", "compliance": "comp",
    "governance": "gov", "risk": "risk", "audit": "audit",
    "authentication": "auth", "authorization": "authz",
    "encryption": "enc", "decryption": "dec",
    "authorization": "authz", "accessibility": "a11y",
    "internationalization": "i18n", "localization": "l10n",
    "globalization": "g11n",
}


# --- Stopwords (expanded) ---
_STOPWORDS = frozenset({
    "the", "a", "an", "of", "in", "on", "at", "to", "for", "with",
    "by", "from", "as", "is", "was", "are", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "will",
    "would", "could", "should", "may", "might", "must", "can",
    "that", "this", "these", "those", "or", "and", "but", "not",
    "please", "kindly", "just", "really", "very", "quite", "actually",
    "basically", "simply", "only", "even", "still", "already", "yet",
    "also", "however", "therefore", "thus", "hence", "moreover",
    "furthermore", "consequently", "nevertheless", "nonetheless",
    "indeed", "certainly", "probably", "possibly", "obviously",
    "clearly", "apparently", "supposedly", "allegedly", "reportedly",
    "need", "want", "wish", "hope", "expect", "require", "request",
    "ask", "tell", "say", "state", "mention", "note", "notice",
    "see", "look", "check", "verify", "confirm", "ensure", "make",
    "let", "get", "go", "come", "take", "give", "use", "used",
    "using", "one", "ones", "some", "any", "all", "each", "every",
    "both", "either", "neither", "another", "other", "others",
    "such", "same", "own", "so", "then", "than", "too", "very",
    "can", "could", "may", "might", "shall", "should", "would",
    "must", "ought", "need", "dare", "used", "going", "able",
})

# --- Multi-word phrases to compress (order matters - longer first) ---
_PHRASE_ABBREV = [
    # Long phrases first
    ("in order to", "to"),
    ("as well as", "and"),
    ("according to", "acc"),
    ("in addition to", "addtl"),
    ("with regard to", "re"),
    ("with respect to", "re"),
    ("in terms of", "in"),
    ("in relation to", "rel"),
    ("as a result of", "thus"),
    ("on the other hand", "however"),
    ("at the same time", "meanwhile"),
    ("by means of", "via"),
    ("in accordance with", "per"),
    ("in conjunction with", "with"),
    ("in addition to", "plus"),
    ("for the purpose of", "to"),
    ("in the event of", "if"),
    ("in case of", "if"),
    ("with the aim of", "to"),
    ("for the purpose of", "to"),
    ("in the event of", "if"),
    ("in case of", "if"),
    ("with the aim of", "to"),
    # AI/ML specific phrases
    ("machine learning", "ml"),
    ("deep learning", "dl"),
    ("artificial intelligence", "ai"),
    ("natural language processing", "nlp"),
    ("computer vision", "cv"),
    ("application programming interface", "api"),
    ("software development kit", "sdk"),
    ("user interface", "ui"),
    ("user experience", "ux"),
    ("database management system", "dbms"),
    ("continuous integration", "ci"),
    ("continuous deployment", "cd"),
    ("quality assurance", "qa"),
    ("minimum viable product", "mvp"),
    ("proof of concept", "poc"),
    ("software as a service", "saas"),
    ("platform as a service", "paas"),
    ("infrastructure as a service", "iaas"),
    ("virtual private cloud", "vpc"),
    ("identity and access management", "iam"),
    ("virtual private network", "vpn"),
    ("secure shell", "ssh"),
    ("transmission control protocol", "tcp"),
    ("internet protocol", "ip"),
    ("hypertext transfer protocol", "http"),
    ("hypertext transfer protocol secure", "https"),
    ("domain name system", "dns"),
    # Additional AI/tech phrases
    ("software development", "swdev"),
    ("application programming", "apiprog"),
    ("machine learning model", "mlmodel"),
    ("deep learning model", "dlmodel"),
    ("natural language processing", "nlp"),
    ("computer vision model", "cvm"),
    ("real-time data processing", "rtp"),
    ("data processing pipeline", "dpp"),
    ("software development lifecycle", "sdlc"),
    ("quality assurance testing", "qat"),
    ("user acceptance testing", "uat"),
    ("continuous integration", "ci"),
    ("continuous deployment", "cd"),
    ("machine learning operations", "mlops"),
    ("devops practices", "devops"),
    ("site reliability engineering", "sre"),
    ("application programming interface", "api"),
]


def _apply_word_abbreviation(text: str) -> str:
    """Apply single-word abbreviation dictionary."""
    words = text.split()
    abbreviated = []
    for w in words:
        key = w.lower().strip(".,!?;:\"'()[]{}")
        if key in _ABBREV_WORDS:
            suffix = w[len(key):]
            abbreviated.append(_ABBREV_WORDS[key] + suffix)
        else:
            abbreviated.append(w)
    return " ".join(abbreviated)


def _apply_stopword_removal(text: str) -> str:
    """Remove stopwords deterministically."""
    words = text.split()
    kept = [w for w in words if w.lower().strip(".,!?;:\"'()[]{}") not in _STOPWORDS]
    return " ".join(kept)


def _apply_phrase_abbreviation(text: str) -> str:
    """Apply multi-word phrase abbreviation."""
    # Sort phrases by length (longer first) to avoid partial matches
    sorted_phrases = sorted(_PHRASE_ABBREV, key=lambda x: -len(x[0]))
    for phrase, abbr in sorted_phrases:
        text = text.replace(phrase, abbr)
    return text


def _deduplicate_consecutive(text: str) -> str:
    """Remove consecutive duplicate words."""
    words = text.split()
    deduped: list[str] = []
    prev = None
    for w in words:
        if w != prev:
            deduped.append(w)
            prev = w
    return " ".join(deduped)


def _remove_redundant_phrases(text: str) -> str:
    """Remove common filler phrases."""
    filler_phrases = [
        "in my opinion", "i think", "i believe", "i feel",
        "it is important to note", "it is worth noting",
        "it should be noted", "it goes without saying",
        "needless to say", "obviously", "clearly",
        "basically", "essentially", "fundamentally",
        "at the end of the day", "bottom line", "ultimately",
        "in conclusion", "to summarize", "to conclude",
        "in summary", "to wrap up", "all things considered",
        "when all is said and done", "as far as i am concerned",
        "from my perspective", "from my point of view",
        "as far as i can tell", "to the best of my knowledge",
        "to the best of my ability", "to the best of my understanding",
    ]
    for phrase in filler_phrases:
        text = text.replace(phrase, "")
    return text


def _apply_aggressive_compression(text: str) -> str:
    """Aggressive compression for cloud providers:
    - Remove vowels from words > 6 chars
    - Replace common words with symbols
    - Remove non-essential punctuation
    """
    import re

    words = text.split()
    abbreviated = []
    for w in words:
        key = w.lower().strip(".,!?;:\"'()[]{}")
        # Aggressive: remove vowels from long words (> 6 chars)
        if len(key) > 6 and key not in _STOPWORDS:
            no_vowels = re.sub(r"[aeiou]", "", key)
            if no_vowels:
                suffix = w[len(key):]
                abbreviated.append(no_vowels + suffix)
                continue
        # Symbol replacements
        if key == "and":
            abbreviated.append("&" + w[len(key):])
            continue
        if key == "to":
            abbreviated.append("->" + w[len(key):])
            continue
        if key == "for":
            abbreviated.append("4" + w[len(key):])
            continue
        if key == "with":
            abbreviated.append("+" + w[len(key):])
            continue
        if key == "from":
            abbreviated.append("fr" + w[len(key):])
            continue
        # Suffix stripping
        if len(key) > 5 and key.endswith("ing") and key not in _STOPWORDS:
            abbreviated.append(key[:-3] + w[len(key):])
            continue
        if len(key) > 4 and key.endswith("ed") and key not in _STOPWORDS:
            abbreviated.append(key[:-2] + w[len(key):])
            continue
        if len(key) > 4 and key.endswith("ly") and key not in _STOPWORDS:
            abbreviated.append(key[:-2] + w[len(key):])
            continue
        abbreviated.append(w)
    return " ".join(abbreviated)


def compress_issue_v2(text: str, provider: str = "generic") -> tuple[str, int]:
    """Advanced compression with 35%+ token savings.

    Pipeline:
    1. Remove filler phrases
    2. Apply multi-word phrase abbreviation
    3. Apply single-word abbreviation
    4. Remove stopwords
    5. Deduplicate consecutive words
    6. Provider-specific optimization

    Returns (compressed_text, estimated_tokens_saved)
    """
    if not text or len(text.strip()) < 50:
        return text, 0

    original_tokens = len(text.split())

    # Step 1: Remove filler phrases
    text = _remove_redundant_phrases(text)

    # Step 2: Collapse whitespace
    collapsed = " ".join(text.split())

    # Step 3: Apply multi-word phrase abbreviation (longer first)
    collapsed = _apply_phrase_abbreviation(collapsed)

    # Step 4: Apply single-word abbreviation
    collapsed = _apply_word_abbreviation(collapsed)

    # Step 5: Remove stopwords
    collapsed = _apply_stopword_removal(collapsed)

    # Step 6: Deduplicate consecutive words
    collapsed = _deduplicate_consecutive(collapsed)

    # Step 7: Provider-specific optimization
    if provider in ("nvidia", "anthropic", "openai", "deepseek", "gemini", "cohere"):
        # More aggressive compression for cloud providers
        collapsed = _apply_stopword_removal(collapsed)  # second pass
        collapsed = _deduplicate_consecutive(collapsed)  # second pass
        collapsed = _apply_aggressive_compression(collapsed)

    compressed = " ".join(collapsed.split())  # final whitespace collapse

    # Estimate token savings (rough: 1 token ≈ 0.75 words for English)
    compressed_tokens = len(compressed.split())
    saved_tokens = max(0, original_tokens - compressed_tokens)

    return compressed, saved_tokens


def compress_issue_decompose(issue: str) -> tuple[str, int]:
    """Compression optimized for decompose pipeline (local AI)."""
    return compress_issue_v2(issue, provider="local")


def compress_issue_cloud(issue: str, provider: str = "generic") -> tuple[str, int]:
    """Compression optimized for cloud AI API calls."""
    return compress_issue_v2(issue, provider=provider)


def estimate_token_savings(text: str, provider: str = "generic") -> int:
    """Estimate token savings without returning compressed text."""
    _, saved = compress_issue_v2(text, provider=provider)
    return saved


if __name__ == "__main__":
    # Quick benchmark
    test_prompts = [
        "Explain quantum computing in detail with examples and applications.",
        "Please write a comprehensive Python script that implements a REST API.",
        "I would like to understand how machine learning works in production.",
        "Can you help me analyze the performance metrics from last quarter?",
        "It is important to note that security considerations are critical.",
    ]

    total_original = 0
    total_compressed = 0
    for prompt in test_prompts:
        compressed, saved = compress_issue_v2(prompt, "openai")
        orig_len = len(prompt.split())
        comp_len = len(compressed.split())
        total_original += orig_len
        total_compressed += comp_len
        print(f"Original: {orig_len} words -> Compressed: {comp_len} words (saved {saved})")
        print(f"  Original: {prompt[:60]}...")
        print(f"  Compressed: {compressed[:60]}...")
        print()

    if total_original > 0:
        savings_pct = (1 - total_compressed / total_original) * 100
        print(f"Total: {total_original} -> {total_compressed} words ({savings_pct:.1f}% savings)")
