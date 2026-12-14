"""Load Balancer Context Engine - Parallel dual-execution with weighted result combination.

Architecture:
- Cloud/Local split: 65% cloud, 35% local (configurable)
- Both models fire in PARALLEL (wall-clock = max(local, cloud), not sum)
- Results combined via vote/concatenate/pick_best/weighted strategies
- Circuit breaker + retry + health checks preserved from v1
- Metrics pushed to metrics server for real-time dashboard
"""

import os
import json
import time
import random
import requests
import threading
from typing import Dict, Any, Optional, List, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
from agent.context_engine import ContextEngine

# Semantic cache for load balancer
try:
    from plugins.load_balancer.semantic_cache import get_cached_response, cache_response, get_cache_stats
    HAS_SEMANTIC_CACHE = True
except ImportError:
    HAS_SEMANTIC_CACHE = False


class LoadBalancerEngine(ContextEngine):
    """Parallel local + cloud routing with weighted result combination."""

    name = "load_balancer"

    # Model endpoints
    LOCAL_ENDPOINT = "http://127.0.0.1:1234/v1/chat/completions"
    LOCAL_MODEL = "gem4q4"
    SUPERBRAIN_ENDPOINT = "http://127.0.0.1:8765/v1/chat/completions"

    # Metrics server for real-time dashboard
    METRICS_SERVER = "http://127.0.0.1:8766"

    # Cloud model mappings: (model, provider) - all NVIDIA since we have NVIDIA API key
    CLOUD_MODELS = {
        "vision": ("nvidia/nemotron-3.5-super-vl-120b-a12b", "nvidia"),
        "reasoning": ("nvidia/nemotron-3-ultra-550b-a55b", "nvidia"),
        "smart": ("nvidia/nemotron-3-ultra-550b-a55b", "nvidia"),
        "coding": ("nvidia/nemotron-3-ultra-550b-a55b", "nvidia"),
    }

    # Default split: 10% cloud, 90% local (more aggressive local-first)
    DEFAULT_CLOUD_PERCENT = 10
    DEFAULT_LOCAL_PERCENT = 90

    # Cost per 1K tokens (local = free)
    COST_PER_1K_TOKENS = {
        "local": 0.0,
        "cloud": 0.002,
    }

    # Circuit breaker settings
    CIRCUIT_BREAKER_THRESHOLD = 3
    CIRCUIT_BREAKER_COOLDOWN = 60

    # Retry settings
    MAX_RETRIES = 2
    RETRY_BACKOFF = 2

    # Rate limiter for cloud (40 RPM for NVIDIA)
    CLOUD_RATE_LIMIT_RPM = 40
    _rate_limit_tokens: float = 40.0
    _rate_limit_last_refill: float = 0.0
    _rate_limit_lock = None

    # 429 handling
    RATE_LIMIT_MAX_RETRIES = 5
    RATE_LIMIT_BASE_BACKOFF = 2.0
    RATE_LIMIT_MAX_BACKOFF = 60.0

    # Metrics push interval (seconds)
    METRICS_PUSH_INTERVAL = 2.0  # Push every 2 seconds
    _last_metrics_push: float = 0.0

    # Classification keyword weights
    CLASSIFICATION_KEYWORDS = {
        "vision": {
            "keywords": ["image", "screenshot", "photo", "picture", "visual", "diagram",
                        "chart", "ocr", "read this", "describe this", "what is in"],
            "weight": 1.0,
        },
        "reasoning": {
            "keywords": ["design", "architecture", "protocol", "algorithm", "prove",
                        "derive", "complex", "multi-step", "reasoning", "analyze",
                        "synthesize", "evaluate", "compare", "trade-off"],
            "weight": 1.0,
        },
        "coding": {
            "keywords": ["code", "function", "class", "api", "debug", "refactor",
                        "implement", "script", "program", "syntax", "library", "module",
                        "package", "framework", "bug", "error", "exception"],
            "weight": 1.0,
        },
    }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._superbrain_token = None
        self.threshold_percent = 0.99
        self.emit_automatic_compaction_status = False
        self._cloud_model = None
        self._cloud_provider = None
        self._cloud_base_url = None
        # Routing stats
        self._stats = {
            "local": {"calls": 0, "failures": 0, "total_latency": 0.0,
                      "total_tokens": 0, "total_cost": 0.0},
            "cloud": {"calls": 0, "failures": 0, "total_latency": 0.0,
                      "total_tokens": 0, "total_cost": 0.0},
            "combined": {"calls": 0, "failures": 0, "total_latency": 0.0,
                         "total_tokens": 0, "total_cost": 0.0},
        }
        # Circuit breaker state
        self._cb_failures = 0
        self._cb_blocked_until = 0.0
        # Health check cache
        self._health_cache = {"local": None, "cloud": None}
        self._health_ttl = 30

        # Rate limiter for cloud (token bucket)
        self._rate_limit_tokens = self.CLOUD_RATE_LIMIT_RPM
        self._rate_limit_last_refill = time.monotonic()
        self._rate_limit_lock = threading.Lock()

    # ===== Required Abstract Methods (no-op implementations) =====

    def update_from_response(self, usage: Dict[str, Any]) -> None:
        self.last_prompt_tokens = usage.get("prompt_tokens", 0)
        self.last_completion_tokens = usage.get("completion_tokens", 0)
        self.last_total_tokens = usage.get("total_tokens", 0)

    def should_compress(self, prompt_tokens: Optional[int] = None) -> bool:
        return False

    def compress(
        self,
        messages: List[Dict[str, Any]],
        current_tokens: Optional[int] = None,
        focus_topic: Optional[str] = None,
        force: bool = False,
        memory_context: str = "",
    ) -> List[Dict[str, Any]]:
        return messages

    def update_model(self, model: str = None, context_length: int = None,
                     base_url: str = None, api_key: str = None,
                     provider: str = None, api_mode: str = None) -> None:
        if model and provider and provider != "lmstudio":
            self._cloud_model = model
            self._cloud_provider = provider
            self._cloud_base_url = base_url

    # ===== Tool Exposure =====

    def get_tool_schemas(self):
        return [{
            "name": "route_request",
            "description": "Route a prompt via parallel local + cloud execution with weighted result combination (65% cloud / 35% local default)",
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {
                        "type": "string",
                        "description": "The prompt to send to the model"
                    },
                    "task_type": {
                        "type": "string",
                        "enum": ["auto", "simple", "reasoning", "vision", "coding", "batch"],
                        "description": "Task type for routing hints. 'auto' selects based on prompt analysis.",
                        "default": "auto"
                    },
                    "split": {
                        "type": "string",
                        "enum": ["cloud_65_local_35", "cloud_50_local_50", "cloud_80_local_20", "local_only", "cloud_only"],
                        "description": "Routing split ratio. Default: cloud_65_local_35",
                        "default": "cloud_65_local_35"
                    },
                    "combine_strategy": {
                        "type": "string",
                        "enum": ["vote", "concatenate", "pick_best", "weighted"],
                        "description": "How to merge local + cloud results. Default: vote",
                        "default": "vote"
                    },
                    "parallel": {
                        "type": "boolean",
                        "description": "Run local + cloud simultaneously (wall-clock = max, not sum)",
                        "default": True
                    },
                    "temperature": {
                        "type": "number",
                        "description": "Sampling temperature",
                        "default": 0.3
                    },
                    "max_tokens": {
                        "type": "integer",
                        "description": "Max tokens in response",
                        "default": 4096
                    }
                },
                "required": ["prompt"]
            }
        }]

    def handle_tool_call(self, name: str, args: Dict[str, Any], **kwargs) -> str:
        if name != "route_request":
            return json.dumps({"error": f"Unknown tool: {name}"})

        try:
            prompt = args["prompt"]
            
            # Check semantic cache first
            if HAS_SEMANTIC_CACHE:
                cached = get_cached_response(prompt)
                if cached:
                    return json.dumps({
                        "source": "cache",
                        "model": cached.get("model_used", "unknown"),
                        "content": cached.get("response", ""),
                        "cached": True,
                        "similarity": "semantic"
                    })

            task_type = args.get("task_type", "auto")
            split = args.get("split", "cloud_65_local_35")
            combine_strategy = args.get("combine_strategy", "vote")
            parallel = args.get("parallel", True)
            temperature = args.get("temperature", 0.3)
            max_tokens = args.get("max_tokens", 4096)

            cloud_pct, local_pct = self._parse_split(split)

            # Auto-detect task type
            if task_type == "auto":
                task_type = self._classify_task(prompt)

            # Decide route(s): 'local', 'cloud', or 'both'
            route = self._select_route(task_type, cloud_pct, local_pct,
                                       require_consensus=args.get("require_consensus", False))

            # Vision always cloud (local is text-only)
            if task_type == "vision":
                if not self._circuit_open() and self._is_healthy("cloud"):
                    return self._call_cloud(prompt, self.CLOUD_MODELS["vision"],
                                            temperature, max_tokens)
                return self._call_local(prompt, temperature, max_tokens)

            # Execute based on route decision
            if route == "cloud":
                if self._circuit_open() or not self._is_healthy("cloud"):
                    # Cloud unavailable -> fall back to local
                    return self._call_local(prompt, temperature, max_tokens)
                cloud_model = self._get_cloud_model_for_task(task_type)
                result = self._call_cloud(prompt, cloud_model, temperature, max_tokens)
                # Cache the response
                if HAS_SEMANTIC_CACHE:
                    try:
                        result_data = json.loads(result)
                        if "content" in result_data:
                            cache_response(prompt, result_data["content"], 
                                         result_data.get("model", "cloud"))
                    except:
                        pass
                return result

            elif route == "local":
                result = self._call_local(prompt, temperature, max_tokens)
                # Cache the response
                if HAS_SEMANTIC_CACHE:
                    try:
                        result_data = json.loads(result)
                        if "content" in result_data:
                            cache_response(prompt, result_data["content"],
                                         result_data.get("model", "local"))
                    except:
                        pass
                return result

            else:  # route == "both" (consensus)
                start = time.monotonic()
                results = {}
                future_to_route = {}
                cloud_healthy = self._is_healthy("cloud") and not self._circuit_open()
                local_healthy = self._is_healthy("local")
                with ThreadPoolExecutor(max_workers=2) as executor:
                    if cloud_healthy:
                        cloud_model = self._get_cloud_model_for_task(task_type)
                        future = executor.submit(self._call_cloud, prompt, cloud_model,
                                                 temperature, max_tokens)
                        future_to_route[future] = "cloud"
                    if local_healthy:
                        future = executor.submit(self._call_local, prompt, temperature,
                                                 max_tokens)
                        future_to_route[future] = "local"
                for future in as_completed(future_to_route):
                    route_name = future_to_route[future]
                    try:
                        results[route_name] = json.loads(future.result())
                    except Exception:
                        results[route_name] = {"error": "parallel execution failed",
                                               "source": route_name}
                combined = self._combine_results(results, combine_strategy, cloud_pct, local_pct)
                combined["execution_mode"] = "parallel"
                combined["wall_clock_ms"] = round((time.monotonic() - start) * 1000, 2)
                combined["split"] = f"cloud_{cloud_pct}_local_{local_pct}"
                self._record_stats("combined", time.monotonic() - start, 0, True)
                # Cache the combined response
                if HAS_SEMANTIC_CACHE:
                    try:
                        cache_response(prompt, combined.get("content", ""), 
                                     combined.get("source", "combined"))
                    except:
                        pass
                return json.dumps(combined)

        except Exception as e:
            return json.dumps({"error": f"Routing failed: {str(e)}"})

    # ===== Split parsing =====

    def _select_route(self, task_type: str, cloud_pct: int, local_pct: int,
                      require_consensus: bool) -> str:
        """Decide which route(s) to call based on split ratio.

        Returns 'local', 'cloud', or 'both'.
        """
        # Vision is text-only on local -> always cloud
        if task_type == "vision":
            return "cloud" if cloud_pct > 0 else "local"

        # Consensus always runs both
        if require_consensus:
            return "both"

        # Probabilistic split
        r = random.random() * 100
        if r < cloud_pct:
            return "cloud"
        elif r < cloud_pct + local_pct:
            return "local"
        # Fallback: cloud if available, else local
        return "cloud" if cloud_pct > 0 else "local"

    # ===== Classification =====

    def _classify_task(self, prompt: str) -> str:
        prompt_lower = prompt.lower()
        scores = {}

        for task_type, cfg in self.CLASSIFICATION_KEYWORDS.items():
            score = 0
            for kw in cfg["keywords"]:
                if kw in prompt_lower:
                    score += cfg["weight"]
            scores[task_type] = score

        if len(prompt) > 500:
            scores["reasoning"] = scores.get("reasoning", 0) + 0.5
        if len(prompt) > 1000:
            scores["coding"] = scores.get("coding", 0) + 0.5

        if scores:
            best = max(scores, key=scores.get)
            if scores[best] > 0:
                return best
        return "simple"

    # ===== Parallel execution =====

    def _execute_parallel(self, prompt: str, task_type: str, cloud_pct: int,
                          local_pct: int, combine_strategy: str,
                          temperature: float, max_tokens: int) -> str:
        """Fire local + cloud simultaneously. Wall-clock = max(latencies)."""
        start = time.monotonic()

        # Decide which routes to call based on split + health + circuit breaker
        cloud_healthy = self._is_healthy("cloud") and not self._circuit_open()
        local_healthy = self._is_healthy("local")

        routes_to_call = []
        if cloud_pct > 0 and cloud_healthy:
            routes_to_call.append(("cloud", cloud_pct))
        if local_pct > 0 and local_healthy:
            routes_to_call.append(("local", local_pct))

        if not routes_to_call:
            return json.dumps({"error": "No healthy routes available"})

        # If only one route healthy, call just that one
        if len(routes_to_call) == 1:
            route_name, _ = routes_to_call[0]
            if route_name == "cloud":
                result = self._call_cloud(prompt, self._get_cloud_model_for_task(task_type), temperature, max_tokens)
                self._record_stats("combined", time.monotonic() - start, 0, True)
                return result
            else:
                result = self._call_local(prompt, temperature, max_tokens)
                self._record_stats("combined", time.monotonic() - start, 0, True)
                return result

        # Fire both in parallel
        results = {}
        future_to_route = {}
        with ThreadPoolExecutor(max_workers=2) as executor:
            if ("cloud", cloud_pct) in routes_to_call:
                cloud_model = self._get_cloud_model_for_task(task_type)
                future = executor.submit(self._call_cloud, prompt, cloud_model, temperature, max_tokens)
                future_to_route[future] = "cloud"
            if ("local", local_pct) in routes_to_call:
                future = executor.submit(self._call_local, prompt, temperature, max_tokens)
                future_to_route[future] = "local"

            for future in as_completed(future_to_route):
                route_name = future_to_route[future]
                try:
                    results[route_name] = json.loads(future.result())
                except Exception:
                    results[route_name] = {"error": "parallel execution failed", "source": route_name}

        # Combine results
        combined = self._combine_results(results, combine_strategy, cloud_pct, local_pct)
        combined["execution_mode"] = "parallel"
        combined["wall_clock_ms"] = round((time.monotonic() - start) * 1000, 2)
        combined["split"] = f"cloud_{cloud_pct}_local_{local_pct}"

        self._record_stats("combined", time.monotonic() - start, 0, True)
        return json.dumps(combined)

    def _execute_sequential(self, prompt: str, task_type: str, cloud_pct: int,
                            local_pct: int, combine_strategy: str,
                            temperature: float, max_tokens: int) -> str:
        """Local first, then cloud, then combine."""
        start = time.monotonic()
        results = {}

        # Local first (cheaper, faster for simple tasks)
        if local_pct > 0 and self._is_healthy("local"):
            results["local"] = json.loads(self._call_local(prompt, temperature, max_tokens))

        # Cloud second
        if cloud_pct > 0 and not self._circuit_open() and self._is_healthy("cloud"):
            cloud_model = self._get_cloud_model_for_task(task_type)
            results["cloud"] = json.loads(self._call_cloud(prompt, cloud_model, temperature, max_tokens))

        combined = self._combine_results(results, combine_strategy, cloud_pct, local_pct)
        combined["execution_mode"] = "sequential"
        combined["wall_clock_ms"] = round((time.monotonic() - start) * 1000, 2)
        combined["split"] = f"cloud_{cloud_pct}_local_{local_pct}"

        self._record_stats("combined", time.monotonic() - start, 0, True)
        return json.dumps(combined)

    def _get_cloud_model_for_task(self, task_type: str) -> Tuple[str, str]:
        """Get the cloud model/provider for a given task type."""
        if task_type == "vision":
            return self.CLOUD_MODELS["vision"]
        elif task_type == "reasoning":
            return self.CLOUD_MODELS["reasoning"]
        elif task_type == "coding":
            return self.CLOUD_MODELS["coding"]
        else:
            return self.CLOUD_MODELS["smart"]

    # ===== Result combination =====

    def _combine_results(self, results: Dict[str, Any], strategy: str,
                         cloud_pct: int, local_pct: int) -> Dict[str, Any]:
        """Merge local + cloud results into a single answer.

        Strategies:
        - vote: if both agree, return consensus; else return cloud as tiebreaker (weighted 65%)
        - concatenate: join both responses with source labels
        - pick_best: choose the longer/more detailed response
        - weighted: score both responses, weight cloud 65% / local 35%
        """
        local_res = results.get("local", {})
        cloud_res = results.get("cloud", {})

        local_content = local_res.get("content", "") if isinstance(local_res, dict) else ""
        cloud_content = cloud_res.get("content", "") if isinstance(cloud_res, dict) else ""

        local_error = "error" in local_res if isinstance(local_res, dict) else True
        cloud_error = "error" in cloud_res if isinstance(cloud_res, dict) else True

        # If one failed, return the other
        if local_error and cloud_error:
            return {"error": "Both local and cloud routes failed", "results": results}
        if local_error:
            return {"source": "cloud_only", **cloud_res, "combine_strategy": strategy}
        if cloud_error:
            return {"source": "local_only", **local_res, "combine_strategy": strategy}

        # Both succeeded — combine
        if strategy == "vote":
            if local_content.strip() == cloud_content.strip():
                return {
                    "consensus": True,
                    "source": "both_agree",
                    "content": local_content,
                    "local_model": local_res.get("model"),
                    "cloud_model": cloud_res.get("model"),
                    "combine_strategy": "vote",
                }
            # Disagree — cloud wins with 65% weight
            return {
                "consensus": False,
                "source": "cloud_tiebreaker",
                "content": cloud_content,
                "local": {"model": local_res.get("model"), "content": local_content,
                          "latency_ms": local_res.get("latency_ms")},
                "cloud": {"model": cloud_res.get("model"), "content": cloud_content,
                          "latency_ms": cloud_res.get("latency_ms"),
                          "estimated_cost": cloud_res.get("estimated_cost")},
                "combine_strategy": "vote",
                "recommendation": "cloud",
            }

        elif strategy == "concatenate":
            combined_content = (
                f"[LOCAL ({local_res.get('model', 'qwen3.5-9b')})]\n{local_content}\n\n"
                f"[CLOUD ({cloud_res.get('model', 'unknown')})]\n{cloud_content}"
            )
            return {
                "consensus": local_content.strip() == cloud_content.strip(),
                "source": "concatenated",
                "content": combined_content,
                "local": {"model": local_res.get("model"), "latency_ms": local_res.get("latency_ms")},
                "cloud": {"model": cloud_res.get("model"), "latency_ms": cloud_res.get("latency_ms"),
                          "estimated_cost": cloud_res.get("estimated_cost")},
                "combine_strategy": "concatenate",
            }

        elif strategy == "pick_best":
            # Pick the longer, more detailed response (heuristic for quality)
            if len(cloud_content) >= len(local_content):
                best = "cloud"
                best_res = cloud_res
            else:
                best = "local"
                best_res = local_res
            return {
                "consensus": local_content.strip() == cloud_content.strip(),
                "source": f"{best}_best",
                "content": best_res.get("content", ""),
                "local": {"model": local_res.get("model"), "latency_ms": local_res.get("latency_ms")},
                "cloud": {"model": cloud_res.get("model"), "latency_ms": cloud_res.get("latency_ms"),
                          "estimated_cost": cloud_res.get("estimated_cost")},
                "combine_strategy": "pick_best",
                "selection_reason": "longer_response" if best == "cloud" and len(cloud_content) >= len(local_content) else "longer_response",
            }

        elif strategy == "weighted":
            # Score both responses (length + detail heuristic), weight cloud 65% / local 35%
            local_score = len(local_content) * 0.35
            cloud_score = len(cloud_content) * 0.65
            if cloud_score >= local_score:
                best = "cloud"
                best_res = cloud_res
                weight = 0.65
            else:
                best = "local"
                best_res = local_res
                weight = 0.35
            return {
                "consensus": local_content.strip() == cloud_content.strip(),
                "source": f"{best}_weighted",
                "content": best_res.get("content", ""),
                "local": {"model": local_res.get("model"), "score": round(local_score, 2),
                          "latency_ms": local_res.get("latency_ms")},
                "cloud": {"model": cloud_res.get("model"), "score": round(cloud_score, 2),
                          "latency_ms": cloud_res.get("latency_ms"),
                          "estimated_cost": cloud_res.get("estimated_cost")},
                "combine_strategy": "weighted",
                "weights": {"cloud": 0.65, "local": 0.35},
            }

        # Fallback
        return {
            "consensus": False,
            "source": "cloud_fallback",
            "content": cloud_content,
            "combine_strategy": strategy,
        }

    # ===== Endpoint Calls =====

    def _call_local(self, prompt: str, temperature: float, max_tokens: int) -> str:
        payload = {
            "model": self.LOCAL_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False
        }
        start = time.monotonic()
        try:
            r = requests.post(self.LOCAL_ENDPOINT, json=payload, timeout=60)
            latency = time.monotonic() - start
            r.raise_for_status()
            data = r.json()
            content = data["choices"][0]["message"]["content"]
            tokens = data.get("usage", {}).get("total_tokens", 0)
            self._record_stats("local", latency, tokens, success=True)
            return json.dumps({
                "source": "local",
                "model": self.LOCAL_MODEL,
                "content": content,
                "usage": data.get("usage", {}),
                "latency_ms": round(latency * 1000, 2),
            })
        except requests.exceptions.ConnectionError:
            self._record_stats("local", 0, 0, success=False)
            return json.dumps({"error": "Local LM Studio not reachable at 127.0.0.1:1234", "source": "local"})
        except requests.exceptions.Timeout:
            self._record_stats("local", 0, 0, success=False)
            return json.dumps({"error": "Local request timed out (60s)", "source": "local"})
        except Exception as e:
            self._record_stats("local", 0, 0, success=False)
            return json.dumps({"error": f"Local call failed: {str(e)}", "source": "local"})

    def _call_cloud(self, prompt: str, model_provider: Tuple[str, str],
                    temperature: float, max_tokens: int) -> str:
        token = self._get_superbrain_token()
        if not token:
            self._record_stats("cloud", 0, 0, success=False)
            return json.dumps({"error": "Superbrain token not found", "source": "cloud"})

        model, provider = model_provider
        payload = {
            "model": model,
            "provider": provider,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False
        }

        start = time.monotonic()
        last_error = None
        
        # Rate limit handling with token bucket
        self._acquire_rate_limit_token()
        
        # Retry with 429-specific handling
        for attempt in range(self.RATE_LIMIT_MAX_RETRIES + 1):
            try:
                r = requests.post(
                    self.SUPERBRAIN_ENDPOINT,
                    json=payload,
                    headers={"Authorization": f"Bearer {token}",
                             "Content-Type": "application/json"},
                    timeout=120
                )
                latency = time.monotonic() - start
                
                # Handle 429 specifically
                if r.status_code == 429:
                    # Extract retry-after header if present
                    retry_after = r.headers.get("retry-after")
                    if retry_after:
                        try:
                            wait_time = float(retry_after)
                        except ValueError:
                            wait_time = self.RATE_LIMIT_BASE_BACKOFF * (2 ** attempt)
                    else:
                        wait_time = min(
                            self.RATE_LIMIT_BASE_BACKOFF * (2 ** attempt) + random.uniform(0, 1),
                            self.RATE_LIMIT_MAX_BACKOFF
                        )
                    
                    # Log rate limit hit
                    self._record_stats("cloud", 0, 0, success=False)
                    
                    if attempt < self.RATE_LIMIT_MAX_RETRIES:
                        time.sleep(wait_time)
                        continue
                    else:
                        # Max retries exceeded, fall back to local
                        return self._fallback_to_local(prompt, temperature, max_tokens, "rate_limited")
                
                r.raise_for_status()
                data = r.json()
                content = data["choices"][0]["message"]["content"]
                tokens = data.get("usage", {}).get("total_tokens", 0)
                cost = (tokens / 1000) * self.COST_PER_1K_TOKENS["cloud"]
                self._record_stats("cloud", latency, tokens, success=True, cost=cost)
                self._cb_failures = 0
                return json.dumps({
                    "source": "cloud",
                    "model": model,
                    "provider": provider,
                    "content": content,
                    "usage": data.get("usage", {}),
                    "latency_ms": round(latency * 1000, 2),
                    "estimated_cost": round(cost, 6),
                })
            except requests.exceptions.ConnectionError as e:
                last_error = e
            except requests.exceptions.Timeout as e:
                last_error = e
            except Exception as e:
                last_error = e

            if attempt < self.MAX_RETRIES:
                backoff = self.RETRY_BACKOFF * (2 ** attempt)
                time.sleep(backoff)

        latency = time.monotonic() - start
        self._record_stats("cloud", latency, 0, success=False)
        self._cb_failures += 1
        if self._cb_failures >= self.CIRCUIT_BREAKER_THRESHOLD:
            self._cb_blocked_until = time.monotonic() + self.CIRCUIT_BREAKER_COOLDOWN

        return json.dumps({"error": f"Cloud call failed after {self.MAX_RETRIES + 1} attempts: {str(last_error)}", "source": "cloud"})

    def _acquire_rate_limit_token(self) -> None:
        """Token bucket rate limiter for cloud API (40 RPM)."""
        import threading
        if self._rate_limit_lock is None:
            self._rate_limit_lock = threading.Lock()
        
        with self._rate_limit_lock:
            now = time.monotonic()
            # Refill tokens based on elapsed time
            elapsed = now - self._rate_limit_last_refill
            if elapsed > 0:
                refill = elapsed * (self.CLOUD_RATE_LIMIT_RPM / 60.0)
                self._rate_limit_tokens = min(self.CLOUD_RATE_LIMIT_RPM, self._rate_limit_tokens + refill)
                self._rate_limit_last_refill = now
            
            if self._rate_limit_tokens >= 1:
                self._rate_limit_tokens -= 1
                return
            
            # Wait for token to become available
            wait_time = (1 - self._rate_limit_tokens) / (self.CLOUD_RATE_LIMIT_RPM / 60.0)
            time.sleep(wait_time)
            self._rate_limit_tokens -= 1

    def _fallback_to_local(self, prompt: str, temperature: float, max_tokens: int, reason: str) -> str:
        """Fallback to local model when cloud is unavailable/rate limited."""
        result = self._call_local(prompt, temperature, max_tokens)
        try:
            result_data = json.loads(result)
            result_data["fallback_reason"] = reason
            return json.dumps(result_data)
        except:
            return result

    # ===== Stats, Health, Circuit Breaker =====

    def _get_superbrain_token(self) -> Optional[str]:
        """Get Superbrain auth token from cache or env."""
        if self._superbrain_token:
            return self._superbrain_token

        # Check env var first
        token = os.getenv("SUPERBRAIN_TOKEN")
        if token:
            self._superbrain_token = token
            return token

        # Check Superbrain token cache
        cache_path = os.path.expanduser("~/.superbrain/token_cache.json")
        if os.path.exists(cache_path):
            try:
                with open(cache_path) as f:
                    data = json.load(f)
                    token = data.get("access_token")
                    if token:
                        self._superbrain_token = token
                        return token
            except Exception:
                pass

        return None

    def _push_metrics(self) -> None:
        """Push current stats to metrics server for real-time dashboard."""
        now = time.monotonic()
        if now - self._last_metrics_push < self.METRICS_PUSH_INTERVAL:
            return
        try:
            # Calculate local and cloud stats
            local = self._stats.get("local", {"calls": 0, "failures": 0, "total_latency": 0.0, "total_tokens": 0, "total_cost": 0.0})
            cloud = self._stats.get("cloud", {"calls": 0, "failures": 0, "total_latency": 0.0, "total_tokens": 0, "total_cost": 0.0})
            
            # Calculate average latencies
            local_avg_latency = local["total_latency"] / local["calls"] if local["calls"] else 0
            cloud_avg_latency = cloud["total_latency"] / cloud["calls"] if cloud["calls"] else 0
            
            # Estimate RPS from calls in last few seconds (approximate)
            local_rps = local["calls"] / max(1, time.monotonic() - self._stats.get("_start_time", time.monotonic()))
            cloud_rps = cloud["calls"] / max(1, time.monotonic() - self._stats.get("_start_time", time.monotonic()))
            
            payload = {
                "local_calls": local["calls"],
                "local_failures": local["failures"],
                "local_latency_ms": round(local_avg_latency * 1000, 2),
                "local_tokens": local["total_tokens"],
                "local_cost_usd": local["total_cost"],
                "cloud_calls": cloud["calls"],
                "cloud_failures": cloud["failures"],
                "cloud_latency_ms": round(cloud_avg_latency * 1000, 2),
                "cloud_tokens": cloud["total_tokens"],
                "cloud_cost_usd": cloud["total_cost"],
                "circuit_breaker_failures": self._cb_failures,
                "circuit_breaker_open": self._circuit_open(),
            }
            requests.post(f"{self.METRICS_SERVER}/metrics/push", json=payload, timeout=1)
            self._last_metrics_push = time.monotonic()
        except Exception:
            pass  # Silently fail - metrics are optional

    def _record_stats(self, route: str, latency: float, tokens: int,
                      success: bool, cost: float = 0.0) -> None:
        if route not in self._stats:
            self._stats[route] = {"calls": 0, "failures": 0, "total_latency": 0.0,
                                  "total_tokens": 0, "total_cost": 0.0}
        s = self._stats[route]
        s["calls"] += 1
        if not success:
            s["failures"] += 1
        s["total_latency"] += latency
        s["total_tokens"] += tokens
        s["total_cost"] += cost
        # Initialize start time if not set
        if "_start_time" not in self._stats:
            self._stats["_start_time"] = time.monotonic()
        # Push metrics periodically
        self._push_metrics()

    def _is_healthy(self, route: str) -> bool:
        now = time.monotonic()
        cached = self._health_cache.get(route)
        if cached and (now - cached.get("checked_at", 0)) < self._health_ttl:
            return cached.get("healthy", False)

        try:
            if route == "local":
                r = requests.get(self.LOCAL_ENDPOINT.replace("/v1/chat/completions", "/v1/models"),
                                 timeout=5)
                healthy = r.status_code == 200
            else:
                healthy = self._get_superbrain_token() is not None
        except Exception:
            healthy = False

        self._health_cache[route] = {"healthy": healthy, "checked_at": now}
        return healthy

    def _circuit_open(self) -> bool:
        return self._cb_blocked_until > time.monotonic()

    def _consensus(self, local_result: str, cloud_result: str) -> str:
        try:
            local = json.loads(local_result)
            cloud = json.loads(cloud_result)
            local_content = local.get("content", "").strip()
            cloud_content = cloud.get("content", "").strip()

            if local_content == cloud_content:
                return json.dumps({
                    "consensus": True,
                    "content": local_content,
                    "source": "both_agree",
                    "local_model": local.get("model"),
                    "cloud_model": cloud.get("model"),
                })

            return json.dumps({
                "consensus": False,
                "local": {
                    "model": local.get("model"),
                    "content": local_content,
                    "latency_ms": local.get("latency_ms"),
                },
                "cloud": {
                    "model": cloud.get("model"),
                    "content": cloud_content,
                    "latency_ms": cloud.get("latency_ms"),
                    "estimated_cost": cloud.get("estimated_cost"),
                },
                "recommendation": "cloud",
            })
        except Exception:
            return json.dumps({
                "consensus": "error",
                "local_raw": local_result[:500],
                "cloud_raw": cloud_result[:500]
            })

    def get_stats(self) -> Dict[str, Any]:
        stats = {}
        for route, s in self._stats.items():
            avg_latency = (s["total_latency"] / s["calls"]) if s["calls"] else 0
            success_rate = ((s["calls"] - s["failures"]) / s["calls"] * 100) if s["calls"] else 0
            stats[route] = {
                "calls": s["calls"],
                "failures": s["failures"],
                "success_rate_pct": round(success_rate, 1),
                "avg_latency_ms": round(avg_latency * 1000, 2),
                "total_tokens": s["total_tokens"],
                "total_cost_usd": round(s["total_cost"], 6),
            }
        stats["circuit_breaker"] = {
            "failures": self._cb_failures,
            "blocked_until": self._cb_blocked_until,
            "is_open": self._circuit_open(),
        }
        return stats


__all__ = ["LoadBalancerEngine"]
