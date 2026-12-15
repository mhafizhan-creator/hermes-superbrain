"""Load Balancer Context Engine - Cloud-first with local fallback on rate limit."""

import os
import json
import time
import random
import requests
import threading
from typing import Dict, Any, Optional, List, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
from agent.context_engine import ContextEngine

# Semantic cache
try:
    from plugins.load_balancer.semantic_cache import get_cached_response, cache_response, get_cache_stats
    HAS_SEMANTIC_CACHE = True
except ImportError:
    HAS_SEMANTIC_CACHE = False

# System prompt manager
try:
    from plugins.load_balancer.system_prompt_manager import system_prompt_manager
    HAS_SYSTEM_PROMPT_MANAGER = True
except ImportError:
    system_prompt_manager = None
    HAS_SYSTEM_PROMPT_MANAGER = False

# Feedback / confidence engine
try:
    from plugins.load_balancer.feedback_store import get_feedback_store, record_feedback as fb_record_feedback, get_feedback_stats
    HAS_FEEDBACK = True
except ImportError:
    system_prompt_manager = None
    HAS_SYSTEM_PROMPT_MANAGER = False


class LoadBalancerEngine(ContextEngine):
    """Cloud-first load balancer with local fallback on rate limit."""

    name = "load_balancer"

    LOCAL_ENDPOINT = "http://127.0.0.1:1234/v1/chat/completions"
    LOCAL_MODELS_ENDPOINT = "http://127.0.0.1:1234/v1/models"
    SUPERBRAIN_ENDPOINT = "http://127.0.0.1:8765/v1/chat/completions"

    CLOUD_MODELS = {
        "vision": ("nvidia/nemotron-3.5-super-vl-120b-a12b", "nvidia"),
        "reasoning": ("nvidia/nemotron-3-ultra-550b-a55b", "nvidia"),
        "smart": ("nvidia/nemotron-3-ultra-550b-a55b", "nvidia"),
        "coding": ("nvidia/nemotron-3-ultra-550b-a55b", "nvidia"),
    }

    DEFAULT_CLOUD_PERCENT = 90
    DEFAULT_LOCAL_PERCENT = 10

    COST_PER_1K_TOKENS = {"local": 0.0, "cloud": 0.002}

    CIRCUIT_BREAKER_THRESHOLD = 3
    CIRCUIT_BREAKER_COOLDOWN = 30
    MAX_RETRIES = 3
    RETRY_BACKOFF = 2.0

    CLOUD_RATE_LIMIT_RPM = 40
    _rate_limit_tokens: float = 40.0
    _rate_limit_last_refill: float = 0.0
    _rate_limit_lock = None

    RATE_LIMIT_WARNING_THRESHOLD = 5
    RATE_LIMIT_LOCAL_DURATION = 30.0
    _rate_limit_local_until: float = 0.0

    CONFIDENCE_THRESHOLD = 0.70

    METRICS_PUSH_INTERVAL = 2.0
    _last_metrics_push: float = 0.0

    CLASSIFICATION_KEYWORDS = {
        "vision": {
            "keywords": ["image", "screenshot", "photo", "picture", "visual", "diagram",
                        "chart", "ocr", "read this", "describe this", "what is in"],
            "weight": 1.0,
        },
        "reasoning": {
            "keywords": ["design", "architecture", "protocol", "algorithm", "prove",
                        "derive", "complex", "multi-step", "reasoning", "analyze",
                        "synthesize", "evaluate", "compare", "trade-off",
                        "explain", "why", "how", "what", "design", "architecture",
                        "philosophy", "logic", "deduce", "infer", "conclude",
                        "explain why", "why does", "how does", "how to",
                        "algorithm", "data structure", "sort", "search", "graph",
                        "tree", "node", "linked list", "heap", "stack", "queue",
                        "optimization", "performance", "scalability",
                        "scalable", "scalability", "distributed", "distributed",
                        "consensus", "consensus", "consensus",
                        "fault tolerance", "fault tolerance", "fault tolerance",
                        "availability", "availability", "availability",
                        "consistency", "consistency", "consistency",
                        "partition tolerance", "partition tolerance", "partition tolerance",
                        "CAP theorem", "CAP theorem", "CAP theorem",
                        "Paxos", "Paxos", "Paxos",
                        "Raft", "Raft", "Raft",
                        "Zab", "Zab", "Zab",
                        "Viewstamped Replication", "Viewstamped Replication",
                        "Chubby", "Chubby", "Chubby",
                        "Spanner", "Spanner", "Spanner",
                        "CockroachDB", "CockroachDB", "CockroachDB",
                        "etcd", "etcd", "etcd",
                        "ZooKeeper", "ZooKeeper", "ZooKeeper"],
            "weight": 1.0,
        },
        "coding": {
            "keywords": ["code", "function", "class", "api", "debug", "refactor",
                        "implement", "script", "program", "syntax", "library", "module",
                        "package", "framework", "bug", "error", "exception",
                        "python", "javascript", "javascript", "html", "css",
                        "json", "sql", "database", "query", "sql query",
                        "rest api", "restful", "endpoint", "endpoint",
                        "dependency", "library", "module", "import",
                        "export", "npm", "pip", "install", "compile", "build",
                        "test", "unit test", "unit testing", "debug", "debugging",
                        "bug fix", "bugfix", "error handling", "exception handling",
                        "type error", "syntax error", "runtime error",
                        "logic error", "runtime error", "null pointer",
                        "segmentation fault", "memory leak", "memory management",
                        "performance optimization", "optimization",
                        "code review", "code review", "code review",
                        "best practice", "best practices", "coding standard",
                        "coding standards", "code style", "code style",
                        "clean code", "refactoring", "refactor",
                        "design pattern", "design patterns",
                        "software architecture", "architecture",
                        "system design", "system design",
                        "microservice", "microservices",
                        "serverless", "serverless",
                        "container", "container", "docker", "docker",
                        "kubernetes", "kubernetes", "kubernetes",
                        "orchestration", "orchestration", "orchestration",
                        "ci/cd", "ci/cd", "ci/cd",
                        "deployment", "deployment", "deployment",
                        "devops", "devops", "devops",
                        "github", "github", "github",
                        "git", "git", "git",
                        "version control", "version control",
                        "branching", "branching", "merge", "merge",
                        "pull request", "pull request", "pull request",
                        "code review", "code review", "code review",
                        "unit test", "unit testing", "unit testing",
                        "integration test", "integration testing",
                        "end-to-end test", "end-to-end test",
                        "automation", "automation",
                        "qa", "qa", "qa",
                        "quality assurance", "quality assurance",
                        "test case", "test case",
                        "selenium", "selenium", "selenium",
                        "cypress", "cypress", "cypress",
                        "pytest", "pytest", "pytest",
                        "unittest", "unittest", "unittest",
                        "jest", "jest", "jest",
                        "mocha", "mocha", "mocha",
                        "jasmine", "jasmine", "jasmine",
                        "playwright", "playwright", "playwright",
                        "karma", "karma", "karma",
                        "gtest", "gtest", "gtest",
                        "go test", "go test", "go test",
                        "pytest", "pytest", "pytest",
                        "unittest", "unittest", "unittest",
                        "pytest", "pytest", "pytest",
                            "pytest", "pytest", "pytest",
                            "pytest", "pytest", "pytest",
                            "pytest", "pytest", "pytest"],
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
        self._local_model = None
        self._stats = {
            "local": {"calls": 0, "failures": 0, "total_latency": 0.0,
                      "total_tokens": 0, "total_cost": 0.0},
            "cloud": {"calls": 0, "failures": 0, "total_latency": 0.0,
                      "total_tokens": 0, "total_cost": 0.0},
            "combined": {"calls": 0, "failures": 0, "total_latency": 0.0,
                         "total_tokens": 0, "total_cost": 0.0},
        }
        self._cb_failures = 0
        self._cb_blocked_until = 0.0
        self._health_cache = {"local": None, "cloud": None}
        self._health_ttl = 30
        self._rate_limit_lock = None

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

    def get_tool_schemas(self):
        return [{
            "name": "route_request",
            "description": "Route a prompt via cloud-first load balancer with local fallback on rate limit",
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
                        "description": "Task type for routing hints",
                        "default": "auto"
                    },
                    "split": {
                        "type": "string",
                        "enum": ["cloud_90_local_10", "cloud_50_local_50", "cloud_80_local_20", "local_only", "cloud_only"],
                        "description": "Routing split ratio. Default: cloud_90_local_10",
                        "default": "cloud_90_local_10"
                    },
                    "combine_strategy": {
                        "type": "string",
                        "enum": ["vote", "concatenate", "pick_best", "weighted"],
                        "description": "How to merge local + cloud results",
                        "default": "vote"
                    },
                    "parallel": {
                        "type": "boolean",
                        "description": "Run local + cloud simultaneously",
                        "default": False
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
            split = args.get("split", "cloud_90_local_10")
            combine_strategy = args.get("combine_strategy", "vote")
            parallel = args.get("parallel", True)
            temperature = args.get("temperature", 0.3)
            max_tokens = args.get("max_tokens", 4096)
            require_consensus = args.get("require_consensus", False)

            cloud_pct, local_pct = self._parse_split(split)

            if task_type == "auto":
                task_type = system_prompt_manager.classify_task(prompt)

            system_prompt = system_prompt_manager.get_system_prompt(task_type)

            if task_type == "vision":
                if self._is_healthy("cloud") and not self._circuit_open():
                    return self._call_cloud(prompt, self.CLOUD_MODELS["vision"], temperature, max_tokens, system_prompt)
                return self._call_local(prompt, temperature, max_tokens, system_prompt)

            if require_consensus:
                return self._call_both(prompt, task_type, cloud_pct, local_pct,
                                       temperature, max_tokens, combine_strategy, system_prompt)

            route = self._select_route(task_type, cloud_pct, local_pct)

            if route == "cloud":
                if not self._circuit_open() and self._is_healthy("cloud"):
                    cloud_model = self._get_cloud_model_for_task(task_type)
                    result = self._call_cloud(prompt, cloud_model, temperature, max_tokens, system_prompt)
                    if HAS_SEMANTIC_CACHE:
                        try:
                            cache_response(prompt, json.loads(result).get("content", ""),
                                           "cloud")
                        except Exception:
                            pass
                    return result
                else:
                    return self._call_local(prompt, temperature, max_tokens, system_prompt)

            elif route == "local":
                local_result = self._call_local(prompt, temperature, max_tokens, system_prompt)
                if not self._circuit_open() and self._is_healthy("cloud"):
                    try:
                        local_data = json.loads(local_result)
                        local_content = local_data.get("content", "")
                        confidence = self._check_confidence(prompt, local_content)
                        if confidence < self.CONFIDENCE_THRESHOLD:
                            cloud_model = self._get_cloud_model_for_task(task_type)
                            return self._call_cloud(prompt, cloud_model, temperature, max_tokens, system_prompt)
                    except Exception:
                        pass
                return local_result

        except Exception as e:
            return json.dumps({"error": f"Routing failed: {str(e)}"})

    def _parse_split(self, split: str) -> Tuple[int, int]:
        mapping = {
            "cloud_90_local_10": (90, 10),
            "cloud_50_local_50": (50, 50),
            "cloud_80_local_20": (80, 20),
            "local_only": (0, 100),
            "cloud_only": (100, 0),
        }
        return mapping.get(split, (90, 10))

    def _select_route(self, task_type: str, cloud_pct: int, local_pct: int,
                      require_consensus: bool = False) -> str:
        if task_type == "vision":
            return "cloud"
        if require_consensus:
            return "both"
        r = random.random() * 100
        if r < cloud_pct:
            return "cloud"
        elif r < cloud_pct + local_pct:
            return "local"
        return "cloud" if cloud_pct > 0 else "local"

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

    def _get_cloud_model_for_task(self, task_type: str) -> Tuple[str, str]:
        if task_type == "vision":
            return self.CLOUD_MODELS["vision"]
        elif task_type == "reasoning":
            return self.CLOUD_MODELS["reasoning"]
        elif task_type == "coding":
            return self.CLOUD_MODELS["coding"]
        else:
            return self.CLOUD_MODELS["smart"]

    def _get_local_model(self) -> str:
        if self._local_model:
            return self._local_model
        try:
            r = requests.get(self.LOCAL_MODELS_ENDPOINT, timeout=5)
            if r.status_code == 200:
                data = r.json()
                models = data.get("data", [])
                if models:
                    model_id = models[0].get("id", "local-model")
                    self._local_model = model_id
                    return model_id
        except Exception:
            pass
        return "local-model"

    def _call_local(self, prompt: str, temperature: float, max_tokens: int,
                    system_prompt: Optional[str] = None) -> str:
        payload = {
            "model": self._get_local_model(),
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False
        }
        if system_prompt:
            messages.insert(0, {"role": "system", "content": system_prompt})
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
                "model": self._get_local_model(),
                "content": content,
                "usage": data.get("usage", {}),
                "latency_ms": round(latency * 1000, 2),
            })
        except requests.exceptions.ConnectionError:
            self._record_stats("local", 0, 0, success=False)
            return json.dumps({"error": "Local LM Studio not reachable at 127.0.0.1:1234",
                               "source": "local"})
        except requests.exceptions.Timeout:
            self._record_stats("local", 0, 0, success=False)
            return json.dumps({"error": "Local request timed out (60s)", "source": "local"})
        except Exception as e:
            self._record_stats("local", 0, 0, success=False)
            return json.dumps({"error": f"Local call failed: {str(e)}", "source": "local"})

    def _call_cloud(self, prompt: str, model_provider: Tuple[str, str],
                    temperature: float, max_tokens: int,
                    system_prompt: Optional[str] = None) -> str:
        token = self._get_superbrain_token()
        if not token:
            self._record_stats("cloud", 0, 0, success=False)
            return json.dumps({"error": "Superbrain token not found", "source": "cloud"})

        model, provider = model_provider
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        payload = {
            "model": model,
            "provider": provider,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False
        }

        start = time.monotonic()
        last_error = None
        for attempt in range(self.MAX_RETRIES + 1):
            try:
                self._acquire_rate_limit_token()
                r = requests.post(
                    self.SUPERBRAIN_ENDPOINT,
                    json=payload,
                    headers={"Authorization": f"Bearer {token}",
                             "Content-Type": "application/json"},
                    timeout=120
                )
                latency = time.monotonic() - start

                if r.status_code == 429:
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
                    self._record_stats("cloud", 0, 0, success=False)
                    self._cb_failures += 1
                    if self._cb_failures >= self.CIRCUIT_BREAKER_THRESHOLD:
                        self._cb_blocked_until = time.monotonic() + self.CIRCUIT_BREAKER_COOLDOWN
                    if attempt < self.MAX_RETRIES:
                        time.sleep(wait_time)
                        continue
                    else:
                        return self._fallback_to_local(prompt, temperature, max_tokens,
                                                       "rate_limited")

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
        import threading
        if self._rate_limit_lock is None:
            self._rate_limit_lock = threading.Lock()
        with self._rate_limit_lock:
            now = time.monotonic()
            elapsed = now - self._rate_limit_last_refill
            if elapsed > 0:
                refill = elapsed * (self.CLOUD_RATE_LIMIT_RPM / 60.0)
                self._rate_limit_tokens = min(self.CLOUD_RATE_LIMIT_RPM,
                                              self._rate_limit_tokens + refill)
                self._rate_limit_last_refill = now
            if self._rate_limit_tokens >= 1:
                self._rate_limit_tokens -= 1
                return
            wait_time = (1 - self._rate_limit_tokens) / (self.CLOUD_RATE_LIMIT_RPM / 60.0)
            time.sleep(wait_time)
            self._rate_limit_tokens -= 1

    def _fallback_to_local(self, prompt: str, temperature: float, max_tokens: int,
                           reason: str) -> str:
        result = self._call_local(prompt, temperature, max_tokens, system_prompt=None)
        try:
            result_data = json.loads(result)
            result_data["fallback_reason"] = reason
            return json.dumps(result_data)
        except Exception:
            return result

    def _check_confidence(self, prompt: str, content: str) -> float:
        if not content or not content.strip():
            return 0.0

        local_content = content.lower()
        words = content_lower.split()
        if not words:
            return 0.0

        score = 1.0
        length = len(content.strip())
        if length < 10:
            score *= 0.3
        elif length < 30:
            score *= 0.6
        elif length < 50:
            score *= 0.8

        hedging_keywords = [
            "i think", "i believe", "i guess", "i suppose", "i assume",
            "maybe", "perhaps", "probably", "might", "could", "could be",
            "may", "may be", "can be", "could possibly", "might possibly",
            "i am not sure", "i'm not sure", "i am not certain", "i'm not certain",
            "i am unsure", "i'm unsure", "i don't know", "i don't know for sure",
            "i am not sure about", "i'm not sure about",
            "i don't really know", "i'm not really sure",
            "it depends", "it depends on", "it might depend",
            "possibly", "possibly not", "maybe not", "might not",
            "could not", "could not be", "probably not",
            "i think so", "i guess so",
            "probably", "probably not",
            "i would say", "i would guess",
        ]
        hedging_count = sum(1 for kw in hedging_keywords if kw in content_lower)
        score -= hedging_count * 0.15

        low_confidence_words = [
            "i don't know", "i am not sure", "i'm not sure",
            "i am not certain", "i'm not certain",
            "i am unsure", "i'm unsure",
            "i don't know for sure",
            "i am not sure about", "i'm not sure about",
        ]
        low_conf_count = sum(1 for kw in low_confidence_words if kw in content_lower)
        score -= low_conf_count * 0.25

        if len(words) > 3:
            unique_words = set(words)
            repetition_ratio = 1 - (len(unique_words) / len(words))
            score -= repetition_ratio * 0.3

        question_words = ["what", "why", "how", "when", "where", "who"]
        question_count = sum(1 for w in words if w in question_words)
        if question_count > 2:
            score -= 0.15

        return max(0.0, min(1.0, score))

    def _get_superbrain_token(self) -> Optional[str]:
        if self._superbrain_token:
            return self._superbrain_token
        token = os.getenv("SUPERBRAIN_TOKEN")
        if token:
            self._superbrain_token = token
            return token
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

    def _is_healthy(self, route: str) -> bool:
        now = time.monotonic()
        cached = self._health_cache.get(route)
        if cached and (now - cached.get("checked_at", 0)) < self._health_ttl:
            return cached.get("healthy", False)
        try:
            if route == "local":
                r = requests.get(self.LOCAL_MODELS_ENDPOINT, timeout=5)
                healthy = r.status_code == 200
            else:
                healthy = self._get_superbrain_token() is not None
        except Exception:
            healthy = False
        self._health_cache[route] = {"healthy": healthy, "checked_at": now}
        return healthy

    def _circuit_open(self) -> bool:
        if self._cb_blocked_until > time.monotonic():
            return True
        self._cb_failures = 0
        return False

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