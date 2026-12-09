"""One small wrapper around the LLM so providers can be swapped with a config change.

The LLM is only used to *decide* (small JSON specs / routing) and to *interpret* (plain-language text).
All computation is done by deterministic Python tools. If no LLM is reachable every caller has a rule-based
fallback, so the platform keeps working offline.
"""
import json
import re
import threading
import time

from ..config import settings


class LLM:
    def __init__(self):
        self._lock = threading.Lock()
        self._last_call = 0.0
        self._models: dict = {}
        self.calls = 0
        self.last_error: str | None = None

    # ------------------------------------------------------------------ availability
    @property
    def provider(self) -> str:
        return settings.llm_provider.lower()

    @property
    def available(self) -> bool:
        if self.provider == "groq":
            return bool(settings.groq_api_key.strip())
        return self.provider == "ollama"

    def status(self) -> dict:
        model = settings.groq_model if self.provider == "groq" else settings.ollama_model
        return {"provider": self.provider, "model": model, "available": self.available,
                "calls": self.calls, "last_error": self.last_error}

    # ------------------------------------------------------------------ internals
    def _model(self, fast: bool, json_mode: bool):
        key = (fast, json_mode)
        if key in self._models:
            return self._models[key]
        if self.provider == "groq":
            from langchain_groq import ChatGroq
            m = ChatGroq(model=settings.groq_fast_model if fast else settings.groq_model, temperature=0.2,
                         api_key=settings.groq_api_key, max_retries=1, timeout=45)
            if json_mode:
                m = m.bind(response_format={"type": "json_object"})
        else:
            from langchain_ollama import ChatOllama
            m = ChatOllama(model=settings.ollama_model, base_url=settings.ollama_base_url, temperature=0.2,
                           format="json" if json_mode else None)
        self._models[key] = m
        return m

    def _throttle(self):
        with self._lock:
            wait = settings.llm_min_interval - (time.time() - self._last_call)
            if wait > 0:
                time.sleep(wait)
            self._last_call = time.time()

    def _invoke(self, system: str, user: str, fast: bool, json_mode: bool) -> str | None:
        if not self.available:
            return None
        from langchain_core.messages import HumanMessage, SystemMessage
        attempts = [fast] if fast else [False, True]  # on rate limit, retry with the small model
        for use_fast in attempts:
            try:
                self._throttle()
                self.calls += 1
                out = self._model(use_fast, json_mode).invoke([SystemMessage(content=system), HumanMessage(content=user)])
                self.last_error = None
                return out.content if isinstance(out.content, str) else str(out.content)
            except Exception as e:  # network, auth, rate limit, bad request
                self.last_error = f"{type(e).__name__}: {str(e)[:200]}"
                print(f"[LLM ERROR] model={use_fast}: {self.last_error}")
                err = str(e).lower()
                if not any(k in err for k in ("rate", "429", "413", "token", "timeout")):
                    break
        return None

    # ------------------------------------------------------------------ public API
    def chat(self, system: str, user: str, fast: bool = False) -> str | None:
        return self._invoke(system, user[:12000], fast, json_mode=False)

    def json(self, system: str, user: str, fast: bool = False) -> dict | None:
        raw = self._invoke(system + "\nReply with a single valid JSON object and nothing else.", user[:12000], fast, True)
        return parse_json(raw)


def parse_json(raw: str | None) -> dict | None:
    if not raw:
        return None
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.M).strip()
    try:
        out = json.loads(raw)
        return out if isinstance(out, dict) else None
    except Exception:
        m = re.search(r"\{.*\}", raw, flags=re.S)
        if m:
            try:
                out = json.loads(m.group(0))
                return out if isinstance(out, dict) else None
            except Exception:
                return None
    return None


_llm: LLM | None = None


def get_llm() -> LLM:
    global _llm
    if _llm is None:
        _llm = LLM()
    return _llm
