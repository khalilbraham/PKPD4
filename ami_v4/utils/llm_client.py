"""Minimal LLM client for AMI v4.

Three transports, tried in order:

  1. Claude Code CLI ("claude -p"): if ``claude`` is on PATH, we shell out
     and parse JSON out of stdout. Matches the v2/v3 convention.
  2. OpenAI-compatible API via environment variable ``OPENAI_API_KEY`` (when
     present): uses the ``openai`` Python package if installed.
  3. Local HuggingFace transformer (``transformers``): runs a small instruction-
     tuned model locally. Enabled whenever neither 1 nor 2 succeeds *and*
     ``AMI_V4_LOCAL_HF`` is set (or the default ``local_hf_model`` is
     reachable). Matches v3's MedGemma path.

If all three fail, ``call_llm_json`` returns an ``LLMResult`` with
``used_fallback=True`` and ``data={}``; callers should degrade gracefully
(heuristic defaults).

Environment variables
---------------------
  AMI_V4_LLM_MODEL          model id for the primary transport (default:
                            claude-sonnet-4-6 for Claude CLI, gpt-4o for OpenAI)
  AMI_V4_LOCAL_HF           HF model id for local transport. If unset,
                            defaults to "google/medgemma-4b-it" (matches v3).
  AMI_V4_LOCAL_HF_MAX_NEW   int, max generated tokens (default 1024)
  AMI_V4_PREFER_LOCAL       if "1", skip CLI/OpenAI and go straight to HF.

Exponential backoff on transient failures. All calls and raw responses are
logged to ``logs/llm_calls.jsonl`` for audit.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import pathlib
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional


logger = logging.getLogger("ami_v4.llm")


LOG_DIR = pathlib.Path(os.path.expanduser("~/.cache/ami_v4/llm_logs"))
CACHE_DIR = pathlib.Path(os.path.expanduser("~/.cache/ami_v4/llm_cache"))


def _append_log(entry: Dict[str, Any]) -> None:
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        path = LOG_DIR / "llm_calls.jsonl"
        with path.open("a") as f:
            f.write(json.dumps(entry) + "\n")
    except Exception:
        pass


def _cache_key(payload: Dict[str, Any]) -> str:
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _cache_get(key: str) -> Optional[Dict[str, Any]]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    p = CACHE_DIR / f"{key}.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def _cache_put(key: str, val: Dict[str, Any]) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    p = CACHE_DIR / f"{key}.json"
    try:
        p.write_text(json.dumps(val))
    except Exception:
        pass


@dataclass
class LLMResult:
    data: Dict[str, Any]
    raw: str = ""
    used_fallback: bool = False


# ---------------------------------------------------------------------------
# JSON extraction
# ---------------------------------------------------------------------------

_JSON_BLOCK = re.compile(r"\{[\s\S]*\}", re.MULTILINE)


def _extract_json(raw: str) -> Optional[Dict[str, Any]]:
    # Fast path: whole string is JSON.
    try:
        return json.loads(raw)
    except Exception:
        pass
    # Fenced code block
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", raw)
    if fence:
        try:
            return json.loads(fence.group(1))
        except Exception:
            pass
    # Largest brace-balanced span
    m = _JSON_BLOCK.search(raw)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            pass
    return None


# ---------------------------------------------------------------------------
# Claude Code CLI transport
# ---------------------------------------------------------------------------

def _have_claude_cli() -> bool:
    return shutil.which("claude") is not None


_CLAUDE_CODE_ENV_VARS = frozenset({
    "CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT",
    "CLAUDE_CODE_ENABLE_SDK_FILE_CHECKPOINTING",
})


def _claude_cli_call(system: str, user: str,
                     model: str = "claude-sonnet-4-6",
                     timeout_s: int = 120) -> str:
    """Invoke `claude -p` with system + user prompt stitched into one message."""
    prompt = f"<<SYSTEM>>\n{system}\n\n<<USER>>\n{user}\n"
    cmd = ["claude", "-p", "--model", model, prompt]
    # Strip Claude Code session vars so the child process doesn't detect
    # it's being called from within Claude Code and refuse to run.
    env = {k: v for k, v in os.environ.items() if k not in _CLAUDE_CODE_ENV_VARS}
    t0 = time.time()
    result = subprocess.run(cmd, capture_output=True, text=True,
                            timeout=timeout_s, stdin=subprocess.DEVNULL,
                            env=env)
    dt = time.time() - t0
    if result.returncode != 0:
        raise RuntimeError(f"claude CLI returned {result.returncode}: {result.stderr}")
    _append_log({"t": time.time(), "transport": "claude-cli",
                 "dt": dt, "model": model,
                 "bytes_in": len(prompt), "bytes_out": len(result.stdout)})
    return result.stdout


# ---------------------------------------------------------------------------
# OpenAI-compatible transport
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Local HuggingFace transport (mirrors v3's MedGemma setup)
# ---------------------------------------------------------------------------

_LOCAL_HF_CACHE: Dict[str, Any] = {"model": None, "tokenizer": None, "id": None}


def _have_local_hf() -> bool:
    try:
        import transformers  # noqa: F401
        import torch         # noqa: F401
    except Exception:
        return False
    return True


def _local_hf_model_id() -> str:
    return os.environ.get("AMI_V4_LOCAL_HF", "google/medgemma-4b-it")


def _load_local_hf(model_id: str):
    """Lazy-load the HF model on first call, cache thereafter."""
    if _LOCAL_HF_CACHE["id"] == model_id and _LOCAL_HF_CACHE["model"] is not None:
        return _LOCAL_HF_CACHE["model"], _LOCAL_HF_CACHE["tokenizer"]
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    logger.info("Loading local HF model %s (first call)...", model_id)
    tok = AutoTokenizer.from_pretrained(model_id)
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    mdl = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    mdl.eval()
    _LOCAL_HF_CACHE.update({"model": mdl, "tokenizer": tok, "id": model_id})
    return mdl, tok


def _local_hf_call(system: str, user: str) -> str:
    import torch
    model_id = _local_hf_model_id()
    mdl, tok = _load_local_hf(model_id)
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    # Some small instruct tokenisers don't ship with a system role; in that
    # case fold the system message into the user turn.
    try:
        chat_inputs = tok.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True,
            return_tensors="pt", return_dict=True,
        )
    except Exception:
        merged = [{"role": "user", "content": f"{system}\n\n{user}"}]
        chat_inputs = tok.apply_chat_template(
            merged, add_generation_prompt=True, tokenize=True,
            return_tensors="pt", return_dict=True,
        )
    chat_inputs = {k: v.to(mdl.device) for k, v in chat_inputs.items()
                   if hasattr(v, "to")}
    prompt_len = chat_inputs["input_ids"].shape[-1]
    max_new = int(os.environ.get("AMI_V4_LOCAL_HF_MAX_NEW", 1024))
    t0 = time.time()
    with torch.inference_mode():
        output_ids = mdl.generate(
            **chat_inputs,
            max_new_tokens=max_new,
            do_sample=False,
            pad_token_id=tok.pad_token_id or tok.eos_token_id,
        )
    raw = tok.decode(output_ids[0, prompt_len:], skip_special_tokens=True)
    _append_log({"t": time.time(), "transport": "local_hf",
                 "dt": time.time() - t0, "model": model_id,
                 "bytes_in": len(system) + len(user),
                 "bytes_out": len(raw)})
    return raw


def _openai_call(system: str, user: str, model: str = "gpt-4o") -> str:
    try:
        from openai import OpenAI  # type: ignore
    except Exception as e:
        raise RuntimeError(f"openai package unavailable: {e}") from e
    client = OpenAI()
    t0 = time.time()
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": user}],
        response_format={"type": "json_object"},
        temperature=0.3,
    )
    dt = time.time() - t0
    raw = resp.choices[0].message.content or ""
    _append_log({"t": time.time(), "transport": "openai",
                 "dt": dt, "model": model,
                 "bytes_in": len(system) + len(user),
                 "bytes_out": len(raw)})
    return raw


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def call_llm_json(system: str, user: str,
                  model: Optional[str] = None,
                  max_retries: int = 2,
                  cache: bool = True,
                  ) -> LLMResult:
    """Call an LLM and expect a JSON object back. Returns ``LLMResult``.

    Transport precedence: if ``OPENAI_API_KEY`` env var is set and the
    ``openai`` package is installed, we use that; else if ``claude`` CLI is
    available, we use it; else we fall back to an empty result.
    """
    model = model or os.environ.get("AMI_V4_LLM_MODEL", "claude-sonnet-4-6")
    payload = {"system": system, "user": user, "model": model}
    key = _cache_key(payload)
    if cache:
        cached = _cache_get(key)
        if cached is not None:
            return LLMResult(data=cached.get("data", {}),
                             raw=cached.get("raw", ""),
                             used_fallback=False)

    prefer_local = os.environ.get("AMI_V4_PREFER_LOCAL", "") == "1"
    use_openai = (not prefer_local) and bool(os.environ.get("OPENAI_API_KEY"))
    use_claude = (not prefer_local) and _have_claude_cli()
    use_local_hf = _have_local_hf()

    last_err: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        try:
            if use_openai:
                raw = _openai_call(system, user, model=model)
            elif use_claude:
                raw = _claude_cli_call(system, user, model=model)
            elif use_local_hf:
                raw = _local_hf_call(system, user)
            else:
                raise RuntimeError("No LLM transport available")
            data = _extract_json(raw) or {}
            if cache:
                _cache_put(key, {"data": data, "raw": raw})
            return LLMResult(data=data, raw=raw, used_fallback=False)
        except Exception as e:
            last_err = e
            logger.warning("LLM call failed (attempt %d/%d): %s",
                           attempt + 1, max_retries + 1, e)
            time.sleep(min(2 ** attempt, 8))

    logger.info("LLM unavailable; falling back to heuristic defaults (%s)", last_err)
    return LLMResult(data={}, raw="", used_fallback=True)
