# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""Lightweight pure-Python serverless API for Vercel deployment.

Serves endpoints backed by the stdlib-compatible modules from ai_foundations
without requiring heavy ML dependencies (jax, gemma, keras, flax).
"""

from http.server import BaseHTTPRequestHandler
import io
import json
import os
import random
import sys
import time
import types
from urllib.parse import urlparse

_API_DIR = os.path.dirname(os.path.abspath(__file__))
if _API_DIR not in sys.path:
  sys.path.insert(0, _API_DIR)

# Provide a lightweight no-op tqdm shim so bpe_tokenizer.py runs with stdlib
# only on Vercel Serverless Functions.
if "tqdm" not in sys.modules:

  class _NoOpProgress:
    """Minimal tqdm-compatible wrapper without terminal output."""

    def __init__(self, iterable, **_kwargs):
      self._iterable = iterable

    def __iter__(self):
      return iter(self._iterable)

    def set_postfix(self, **_kwargs):
      pass

  _tqdm_mod = types.ModuleType("tqdm")
  _tqdm_mod.tqdm = _NoOpProgress
  sys.modules["tqdm"] = _tqdm_mod

from ai_foundations.ngram import NGramModel  # noqa: E402
from ai_foundations.tokenization import ArabicBPETokenizer  # noqa: E402
from ai_foundations.tokenization import BPEWordTokenizer  # noqa: E402

_COURSES_PATH = os.path.join(_API_DIR, "courses.json")
with open(_COURSES_PATH, encoding="utf-8") as _f:
  _COURSES_DATA = json.load(_f)

_MAX_BODY_BYTES = 128 * 1024
_MAX_CORPUS_CHARS = 25_000
_MAX_TEXT_CHARS = 4_000
_MAX_MERGES = 500
_MAX_NGRAM_ORDER = 8
_MAX_GENERATE_TOKENS = 120


def _read_json_body(rfile: io.BufferedIOBase, headers) -> dict:
  """Parses a bounded JSON request body."""
  raw_length = headers.get("Content-Length", "0")
  try:
    content_length = int(raw_length)
  except ValueError as exc:
    raise ValueError("Invalid Content-Length header.") from exc

  if content_length < 0 or content_length > _MAX_BODY_BYTES:
    raise ValueError(
        f"Request body must be between 0 and {_MAX_BODY_BYTES} bytes."
    )
  if content_length == 0:
    return {}

  raw = rfile.read(content_length)
  try:
    payload = json.loads(raw.decode("utf-8"))
  except (UnicodeDecodeError, json.JSONDecodeError) as exc:
    raise ValueError("Request body must be valid UTF-8 JSON.") from exc

  if not isinstance(payload, dict):
    raise ValueError("JSON payload must be an object.")
  return payload


def _normalize_corpus(raw_corpus) -> list[str]:
  """Validates and normalizes a corpus field into a list of non-empty lines."""
  if isinstance(raw_corpus, str):
    lines = [line.strip() for line in raw_corpus.splitlines() if line.strip()]
  elif isinstance(raw_corpus, list):
    lines = [str(item).strip() for item in raw_corpus if str(item).strip()]
  else:
    raise ValueError("`corpus` must be a string or a list of strings.")

  if not lines:
    raise ValueError("`corpus` must contain at least one non-empty line.")

  total_chars = sum(len(line) for line in lines)
  if total_chars > _MAX_CORPUS_CHARS:
    raise ValueError(
        f"`corpus` exceeds the {_MAX_CORPUS_CHARS:,}-character limit."
    )
  return lines


def handle_bpe(payload: dict) -> dict:
  """Trains a BPE tokenizer on the supplied corpus and encodes target text."""
  corpus = _normalize_corpus(payload.get("corpus", ""))
  text = str(payload.get("text", "")).strip()
  if not text:
    text = corpus[0]
  if len(text) > _MAX_TEXT_CHARS:
    raise ValueError(f"`text` exceeds the {_MAX_TEXT_CHARS:,}-character limit.")

  language = str(payload.get("language", "english")).lower()
  if language not in ("english", "arabic"):
    raise ValueError("`language` must be 'english' or 'arabic'.")

  try:
    num_merges = int(payload.get("num_merges", 50))
  except (TypeError, ValueError) as exc:
    raise ValueError("`num_merges` must be an integer.") from exc
  num_merges = max(0, min(num_merges, _MAX_MERGES))

  t0 = time.perf_counter()
  if language == "arabic":
    tokenizer = ArabicBPETokenizer(corpus, num_merges=num_merges)
  else:
    tokenizer = BPEWordTokenizer(corpus, num_merges=num_merges)
  train_ms = (time.perf_counter() - t0) * 1000.0

  t1 = time.perf_counter()
  tokens = tokenizer._split_text(text)  # pylint: disable=protected-access
  token_ids = tokenizer.encode(text)
  decoded = tokenizer.decode(token_ids)
  encode_ms = (time.perf_counter() - t1) * 1000.0

  return {
      "language": language,
      "requested_merges": num_merges,
      "learned_merges": len(tokenizer.merges),
      "vocabulary_size": tokenizer.vocabulary_size,
      "merges_preview": [list(pair) for pair in tokenizer.merges[:40]],
      "tokens": [
          {"id": tid, "token": tok} for tid, tok in zip(token_ids, tokens)
      ],
      "token_ids": token_ids,
      "decoded": decoded,
      "timing_ms": {
          "train": round(train_ms, 3),
          "encode": round(encode_ms, 3),
          "total": round(train_ms + encode_ms, 3),
      },
  }


def handle_ngram(payload: dict) -> dict:
  """Trains an NGramModel on the supplied corpus and generates text."""
  corpus = _normalize_corpus(payload.get("corpus", ""))
  try:
    n = int(payload.get("n", 2))
  except (TypeError, ValueError) as exc:
    raise ValueError("`n` must be an integer.") from exc
  if n < 2 or n > _MAX_NGRAM_ORDER:
    raise ValueError(f"`n` must be between 2 and {_MAX_NGRAM_ORDER}.")

  try:
    num_tokens = int(payload.get("num_tokens", 20))
  except (TypeError, ValueError) as exc:
    raise ValueError("`num_tokens` must be an integer.") from exc
  num_tokens = max(1, min(num_tokens, _MAX_GENERATE_TOKENS))

  sampling_mode = str(payload.get("sampling_mode", "random")).lower()
  if sampling_mode not in ("random", "greedy"):
    raise ValueError("`sampling_mode` must be 'random' or 'greedy'.")

  prompt = str(payload.get("prompt", "")).strip()
  if not prompt:
    first_tokens = corpus[0].split(" ")
    prompt = " ".join(first_tokens[: max(n - 1, 1)])
  if len(prompt) > _MAX_TEXT_CHARS:
    raise ValueError(
        f"`prompt` exceeds the {_MAX_TEXT_CHARS:,}-character limit."
    )

  seed = payload.get("seed")
  if seed is not None and seed != "":
    try:
      random.seed(int(seed))
    except (TypeError, ValueError) as exc:
      raise ValueError("`seed` must be an integer if provided.") from exc

  t0 = time.perf_counter()
  # Suppress stdout warnings from NGramModel inside the HTTP response handler.
  saved_stdout = sys.stdout
  sys.stdout = io.StringIO()
  try:
    model = NGramModel(corpus, n)
    train_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    generated = model.generate(num_tokens, prompt, sampling_mode=sampling_mode)
    gen_ms = (time.perf_counter() - t1) * 1000.0
    warnings_text = sys.stdout.getvalue().strip()
  finally:
    sys.stdout = saved_stdout

  prompt_tokens = prompt.split(" ")
  last_context = (
      tuple(prompt_tokens[-(n - 1) :]) if len(prompt_tokens) >= n - 1 else None
  )
  next_dist = []
  if last_context is not None and last_context in model.probabilities:
    items = sorted(
        model.probabilities[last_context].items(),
        key=lambda item: item[1],
        reverse=True,
    )
    next_dist = [
        {"token": tok, "probability": round(prob, 4)} for tok, prob in items[:10]
    ]

  return {
      "n": n,
      "sampling_mode": sampling_mode,
      "prompt": prompt,
      "generated": generated,
      "context_count": len(model.probabilities),
      "next_token_distribution": next_dist,
      "warning": warnings_text or None,
      "timing_ms": {
          "train": round(train_ms, 3),
          "generate": round(gen_ms, 3),
          "total": round(train_ms + gen_ms, 3),
      },
  }


class handler(BaseHTTPRequestHandler):  # pylint: disable=invalid-name
  """Vercel Python serverless function entrypoint."""

  def _send_json(self, status_code: int, body: dict) -> None:
    encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
    self.send_response(status_code)
    self.send_header("Content-Type", "application/json; charset=utf-8")
    self.send_header("Content-Length", str(len(encoded)))
    self.send_header("Cache-Control", "no-store")
    self.end_headers()
    self.wfile.write(encoded)

  def _route(self) -> str:
    return urlparse(self.path).path.rstrip("/") or "/"

  def do_GET(self) -> None:  # pylint: disable=invalid-name
    route = self._route()
    if route in ("/api", "/api/index", "/api/health"):
      self._send_json(
          200,
          {
              "status": "ok",
              "service": "ai-foundations-api",
              "python_version": sys.version.split()[0],
              "dependencies": "stdlib-only",
              "endpoints": [
                  "GET /api/health",
                  "GET /api/courses",
                  "POST /api/bpe",
                  "POST /api/ngram",
              ],
          },
      )
      return

    if route == "/api/courses":
      self._send_json(200, _COURSES_DATA)
      return

    self._send_json(404, {"error": f"Unknown endpoint: {route}"})

  def do_POST(self) -> None:  # pylint: disable=invalid-name
    route = self._route()
    try:
      payload = _read_json_body(self.rfile, self.headers)
      if route == "/api/bpe":
        self._send_json(200, handle_bpe(payload))
        return
      if route == "/api/ngram":
        self._send_json(200, handle_ngram(payload))
        return
    except ValueError as exc:
      self._send_json(400, {"error": str(exc)})
      return
    except Exception as exc:  # pylint: disable=broad-exception-caught
      self._send_json(500, {"error": f"Internal server error: {exc}"})
      return

    self._send_json(404, {"error": f"Unknown endpoint: {route}"})
