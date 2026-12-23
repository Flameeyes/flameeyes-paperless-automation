# SPDX-FileCopyrightText: 2026 Diego Elio Pettenò
#
# SPDX-License-Identifier: MIT

"""Prometheus metrics for the paperless automation webapp."""

from prometheus_client import Counter, Gauge, Histogram

# Document identification outcomes — both pdfrenamer and vision paths.
# status labels:
#   success     — document identified and updated
#   not_found   — ran OK but found nothing to rename
#   error       — unexpected failure (exception, timeout, connection error, …)
documents_identified_total = Counter(
    "documents_identified_total",
    "Total document identification attempts by method and outcome",
    ["method", "status"],
)

# Wall-clock time for the full identification of one document, per method.
# Includes PDF retrieval, processing, and any Paperless API writes.
document_identification_seconds = Histogram(
    "document_identification_seconds",
    "Wall-clock time for document identification by method",
    ["method"],
    buckets=[1, 5, 10, 30, 60, 120, 300, 600, 900],
)

# Number of times the vision fallback was triggered because pdfrenamer
# found no match.
vision_fallbacks_total = Counter(
    "vision_fallbacks_total",
    "Times vision fallback was triggered after pdfrenamer found no match",
)

# ── VLM metrics ─────────────────────────────────────────────────────────────

# Individual VLM API call outcomes, labelled by model.
# status labels: success | parse_error | timeout | connection_error |
#                http_error | model_unavailable | no_pages
vlm_requests_total = Counter(
    "vlm_requests_total",
    "VLM API call outcomes by model and status",
    ["model", "status"],
)

# Total wall-clock time of the VLM request(s) for one document,
# including all retry attempts.
vlm_request_seconds = Histogram(
    "vlm_request_seconds",
    "Wall-clock time for VLM requests (including retries)",
    ["model"],
    buckets=[1, 5, 10, 30, 60, 120, 300, 600, 900],
)

# Estimated context window size in tokens, sent to Ollama as num_ctx.  With
# OpenAI-compatible servers it's not sent, but shows what they should allow.
# Grows as more few-shot examples are loaded.
vlm_context_tokens = Histogram(
    "vlm_context_tokens",
    "Estimated context window size (num_ctx) needed per request",
    ["model"],
    buckets=[8192, 10240, 12288, 16384, 20480, 24576, 32768, 49152, 65536],
)

# Current number of few-shot examples loaded for the most recent VLM call.
# Gauge rather than Counter because it can decrease if examples are removed.
vlm_few_shot_examples = Gauge(
    "vlm_few_shot_examples",
    "Number of few-shot examples loaded for the last VLM request",
    ["model"],
)

# Ollama's own timing breakdown for successful VLM responses, from the final
# streamed chunk.  Only the attempt that produced a response is recorded.
_VLM_PHASE_BUCKETS = [0.1, 0.5, 1, 5, 10, 30, 60, 120, 300, 600, 900]

# Time spent loading the model into memory (near zero when warm).
# Only reported by Ollama.
vlm_load_seconds = Histogram(
    "vlm_load_seconds",
    "Time spent loading the model for a VLM request",
    ["model"],
    buckets=_VLM_PHASE_BUCKETS,
)

# Time spent processing the prompt (prefill), including images.
vlm_prompt_eval_seconds = Histogram(
    "vlm_prompt_eval_seconds",
    "Time spent evaluating the prompt (prefill) for a VLM request",
    ["model"],
    buckets=_VLM_PHASE_BUCKETS,
)

# Time spent generating the response tokens (decode).
vlm_eval_seconds = Histogram(
    "vlm_eval_seconds",
    "Time spent generating response tokens for a VLM request",
    ["model"],
    buckets=_VLM_PHASE_BUCKETS,
)

# Prompt tokens actually evaluated.  Drops well below the full prompt
# size when the KV cache is reused for a shared prefix (few-shot examples).
vlm_prompt_tokens = Histogram(
    "vlm_prompt_tokens",
    "Prompt tokens evaluated for a VLM request",
    ["model"],
    buckets=[64, 256, 1024, 2048, 4096, 8192, 16384, 32768, 65536],
)

# Response tokens generated.  The last bucket is the limit set on requests.
vlm_eval_tokens = Histogram(
    "vlm_eval_tokens",
    "Response tokens generated for a VLM request",
    ["model"],
    buckets=[16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384],
)
