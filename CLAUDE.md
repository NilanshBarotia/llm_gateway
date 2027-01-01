# LLM Gateway

A minimal baseline LLM gateway in Python with FastAPI and the `google-genai` SDK.

## Current State
- FastAPI app with single `POST /query` endpoint.
- Validates request payload `{"query": string}` via Pydantic.
- Reads pinned Gemini model from `GEMINI_MODEL` and API key from `GEMINI_API_KEY`. Fails at startup if either is missing.
- Async `google-genai` client call (`client.aio.models.generate_content`) with a 30-second timeout.
- Extracts usage metadata from provider: `input_tokens`, `output_tokens`, `thinking_tokens` (treating `None` as `0`).
- Returns: `answer`, `model`, `input_tokens`, `output_tokens`, `thinking_tokens`, `latency_ms` (around model call only).
- Error handling: HTTP 504 on timeout, HTTP 502 on other provider failures (logs exception type only, never API key or raw provider secrets).

## How to Run & Test
- **Run server**: `uvicorn main:app --reload`
- **Run tests**: `pytest test_main.py`
- **Install dependencies**: `pip install -r requirements.txt`

## Rules
- I write the router, cache and cost accounting myself; review and explain, don't implement them.
- Show a plan and wait for approval before changing code.
- Keep changes small, add no features I didn't ask for.
- Never read, print or commit `.venv`.
