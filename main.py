import asyncio
import logging
import os
import time
from contextlib import asynccontextmanager
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, status
from google import genai
from google.genai.errors import APIError
from pydantic import BaseModel, Field

# Load environment variables from .env if present
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("llm_gateway")

# Startup validation for required environment variables
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL")

if not GEMINI_API_KEY:
    raise RuntimeError("Missing required environment variable: GEMINI_API_KEY")
if not GEMINI_MODEL:
    raise RuntimeError("Missing required environment variable: GEMINI_MODEL")

# Global async client instance
client: Optional[genai.Client] = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global client
    # Initialize the google-genai Client with the API key
    client = genai.Client(api_key=GEMINI_API_KEY)
    yield

app = FastAPI(title="LLM Gateway", lifespan=lifespan)

class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, description="The query string to send to the Gemini model.")

class QueryResponse(BaseModel):
    answer: str
    model: str
    input_tokens: int
    output_tokens: int
    thinking_tokens: int
    latency_ms: float

@app.post("/query", response_model=QueryResponse)
async def query_endpoint(request: QueryRequest):
    global client
    if client is None:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail="Gateway client not initialized.")

    start_time = time.perf_counter()
    try:
        # Call the pinned Gemini model asynchronously with a timeout of 30 seconds
        response = await asyncio.wait_for(
            client.aio.models.generate_content(
                model=GEMINI_MODEL,
                contents=request.query,
            ),
            timeout=30.0,
        )
    except asyncio.TimeoutError:
        logger.error("Provider call timed out", exc_info=True)
        raise HTTPException(status_code=status.HTTP_504_GATEWAY_TIMEOUT, detail="Provider call timed out.")
    except (APIError, Exception) as e:
        logger.error(f"Provider call failed with error type: {type(e).__name__}", exc_info=True)
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail="Provider call failed.")

    latency_ms = (time.perf_counter() - start_time) * 1000.0

    # Extract usage metadata
    usage = getattr(response, "usage_metadata", None)
    input_tokens = getattr(usage, "prompt_token_count", 0) if usage else 0
    output_tokens = getattr(usage, "candidates_token_count", 0) if usage else 0

    # Handle thinking tokens (treat None as 0)
    thoughts = getattr(usage, "thoughts_token_count", 0) if usage else 0
    thinking_tokens = 0 if thoughts is None else thoughts

    answer_text = response.text if response.text else ""

    return QueryResponse(
        answer=answer_text,
        model=GEMINI_MODEL,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        thinking_tokens=thinking_tokens,
        latency_ms=round(latency_ms, 2),
    )
