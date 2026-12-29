import pytest
from fastapi.testclient import TestClient
from unittest.mock import AsyncMock, MagicMock, patch
import os

# Set dummy env vars before importing main so startup validation passes
os.environ["GEMINI_API_KEY"] = "dummy_key"
os.environ["GEMINI_MODEL"] = "gemini-2.5-flash"

from main import app

client = TestClient(app)

def test_query_success():
    mock_response = MagicMock()
    mock_response.text = "Hello from Gemini"
    mock_usage = MagicMock()
    mock_usage.prompt_token_count = 10
    mock_usage.candidates_token_count = 20
    mock_usage.thoughts_token_count = 5
    mock_response.usage_metadata = mock_usage

    with patch("main.client") as mock_client:
        mock_client.aio.models.generate_content = AsyncMock(return_value=mock_response)

        response = client.post("/query", json={"query": "Hello"})
        assert response.status_code == 200
        data = response.json()
        assert data["answer"] == "Hello from Gemini"
        assert data["model"] == "gemini-2.5-flash"
        assert data["input_tokens"] == 10
        assert data["output_tokens"] == 20
        assert data["thinking_tokens"] == 5
        assert "latency_ms" in data

def test_query_timeout():
    with patch("main.client") as mock_client:
        async def slow_generate(*args, **kwargs):
            await asyncio.sleep(1.0)

        # We can patch asyncio.wait_for or mock generate_content to raise TimeoutError
        import asyncio
        mock_client.aio.models.generate_content = AsyncMock(side_effect=asyncio.TimeoutError)

        response = client.post("/query", json={"query": "Hello"})
        assert response.status_code == 504
        assert response.json()["detail"] == "Provider call timed out."
