from datetime import datetime
import json

import httpx
import pytest

from backend.nodes.researchers import customer_mapping


@pytest.mark.asyncio
async def test_customer_mapping_uses_openai_web_search(monkeypatch):
    monkeypatch.delenv("AIG_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://alternate.invalid/v1")
    dates = {"start_date": "2026-06-01T00:00:00", "end_date": "2026-06-30T00:00:00"}
    mapping = {**dates, "trend_summaries": [], "consumer_insights": []}
    requests = []

    async def respond(transport, request):
        requests.append(request)
        return httpx.Response(200, json={
            "id": "resp_test",
            "object": "response",
            "status": "completed",
            "output": [{
                "id": "msg_test",
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": json.dumps(mapping), "annotations": []}],
            }],
        })

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", respond)
    researcher = customer_mapping.CustomerMappingResearcher()
    try:
        result = await researcher.research_customer_mapping(
            {"industry": "Packaged curry"},
            start_date=datetime.fromisoformat(dates["start_date"]),
            end_date=datetime.fromisoformat(dates["end_date"]),
        )
    finally:
        await researcher.client.close()

    request, = requests
    assert str(request.url) == "https://api.openai.com/v1/responses"
    assert request.headers["authorization"] == "Bearer test-openai-key"
    payload = json.loads(request.content)
    assert payload["tools"] == [{"type": "web_search"}]
    assert payload["tool_choice"] == "required"
    assert payload["text"]["format"]["strict"] is True
    assert result == {**mapping, "status": "success", "analyst_type": "customer_mapping_analyst"}
