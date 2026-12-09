from unittest.mock import AsyncMock

import pytest

from backend.classes.state import MarketResearchState
from backend.nodes.market_collector import MarketDataCollector
from backend.nodes.orchestrator import ThreeCAnalysisOrchestrator
from backend.services.report_generator import MarketResearchReportGenerator
from backend.nodes.researchers.consumer import ConsumerAnalysisAgent
from backend.nodes.researchers.trend import TrendAnalysisAgent


@pytest.mark.asyncio
async def test_collected_evidence_reaches_curator_and_consumer(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("TAVILY_API_KEY", "test-key")
    collector = MarketDataCollector()
    document = {"title": "Japanese beverages", "content": "Japanese beverages market", "url": "https://example.com"}
    documents = {"source": document}
    monkeypatch.setattr(collector, "check_existing_market_data", AsyncMock(return_value=None))
    for category in ("consumer", "trend", "competitor"):
        monkeypatch.setattr(collector, f"collect_{category}_data", AsyncMock(return_value=documents))
    state = await collector.collect_market_research_data({"target_market": "japanese_beverages"})
    for category in ("consumer", "trend", "competitor"):
        field = f"{category}_raw_data"
        assert field in MarketResearchState.__annotations__
        assert state[field] == documents

    consumer = ConsumerAnalysisAgent()
    monkeypatch.setattr(consumer, "query_existing_consumer_data", AsyncMock(return_value=None))
    history = AsyncMock(return_value={"consumer_insights": {"structured_insights": [document]}})
    monkeypatch.setattr(consumer, "process_consumer_insights_for_report", history)
    state["curated_consumer_raw_data"] = documents
    result = await consumer.run(state)
    assert result["consumer_insights"]["structured_insights"] == [document]
    assert history.await_args.args[0] == documents


@pytest.mark.asyncio
async def test_trend_queries_use_the_selected_market(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("TAVILY_API_KEY", "test-key")
    agent = TrendAnalysisAgent()
    generate = AsyncMock(return_value=["Japanese beverages market outlook"])
    monkeypatch.setattr(agent, "generate_queries", generate)
    await agent.generate_trend_queries({"target_market": "japanese_beverages"})
    prompt = generate.await_args.args[1].lower()
    assert "japanese beverages" in prompt
    assert "curry" not in prompt


@pytest.mark.asyncio
async def test_tracking_records_failures_and_preserves_completed_agents(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("TAVILY_API_KEY", "test-key")
    orchestrator = ThreeCAnalysisOrchestrator()

    async def fail(state):
        return await orchestrator.failure_handler.handle_agent_failure(
            "customer_mapping", ValueError("mapping unavailable"), state
        )

    tracked = orchestrator._tracked_agent("customer_mapping", fail)
    state = await tracked({"agent_performance": {"consumer_analysis": {"status": "completed"}}})
    assert state["agent_performance"]["consumer_analysis"]["status"] == "completed"
    mapping = state["agent_performance"]["customer_mapping"]
    assert mapping["status"] == "failed"
    assert mapping["error"] == "mapping unavailable"


def test_report_includes_market_swot_and_customer_mapping():
    sections = MarketResearchReportGenerator()._generate_agent_sections({
        "swot_analysis": {"market_swot_analysis": {"raw_swot": "### Strengths\n- Retail reach"}},
        "customer_mapping_results": {
            "status": "success",
            "consumer_insights": [{
                "cluster": "Convenience", "frequency": 2, "key_insights": "Demand for RTD tea.", "notes": ""
            }],
            "trend_summaries": [],
        },
    })
    assert "## SWOT Analysis" in sections[0]
    assert "Retail reach" in sections[0]
    assert "## Customer Mapping" in sections[1]
    assert "Demand for RTD tea." in sections[1]
