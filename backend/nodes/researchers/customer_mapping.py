"""
Customer Mapping Researcher - Analyzes consumer needs and trends using OpenAI.
"""
import logging
from datetime import datetime, timedelta
from typing import Any, Dict

from openai import AsyncOpenAI
from pydantic import RootModel

from ...classes.state import CustomerMappingResults

logger = logging.getLogger(__name__)


class CustomerMappingResponse(RootModel[CustomerMappingResults]):
    """Structured response matching the workflow's customer mapping state."""


class CustomerMappingResearcher:
    """Researcher specialized in customer mapping and consumer needs analysis"""
    
    def __init__(self):
        self.client = AsyncOpenAI(base_url="https://api.openai.com/v1", timeout=90)
        self.analyst_type = "customer_mapping_analyst"
    
    async def research_customer_mapping(self, state: Dict, industry: str = None, start_date: datetime = None, end_date: datetime = None) -> Dict[str, Any]:
        """
        Research customer mapping and consumer needs using OpenAI and web search.
        Focuses on general consumer behavior and market trends without company-specific information
        
        Args:
            state: Research state containing websocket_manager, job_id, and industry
            industry: Industry to analyze (optional, will use state if not provided)
            start_date: Start date for analysis period (optional, defaults to 6 months ago)
            end_date: End date for analysis period (optional, defaults to today)
        
        Returns:
            CustomerMappingResults with structured consumer insights and trend summaries
        """
        # Get industry from state if not provided
        industry = industry or state.get("industry")
        if not industry:
            logger.error("Industry not provided for customer mapping research")
            raise ValueError("Industry not provided")
        
        # Define analysis period - use provided dates or default to last 6 months
        if end_date is None:
            end_date = datetime.now()
        if start_date is None:
            start_date = end_date - timedelta(days=180)  # 6 months from end_date
            
        logger.info(f"Analysis period: {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}")
        
        websocket_manager = state.get('websocket_manager')
        job_id = state.get('job_id')
        
        try:
            logger.info(f"Starting customer mapping research for {industry} industry")
            
            if websocket_manager and job_id:
                await websocket_manager.send_status_update(
                    job_id=job_id,
                    status="customer_mapping_started",
                    message=f"Starting customer mapping analysis for {industry} industry",
                    result={
                        "step": "Customer Mapping",
                        "industry": industry
                    }
                )
            
            # Create the research prompt for structured output
            message_content = f"""
Analyze consumer needs mapping and market trends for the {industry} industry.

Analysis Period: {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}

Provide a comprehensive analysis including:

1. **Consumer Insights**: Identify key consumer behavior clusters with specific needs/trends, frequency counts (number of posts/mentions), and key insights.

2. **Trend Summaries**: Break down the 6-month period into monthly or bi-monthly trend summaries showing how consumer behavior evolved.

3. **Industry Focus**: Analyze the {industry} industry specifically without focusing on any particular company.

Requirements:
- For consumer insights: Provide cluster categories (Quality, Convenience, Price, Sustainability, Digital, etc.)
- For frequency: Count only distinct posts or mentions found in the search results. If a count cannot be verified, use 0 and explain the limitation in notes.
- For trend summaries: Include specific date ranges and behavioral changes
- Focus on demographic and psychographic trends
- Include emerging consumer needs and pain points
- Search for industry sources and social feedback published during the analysis period. Include supporting source URLs in notes and trend highlights.

Generate structured data that covers the entire analysis period from {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}.
"""
            
            logger.info("Sending customer mapping research to OpenAI")
            
            if websocket_manager and job_id:
                await websocket_manager.send_status_update(
                    job_id=job_id,
                    status="customer_mapping_analyzing",
                    message="Analyzing consumer needs and market trends using OpenAI",
                    result={
                        "step": "Customer Mapping",
                        "status": "Analyzing with OpenAI"
                    }
                )
            
            response = await self.client.responses.parse(
                model="gpt-4.1-mini",
                input=message_content,
                tools=[{"type": "web_search"}],
                tool_choice="required",
                text_format=CustomerMappingResponse,
                store=False,
                include=["web_search_call.action.sources"],
            )
            if response.status != "completed" or response.output_parsed is None:
                raise ValueError("OpenAI did not return a complete customer mapping response")
            
            # Convert structured result to dict and add metadata
            result = response.output_parsed.model_dump(mode="json")
            source_urls = []
            for item in response.output:
                if item.type == "web_search_call" and item.action.type == "search":
                    source_urls.extend(source.url for source in item.action.sources or [])
                elif item.type == "message":
                    for part in item.content:
                        if part.type == "output_text":
                            source_urls.extend(
                                annotation.url for annotation in part.annotations
                                if annotation.type == "url_citation"
                            )
            if source_urls:
                result["source_urls"] = list(dict.fromkeys(source_urls))
            result.update({
                "analyst_type": self.analyst_type,
                "status": "success"
            })
            
            logger.info(f"Customer mapping analysis completed for {industry} industry")
            logger.info(f"Generated {len(result.get('consumer_insights', []))} consumer insights")
            logger.info(f"Generated {len(result.get('trend_summaries', []))} trend summaries")
            
            if websocket_manager and job_id:
                await websocket_manager.send_status_update(
                    job_id=job_id,
                    status="customer_mapping_completed",
                    message=f"Customer mapping analysis completed for {industry} industry",
                    result={
                        "step": "Customer Mapping",
                        "status": "Completed",
                        "consumer_insights_count": len(result.get('consumer_insights', [])),
                        "trend_summaries_count": len(result.get('trend_summaries', []))
                    }
                )
            
            return result
            
        except Exception as e:
            logger.error(f"Error in customer mapping research for {industry} industry: {e}")
            
            if websocket_manager and job_id:
                await websocket_manager.send_status_update(
                    job_id=job_id,
                    status="customer_mapping_error",
                    message=f"Customer mapping analysis failed: {str(e)}",
                    error=f"Customer mapping failed: {str(e)}"
                )
            
            return {
                "start_date": start_date,
                "end_date": end_date,
                "trend_summaries": [],
                "consumer_insights": [],
                "analyst_type": self.analyst_type,
                "status": "error",
                "error": str(e)
            }
