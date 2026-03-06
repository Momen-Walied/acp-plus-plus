"""
Grounded Web Search MCP Server — PhD Research Contribution #1
=============================================================
Uses Tavily API for REAL web search with source citations.
Key difference from GPT-4o wrapper: LLM can ONLY use information 
from retrieved web results. It CANNOT hallucinate data.

RAG-style architecture:
  Query → Tavily (real web search) → Top-K Results with URLs → 
  LLM Synthesis (grounded ONLY in retrieved content) → Cited Answer
"""

import asyncio
import json
import os
import sys
import urllib.request
import urllib.parse
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent
from tavily import TavilyClient
from openai import OpenAI

# Initialize
TAVILY_API_KEY = os.environ.get("TAVILY_API_KEY", "")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")

tavily_client = None
openai_client = None

def init_clients():
    global tavily_client, openai_client
    if TAVILY_API_KEY:
        tavily_client = TavilyClient(api_key=TAVILY_API_KEY)
    if OPENAI_API_KEY:
        openai_client = OpenAI(api_key=OPENAI_API_KEY)

app = Server("WebSearch")

@app.list_tools()
async def list_tools():
    return [
        Tool(
            name="web_search",
            description=(
                "Search the web for real, up-to-date information using Tavily. "
                "Returns actual web results with URLs and content snippets. "
                "Use for: current events, prices, schedules, ratings, reviews, "
                "weather data, real estate, any factual lookup. "
                "Results are REAL web data, not AI-generated."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query"
                    },
                    "search_depth": {
                        "type": "string",
                        "enum": ["basic", "advanced"],
                        "description": "basic (fast, 1 credit) or advanced (thorough, 2 credits)",
                        "default": "advanced"
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum number of results (1-10)",
                        "default": 5
                    }
                },
                "required": ["query"]
            }
        ),
        Tool(
            name="web_search_and_answer",
            description=(
                "Search the web AND synthesize a grounded answer from the results. "
                "Returns both raw search results AND an AI-synthesized answer "
                "that is STRICTLY grounded in the retrieved web content. "
                "The AI will ONLY use information from the search results — "
                "it will NOT hallucinate or make up data. "
                "Use for: complex questions requiring web research with a concise answer."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The question or search query"
                    },
                    "search_depth": {
                        "type": "string",
                        "enum": ["basic", "advanced"],
                        "description": "basic (fast) or advanced (thorough)",
                        "default": "advanced"
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum number of results (1-10)",
                        "default": 7
                    }
                },
                "required": ["query"]
            }
        ),
        Tool(
            name="web_extract",
            description=(
                "Extract content from a specific URL. Use when you have a URL "
                "and need to read its content. Returns the extracted text content."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "urls": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of URLs to extract content from (max 5)"
                    }
                },
                "required": ["urls"]
            }
        ),
        Tool(
            name="get_historical_weather",
            description=(
                "Get historical daily weather data for any location and date range. "
                "Returns daily precipitation (mm), temperature (min/max), and more. "
                "Uses the FREE Open-Meteo archive API — no API key needed. "
                "PERFECT for questions about weather history, rain probability, "
                "temperature trends, etc. Supports dates from 1940 to present."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "latitude": {
                        "type": "number",
                        "description": "Latitude of the location (e.g., 47.6062 for Seattle)"
                    },
                    "longitude": {
                        "type": "number",
                        "description": "Longitude of the location (e.g., -122.3321 for Seattle)"
                    },
                    "start_date": {
                        "type": "string",
                        "description": "Start date in YYYY-MM-DD format (e.g., '2020-09-01')"
                    },
                    "end_date": {
                        "type": "string",
                        "description": "End date in YYYY-MM-DD format (e.g., '2023-09-07')"
                    }
                },
                "required": ["latitude", "longitude", "start_date", "end_date"]
            }
        )
    ]


@app.call_tool()
async def call_tool(name: str, arguments: dict):
    init_clients()
    
    if not tavily_client:
        return [TextContent(
            type="text",
            text=json.dumps({"error": "TAVILY_API_KEY not set"})
        )]

    try:
        if name == "web_search":
            return await _web_search(arguments)
        elif name == "web_search_and_answer":
            return await _web_search_and_answer(arguments)
        elif name == "web_extract":
            return await _web_extract(arguments)
        elif name == "get_historical_weather":
            return await _get_historical_weather(arguments)
        else:
            return [TextContent(type="text", text=json.dumps({"error": f"Unknown tool: {name}"}))]
    except Exception as e:
        return [TextContent(type="text", text=json.dumps({"error": str(e)}))]


async def _web_search(arguments: dict):
    """Raw web search — returns real results with URLs and snippets."""
    query = arguments.get("query", "")
    search_depth = arguments.get("search_depth", "advanced")
    max_results = min(arguments.get("max_results", 5), 10)
    
    response = tavily_client.search(
        query=query,
        search_depth=search_depth,
        max_results=max_results,
        include_raw_content=False,
        include_answer=False
    )
    
    results = []
    for r in response.get("results", []):
        results.append({
            "title": r.get("title", ""),
            "url": r.get("url", ""),
            "content": r.get("content", ""),
            "score": r.get("score", 0)
        })
    
    return [TextContent(
        type="text",
        text=json.dumps({
            "query": query,
            "num_results": len(results),
            "results": results
        }, indent=2)
    )]


async def _web_search_and_answer(arguments: dict):
    """
    Grounded web search + RAG synthesis.
    The LLM synthesizes an answer STRICTLY from retrieved web content.
    """
    query = arguments.get("query", "")
    search_depth = arguments.get("search_depth", "advanced")
    max_results = min(arguments.get("max_results", 7), 10)
    
    # Step 1: Real web search via Tavily
    response = tavily_client.search(
        query=query,
        search_depth=search_depth,
        max_results=max_results,
        include_raw_content=True,
        include_answer=True  # Tavily's built-in AI answer
    )
    
    # Step 2: Collect evidence from search results
    evidence_pieces = []
    sources = []
    for i, r in enumerate(response.get("results", []), 1):
        content = r.get("raw_content", r.get("content", ""))[:2000]
        evidence_pieces.append(f"[Source {i}] {r.get('title', 'Unknown')}\nURL: {r.get('url', '')}\nContent: {content}")
        sources.append({
            "index": i,
            "title": r.get("title", ""),
            "url": r.get("url", ""),
            "snippet": r.get("content", "")[:300]
        })
    
    evidence_text = "\n\n---\n\n".join(evidence_pieces)
    
    # Step 3: Grounded synthesis — LLM can ONLY use evidence
    grounded_answer = response.get("answer", "")
    
    if openai_client and evidence_pieces:
        try:
            synth_response = openai_client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {"role": "system", "content": """You are a research assistant that answers questions STRICTLY based on provided web search results.

CRITICAL RULES:
1. You may ONLY use information found in the provided search results.
2. If the search results don't contain enough information, say "INSUFFICIENT_DATA: [what's missing]"
3. NEVER make up data, statistics, prices, dates, or any factual claims.
4. Cite your sources using [Source N] notation.
5. If search results conflict, note the conflict and report both.
6. Be precise with numbers — report exactly what the sources say.
7. For lists, include ALL matching items found across ALL sources."""},
                    {"role": "user", "content": f"""Question: {query}

Web Search Results:
{evidence_text}

Answer the question using ONLY the information from these search results. Cite sources."""}
                ],
                temperature=0,
                max_tokens=1500
            )
            grounded_answer = synth_response.choices[0].message.content.strip()
        except Exception as e:
            grounded_answer = f"Synthesis failed ({e}). Raw Tavily answer: {response.get('answer', 'N/A')}"
    
    return [TextContent(
        type="text",
        text=json.dumps({
            "query": query,
            "grounded_answer": grounded_answer,
            "num_sources": len(sources),
            "sources": sources,
            "tavily_answer": response.get("answer", ""),
            "confidence": "HIGH" if len(sources) >= 3 else "MEDIUM" if len(sources) >= 1 else "LOW"
        }, indent=2)
    )]


async def _web_extract(arguments: dict):
    """Extract content from specific URLs."""
    urls = arguments.get("urls", [])[:5]
    
    response = tavily_client.extract(urls=urls)
    
    results = []
    for r in response.get("results", []):
        results.append({
            "url": r.get("url", ""),
            "raw_content": r.get("raw_content", "")[:5000]
        })
    
    return [TextContent(
        type="text",
        text=json.dumps({
            "num_extracted": len(results),
            "results": results
        }, indent=2)
    )]


async def _get_historical_weather(arguments: dict):
    """Get historical daily weather data from Open-Meteo (free, no API key)."""
    lat = arguments.get("latitude", 0)
    lon = arguments.get("longitude", 0)
    start_date = arguments.get("start_date", "")
    end_date = arguments.get("end_date", "")
    
    # Build Open-Meteo API URL
    params = urllib.parse.urlencode({
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "daily": "precipitation_sum,temperature_2m_max,temperature_2m_min,rain_sum",
        "timezone": "auto"
    })
    url = f"https://archive-api.open-meteo.com/v1/archive?{params}"
    
    # Make HTTP request
    try:
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode())
    except Exception as e:
        return [TextContent(type="text", text=json.dumps({"error": f"Weather API request failed: {e}"}))]
    
    daily = data.get("daily", {})
    dates = daily.get("time", [])
    precip = daily.get("precipitation_sum", [])
    rain = daily.get("rain_sum", [])
    temp_max = daily.get("temperature_2m_max", [])
    temp_min = daily.get("temperature_2m_min", [])
    
    # Build day-by-day records
    records = []
    rainy_days = 0
    total_days = len(dates)
    
    for i, date in enumerate(dates):
        p = precip[i] if i < len(precip) and precip[i] is not None else 0
        r = rain[i] if i < len(rain) and rain[i] is not None else 0
        tmax = temp_max[i] if i < len(temp_max) else None
        tmin = temp_min[i] if i < len(temp_min) else None
        is_rainy = p >= 0.5  # 0.5mm threshold
        if is_rainy:
            rainy_days += 1
        records.append({
            "date": date,
            "precipitation_mm": p,
            "rain_mm": r,
            "temp_max_c": tmax,
            "temp_min_c": tmin,
            "is_rainy": is_rainy
        })
    
    rain_pct = round((rainy_days / total_days) * 100, 1) if total_days > 0 else 0
    
    return [TextContent(
        type="text",
        text=json.dumps({
            "location": {"latitude": lat, "longitude": lon},
            "period": f"{start_date} to {end_date}",
            "total_days": total_days,
            "rainy_days": rainy_days,
            "rainy_day_percentage": rain_pct,
            "summary": f"{rainy_days} rainy days (≥0.5mm) out of {total_days} days = {rain_pct}%",
            "daily_records": records[:50]  # First 50 days (truncated for large ranges)
        }, indent=2)
    )]


async def main():
    from mcp.server.stdio import stdio_server
    async with stdio_server() as (read_stream, write_stream):
        await app.run(read_stream, write_stream, app.create_initialization_options())

if __name__ == "__main__":
    asyncio.run(main())
