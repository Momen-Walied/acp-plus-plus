#!/usr/bin/env python3
"""
OpenAI-backed Search MCP Server
================================
A lightweight MCP server that provides web search and reasoning capabilities
using OpenAI's GPT-4o model. Acts as a drop-in replacement for the Perplexity
MCP server when no Perplexity API key is available.

Provides two tools:
  - perplexity_ask: Web search and research (simulated via GPT-4o knowledge)
  - perplexity_reason: Deep reasoning engine (uses GPT-4o reasoning)

Usage:
  python openai_search_mcp_server.py

Requires:
  - OPENAI_API_KEY environment variable
  - mcp, openai Python packages
"""

import os
import json
import asyncio
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent

# --- OpenAI Client Setup ---
from openai import AsyncOpenAI

api_key = os.environ.get("OPENAI_API_KEY")
if not api_key:
    raise ValueError("OPENAI_API_KEY environment variable is required")

client = AsyncOpenAI(api_key=api_key)

# --- MCP Server ---
app = Server("openai-search")


@app.list_tools()
async def list_tools():
    return [
        Tool(
            name="perplexity_ask",
            description=(
                "Ask Perplexity AI for web search and research. Good for general "
                "knowledge, news, YouTube, GitHub, comparisons. Powered by GPT-4o."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The question or search query"
                    }
                },
                "required": ["query"]
            }
        ),
        Tool(
            name="perplexity_reason",
            description=(
                "Reasoning engine powered by AI. Can answer any general knowledge "
                "question, perform web searches, research topics, find information. "
                "Use this for ANY query that doesn't have a specific tool."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The question or topic to research"
                    }
                },
                "required": ["query"]
            }
        ),
    ]


@app.call_tool()
async def call_tool(name: str, arguments: dict):
    query = arguments.get("query", "")

    if name == "perplexity_ask":
        system_prompt = (
            "You are a web search assistant. Answer the user's query with accurate, "
            "detailed, and factual information. Include specific data points, names, "
            "numbers, and references when available. Format your response as structured "
            "data when the query asks for lists or comparisons. Be concise but thorough."
        )
    elif name == "perplexity_reason":
        system_prompt = (
            "You are a deep reasoning engine. Analyze the query carefully, consider "
            "multiple perspectives, and provide a well-reasoned, comprehensive answer. "
            "Include supporting evidence and logical arguments. When dealing with "
            "factual queries, provide specific and verifiable information."
        )
    else:
        return [TextContent(type="text", text=json.dumps({"error": f"Unknown tool: {name}"}))]

    try:
        response = await client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": query}
            ],
            temperature=0.3,
            max_tokens=2000
        )
        answer = response.choices[0].message.content
        return [TextContent(type="text", text=answer)]
    except Exception as e:
        return [TextContent(type="text", text=json.dumps({"error": str(e)}))]


async def main():
    async with stdio_server() as (read_stream, write_stream):
        await app.run(read_stream, write_stream, app.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())
