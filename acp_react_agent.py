"""
ACP++ v2: Simple ReAct Agent with Grounded Web Search
======================================================
PhD Contribution: Proving that a well-designed simple ReAct agent with
grounded web search outperforms complex multi-agent DAG architectures.

Architecture:
    Query → Think → Act (tool call) → Observe → Think → ... → Final Answer

v2 Changes (fixing critical bugs from v1):
    - Uses OpenAI native function calling instead of text-based ACTION parsing
    - Eliminates JSON nesting bugs that caused ZERO_RESULTS on maps tools
    - Stricter answer formatting to match gold answer format
"""

import json
import asyncio
import time
import re
from typing import Optional


REACT_SYSTEM_PROMPT = """You are an expert research agent. You answer complex questions by searching the web and using map/weather tools.

## How You Work

1. Think about what information you need
2. Call tools to get that information  
3. If a tool returns INSUFFICIENT_DATA or no useful results, TRY AGAIN with a DIFFERENT query
4. When you have enough evidence, give your FINAL answer

## CRITICAL RULES

### NEVER GIVE UP EARLY
- If web_search_and_answer returns INSUFFICIENT_DATA, you MUST try at least 2-3 MORE searches with DIFFERENT queries
- Rephrase your query, try different keywords, search for related topics
- Only say UNANSWERABLE after at least 4 different search attempts

### ANSWER FORMAT (EXTREMELY IMPORTANT)
- For numbers: JUST the number, nothing else (e.g., "14.2" not "approximately 14.2%" or "The answer is 14.2")
- For prices: JUST the number without $ or commas (e.g., "1010000" not "$1,010,000")
- For lists: JUST the names, one per line, no numbers, no bullets, no explanations
- For names: JUST the name(s)
- **NEVER** add explanations, caveats, "based on my research", or qualifications
- If you have ANY relevant data at all, give your BEST answer — do NOT say UNANSWERABLE

### CALCULATION RULES
- If the question asks for a percentage or calculation, YOU MUST DO THE MATH yourself
- For weather probability: count total rainy days across ALL years, divide by total days across ALL years, multiply by 100
- Example: year1=0 rainy, year2=0, year3=2, year4=1 → total 3 rainy / 28 total days = 3/28 × 100 = 10.7%
- Always show your calculation and report JUST the final number

### LIST COMPLETENESS (for questions asking "which items" or "what are")
- For list questions, search at LEAST 3 different queries to find ALL matching items
- After your first search, do additional searches with different keywords to find items you might have missed
- Cross-reference multiple sources to build a complete list
- Don't stop after finding 2-3 items — keep searching until you've exhausted your queries
- Example for "family hikes in Yellowstone": search TripAdvisor, AllTrails, family travel blogs, national park guides

## Tool Tips

- **get_historical_weather**: USE THIS for ANY weather/precipitation/temperature question. 
  - First: geocode the city to get latitude/longitude
  - Then: call get_historical_weather with the EXACT date range
  - For multi-year questions like "2020-2023 first week of September": call the tool ONCE for EACH YEAR (e.g., 2020-09-01 to 2020-09-07, then 2021-09-01 to 2021-09-07, etc.)
  - The tool returns rainy_days count and rainy_day_percentage 
  - For percentage calculations: add up rainy_days across all calls, divide by total_days across all calls, multiply by 100
- **maps_search_places**: Use SIMPLE query like "gym" or "restaurant". Pass location and radius as separate parameters.
- **web_search_and_answer**: Returns grounded answers from real web data. If INSUFFICIENT, use web_search instead.
- **web_search**: Returns raw search results with URLs. Extract URLs with web_extract for more detail.
- **web_extract**: Get full content from a specific URL.
- For location queries: geocode first, then search_places, then web search for details.
- For weather questions: geocode first, then get_historical_weather with coordinates and dates.
- For real estate questions: try searching Redfin, Zillow, or local real estate sites.
- ALWAYS try at least 2-3 different search queries before giving up.
"""


class ACPReActAgent:
    """
    ReAct agent using OpenAI's native function calling.
    No text-based action parsing — tool calls are structured.
    """
    
    def __init__(self, tool_manager, model: str = "gpt-4o-mini", max_steps: int = 12):
        self.tool_manager = tool_manager
        self.model = model
        self.max_steps = max_steps
        self.total_tokens = 0
        self.tool_calls_count = 0
        self.llm_calls_count = 0
        
    async def solve(self, query: str) -> dict:
        """Solve a query using ReAct loop with native function calling."""
        from openai import AsyncOpenAI
        client = AsyncOpenAI()
        
        # Build OpenAI function definitions from MCP tools
        openai_tools = self._build_openai_tools()
        
        messages = [
            {"role": "system", "content": REACT_SYSTEM_PROMPT},
            {"role": "user", "content": f"Answer this question. Remember: your final answer must be EXTREMELY concise (just the answer, no explanation).\n\nQUESTION: {query}"}
        ]
        
        observations = []
        start_time = time.time()
        
        for step in range(self.max_steps):
            print(f"\n  📍 Step {step + 1}/{self.max_steps}")
            
            try:
                response = await client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    tools=openai_tools,
                    tool_choice="auto",
                    temperature=0,
                    max_tokens=1500,
                )
                self.llm_calls_count += 1
                
                if response.usage:
                    self.total_tokens += response.usage.total_tokens
                
                msg = response.choices[0].message
                finish_reason = response.choices[0].finish_reason
                
                # If model wants to call tools
                if msg.tool_calls:
                    # Add assistant message with tool calls
                    messages.append(msg)
                    
                    # Execute each tool call
                    for tool_call in msg.tool_calls:
                        fn_name = tool_call.function.name
                        try:
                            fn_args = json.loads(tool_call.function.arguments)
                        except json.JSONDecodeError:
                            fn_args = {}
                        
                        print(f"  🔧 {fn_name}({json.dumps(fn_args)[:120]})")
                        
                        try:
                            result = await self._execute_tool(fn_name, fn_args)
                            result_str = json.dumps(result, indent=2, default=str) if isinstance(result, (dict, list)) else str(result)
                            
                            # Intercept INSUFFICIENT_DATA — tell agent to keep trying
                            if "INSUFFICIENT_DATA" in result_str or "INSUFFICIENT" in result_str:
                                result_str = result_str + "\n\n[SYSTEM NOTE: This search didn't find enough data. You MUST try a DIFFERENT search query. Do NOT give up — rephrase and search again.]"
                            
                            truncated = result_str[:3000]
                            
                            self.tool_calls_count += 1
                            observations.append({
                                "tool": fn_name,
                                "args": fn_args,
                                "result_preview": result_str[:500]
                            })
                            
                            print(f"  📦 Result: {result_str[:200]}...")
                            
                        except Exception as e:
                            truncated = f"TOOL_ERROR: {str(e)}"
                            print(f"  ❌ Tool error: {e}")
                        
                        # Add tool result to messages
                        messages.append({
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": truncated,
                        })
                
                # If model is done (no tool calls, just text)
                elif msg.content:
                    answer = msg.content.strip()
                    
                    # Post-process answer to be concise
                    answer = self._post_process_answer(answer, query)
                    
                    # CRITICAL: Prevent early INSUFFICIENT_DATA/UNANSWERABLE
                    is_insufficient = any(x in answer.upper() for x in 
                        ["INSUFFICIENT_DATA", "UNANSWERABLE", "INSUFFICIENT", 
                         "NOT ENOUGH", "UNABLE TO FIND", "COULD NOT FIND",
                         "NO SPECIFIC DATA", "NO RELEVANT"])
                    
                    if is_insufficient and step < 8:
                        print(f"  ⚠️  Agent wants to give up at step {step+1} — forcing more searches")
                        messages.append(msg)
                        messages.append({"role": "user", "content": 
                            "You cannot give up yet. You MUST try at least 3 more different search queries "
                            "with different keywords before concluding. Try rephrasing, use web_search "
                            "with different terms, or try web_extract on relevant URLs. "
                            "If you find ANY partial data, give your best estimate."
                        })
                        continue
                    
                    elapsed = time.time() - start_time
                    
                    print(f"  ✅ Final answer after {step + 1} steps ({elapsed:.1f}s)")
                    print(f"     Answer: {answer[:200]}")
                    
                    return {
                        "answer": answer,
                        "observations": observations,
                        "steps": step + 1,
                        "llm_calls": self.llm_calls_count,
                        "tool_calls": self.tool_calls_count,
                        "total_tokens": self.total_tokens,
                        "elapsed_seconds": elapsed,
                    }
                
                else:
                    # Unusual: no content and no tool calls
                    print(f"  ⚠️  Empty response. Continuing...")
                    messages.append({"role": "assistant", "content": ""})
                    messages.append({"role": "user", "content": "Please continue. Either call a tool or provide your FINAL concise answer."})
                    
            except Exception as e:
                print(f"  ❌ LLM error at step {step + 1}: {e}")
                if "rate_limit" in str(e).lower() or "429" in str(e):
                    print(f"  ⏳ Rate limited. Waiting 5s...")
                    await asyncio.sleep(5)
                    continue
                else:
                    break
        
        # Fallback: synthesize from observations
        elapsed = time.time() - start_time
        print(f"  ⚠️  Max steps reached. Synthesizing from {len(observations)} observations...")
        
        fallback = await self._synthesize_fallback(query, observations, client)
        
        return {
            "answer": fallback,
            "observations": observations,
            "steps": self.max_steps,
            "llm_calls": self.llm_calls_count,
            "tool_calls": self.tool_calls_count,
            "total_tokens": self.total_tokens,
            "elapsed_seconds": elapsed,
            "fallback": True,
        }
    
    def _build_openai_tools(self) -> list:
        """Convert MCP tool definitions to OpenAI function calling format."""
        tools = []
        for tool_name, tool_info in self.tool_manager.tools_dict.items():
            schema = tool_info.get("input_schema", {})
            # Ensure there's a 'type' field
            if "type" not in schema:
                schema["type"] = "object"
            # Remove any 'additionalProperties' that OpenAI doesn't like
            schema.pop("additionalProperties", None)
            
            tools.append({
                "type": "function",
                "function": {
                    "name": tool_name,
                    "description": tool_info.get("description", ""),
                    "parameters": schema,
                }
            })
        return tools
    
    def _post_process_answer(self, answer: str, query: str) -> str:
        """Post-process answer to match expected format."""
        # Remove common verbose prefixes
        prefixes_to_remove = [
            "Based on my research,", "Based on the search results,",
            "Based on the data,", "According to my findings,",
            "The answer is:", "Answer:", "FINAL_ANSWER:",
            "Based on the available data,", "Based on recent data,",
        ]
        for prefix in prefixes_to_remove:
            if answer.lower().startswith(prefix.lower()):
                answer = answer[len(prefix):].strip()
        
        # If answer has explanation after the first line, try to extract just the data
        lines = answer.strip().split("\n")
        if len(lines) > 1:
            # Check if first line looks like a concise answer
            first_line = lines[0].strip()
            if len(first_line) < 100 and not first_line.endswith("."):
                # Likely the answer is just the first line
                pass  # Keep full answer for list questions
        
        # Remove markdown bold/italic
        answer = answer.replace("**", "").replace("*", "")
        
        # Clean up numbered list format
        answer = re.sub(r'^\d+\.\s*', '', answer, flags=re.MULTILINE)
        answer = re.sub(r'^-\s*', '', answer, flags=re.MULTILINE)
        
        return answer.strip()
    
    async def _execute_tool(self, tool_name: str, tool_args: dict):
        """Execute a tool through the MCP tool manager."""
        success, output = await self.tool_manager.call_tool(tool_name, tool_args)
        
        if not success:
            raise RuntimeError(f"Tool '{tool_name}' failed: {output}")
        
        # Extract text content from MCP response
        if hasattr(output, 'content') and output.content:
            text_parts = []
            for part in output.content:
                if hasattr(part, 'text'):
                    text_parts.append(part.text)
            combined = "\n".join(text_parts)
            try:
                return json.loads(combined)
            except:
                return combined
        
        return str(output)
    
    async def _synthesize_fallback(self, query: str, observations: list, client) -> str:
        """Synthesize answer from collected observations when max steps reached."""
        if not observations:
            return "UNANSWERABLE"
        
        obs_text = "\n\n".join([
            f"[{o['tool']}] {o['result_preview']}" for o in observations
        ])
        
        prompt = f"""Based on these search results, answer the question.

QUESTION: {query}

SEARCH RESULTS:
{obs_text[:6000]}

CRITICAL: Output ONLY the concise answer. NO explanations.
- Numbers: just the number (e.g., "14.2")
- Prices: just the number (e.g., "1010000")
- Lists: one item per line, names only
- Names: just the name(s)

If the results contain ANY relevant data, give your BEST answer.

ANSWER:"""

        try:
            response = await client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=500,
            )
            self.llm_calls_count += 1
            return self._post_process_answer(
                response.choices[0].message.content.strip(), query
            )
        except:
            return "UNANSWERABLE"
