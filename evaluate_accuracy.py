"""
ACP++ Evaluation Harness
========================
A/B comparison of baseline ACP vs ACP++ across 50 test cases.

Usage:
    python evaluate_accuracy.py --mode baseline      # Original ACP (no improvements)
    python evaluate_accuracy.py --mode acpplus        # ACP++ (all improvements)
    python evaluate_accuracy.py --compare             # Side-by-side comparison
    python evaluate_accuracy.py --mode acpplus --voting  # ACP++ with majority voting
"""

import asyncio
import json
import time
import argparse
import os
from datetime import datetime
from openai import AsyncOpenAI

# DeepSeek Configuration — load from .env or environment
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # dotenv not installed, rely on env vars

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    # Fallback: try reading from base.py's configuration
    try:
        from agent_context_protocol.base import client_async as _existing_client
        client_async = _existing_client
    except:
        raise ValueError("OPENAI_API_KEY not set. Run: export OPENAI_API_KEY='your-key-here'")
else:
    client_async = AsyncOpenAI(api_key=api_key)


# ============================================================================
# Simulated Tool Manager (for evaluation without real APIs)
# ============================================================================

class MCPSimulatedResponse:
    """Mimics a real MCP tool response with .isError attribute."""
    def __init__(self, data, is_error=False):
        self.isError = is_error
        self._data = data
    
    def __getitem__(self, key):
        return self._data[key]
    
    def __contains__(self, key):
        return key in self._data
    
    def get(self, key, default=None):
        return self._data.get(key, default)
    
    def __str__(self):
        return json.dumps(self._data) if isinstance(self._data, dict) else str(self._data)
    
    def __repr__(self):
        return self.__str__()
    
    def keys(self):
        return self._data.keys() if isinstance(self._data, dict) else []
    
    def items(self):
        return self._data.items() if isinstance(self._data, dict) else []
    
    def values(self):
        return self._data.values() if isinstance(self._data, dict) else []


class SimulatedMCPToolManager:
    """Simulates tool execution using LLM-generated realistic outputs."""
    
    def _make_tool_entry(self, doc, params_desc=""):
        """Create a tool entry matching the MCP_PARAMS_DICT schema."""
        return {
            "documentation": doc,
            "parameters": params_desc or "{}",
            "parameters_dict": {"required": [], "properties": {}}
        }
    
    def list_all_tools(self):
        """Return tool names+descriptions for the task decomposer."""
        docs = self.return_documentation()
        return {name: entry["documentation"] for name, entry in docs.items()}
    
    def return_documentation(self):
        return {
            # --- Tools matching brief_details.json (native tools) ---
            "weather_get_current_weather": self._make_tool_entry(
                "Get current weather for a location. Returns temperature, humidity, wind, conditions.",
                '{"type":"object","properties":{"location":{"type":"string","description":"City and country"}},"required":["location"]}'
            ),
            "flight_search": self._make_tool_entry(
                "Search for flights between airports.",
                '{"type":"object","properties":{"origin":{"type":"string"},"destination":{"type":"string"},"date":{"type":"string"}},"required":["origin","destination","date"]}'
            ),
            "hotel_search": self._make_tool_entry(
                "Search for hotels in a location.",
                '{"type":"object","properties":{"location":{"type":"string"},"check_in":{"type":"string"},"check_out":{"type":"string"}},"required":["location"]}'
            ),
            "restaurant_search": self._make_tool_entry(
                "Search for restaurants in a location by cuisine type.",
                '{"type":"object","properties":{"location":{"type":"string"},"cuisine":{"type":"string"}},"required":["location"]}'
            ),
            "slack_list_channels": self._make_tool_entry("List public Slack channels."),
            "slack_post_message": self._make_tool_entry(
                "Post a message to a Slack channel.",
                '{"type":"object","properties":{"channel_id":{"type":"string"},"text":{"type":"string"}},"required":["channel_id","text"]}'
            ),
            "quickchart_generate_chart": self._make_tool_entry(
                "Generate a chart image URL from chart configuration data.",
                '{"type":"object","properties":{"chart_config":{"type":"object"}},"required":["chart_config"]}'
            ),
            "perplexity_reason": self._make_tool_entry(
                "Reasoning engine powered by Perplexity AI. Can answer any general knowledge question, perform web searches, research topics, find information. Use this for ANY query that doesn't have a specific tool.",
                '{"type":"object","properties":{"query":{"type":"string","description":"The question or topic to research"}},"required":["query"]}'
            ),
            # --- Additional MCP tools for broader test coverage ---
            "weather_get_forecast": self._make_tool_entry(
                "Get weather forecast for a location for upcoming days.",
                '{"type":"object","properties":{"location":{"type":"string"},"days":{"type":"integer"}},"required":["location"]}'
            ),
            "GoogleMapsGeocode": self._make_tool_entry(
                "Geocode an address to latitude/longitude coordinates.",
                '{"type":"object","properties":{"address":{"type":"string"}},"required":["address"]}'
            ),
            "GoogleMapsTextSearch": self._make_tool_entry(
                "Search for places by text query. Returns names, addresses, ratings.",
                '{"type":"object","properties":{"query":{"type":"string"}},"required":["query"]}'
            ),
            "GoogleMapsNearbySearch": self._make_tool_entry(
                "Search for nearby places given a location and type.",
                '{"type":"object","properties":{"location":{"type":"string"},"type":{"type":"string"},"radius":{"type":"integer"}},"required":["location","type"]}'
            ),
            "GoogleMapsDirections": self._make_tool_entry(
                "Get directions between two locations. Returns distance, duration, steps.",
                '{"type":"object","properties":{"origin":{"type":"string"},"destination":{"type":"string"},"mode":{"type":"string"}},"required":["origin","destination"]}'
            ),
            "perplexity_ask": self._make_tool_entry(
                "Ask Perplexity AI for web search and research. Good for general knowledge, news, YouTube, GitHub, comparisons.",
                '{"type":"object","properties":{"query":{"type":"string"}},"required":["query"]}'
            ),
        }
    
    async def call_tool(self, tool_name, tool_args):
        """Simulates tool execution. Returns (success_bool, MCPSimulatedResponse)."""
        prompt = f"""You are a Tool Simulator. Generate a realistic JSON response for:
Tool: "{tool_name}"
Arguments: {json.dumps(tool_args) if isinstance(tool_args, dict) else tool_args}

Rules:
1. Return ONLY valid JSON (no markdown, no explanation).
2. Make it realistic with real-looking data and reasonable values.
3. Do NOT include any "error" keys in your response.
4. Include at least 3-5 relevant data fields.
5. If the tool is a search, return an array of results."""
        try:
            response = await client_async.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.7
            )
            result_str = response.choices[0].message.content.replace("```json", "").replace("```", "").strip()
            try:
                data = json.loads(result_str)
            except:
                data = {"result": result_str}
            
            return True, MCPSimulatedResponse(data, is_error=False)
        except Exception as e:
            return False, MCPSimulatedResponse({"simulation_error": str(e)}, is_error=True)


# ============================================================================
# Grading Functions
# ============================================================================

async def grade_blueprint(query, blueprint, criteria):
    """Grades the quality of a generated blueprint (plan quality metric)."""
    prompt = f"""
    You are a Blueprint Quality Judge.
    
    User Query: {query}
    Expected Criteria: {criteria}
    
    Generated Blueprint:
    {json.dumps(blueprint, indent=2)[:5000]}
    
    Grade the blueprint on these criteria (0-100 each):
    1. Tool Selection: Are the right tools chosen?
    2. Dependency Logic: Are step dependencies correct?
    3. Completeness: Does the plan cover all parts of the query?
    4. Efficiency: Is the plan reasonably efficient (parallelism, minimal steps)?
    
    Return JSON: {{"tool_selection": 0-100, "dependency_logic": 0-100, "completeness": 0-100, "efficiency": 0-100, "overall": 0-100, "pass": true/false, "reasoning": "..."}}
    """
    try:
        response = await client_async.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": prompt}],
            temperature=0
        )
        result_str = response.choices[0].message.content.replace("```json", "").replace("```", "").strip()
        return json.loads(result_str)
    except Exception as e:
        return {"overall": 0, "pass": False, "reasoning": f"Grading failed: {e}"}


async def grade_answer(query, answer, criteria):
    """Grades the quality of a final answer (answer accuracy metric)."""
    prompt = f"""
    You are an Answer Accuracy Judge.
    
    User Query: {query}
    Grade Criteria: {criteria}
    
    Final Answer:
    {json.dumps(answer, indent=2)[:5000]}
    
    Does this answer satisfy the criteria? Score 0-100.
    
    Return JSON: {{"score": 0-100, "pass": true/false, "reasoning": "..."}}
    """
    try:
        response = await client_async.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": prompt}],
            temperature=0
        )
        result_str = response.choices[0].message.content.replace("```json", "").replace("```", "").strip()
        return json.loads(result_str)
    except Exception as e:
        return {"score": 0, "pass": False, "reasoning": f"Grading failed: {e}"}


# ============================================================================
# Evaluation Runner
# ============================================================================

async def run_evaluation(mode="acpplus", use_voting=False, test_file="test_cases.json", limit=None):
    """Run evaluation on test cases."""
    
    # Load test cases
    with open(test_file, "r") as f:
        test_cases = json.load(f)
    
    # Apply limit if specified
    if limit:
        test_cases = test_cases[:limit]
    
    print(f"\n{'='*60}")
    print(f"ACP++ Evaluation — Mode: {mode.upper()} | Voting: {use_voting}")
    print(f"Test Cases: {len(test_cases)} | Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*60}\n")
    
    # Import ACP system
    from agent_context_protocol.acp_manager import ACP
    
    manager = SimulatedMCPToolManager()
    results = []
    
    for i, tc in enumerate(test_cases):
        print(f"\n{'─'*50}")
        print(f"[{i+1}/{len(test_cases)}] {tc['id']} ({tc['difficulty'].upper()}): {tc['query'][:80]}...")
        print(f"{'─'*50}")
        
        start_time = time.time()
        
        try:
            acp = ACP(mcp_tool_manager=manager)
            
            # Phase 1: Generate blueprint
            execution_blueprint = await acp.initialise(tc['query'])
            
            # Grade the blueprint
            blueprint_grade = await grade_blueprint(tc['query'], execution_blueprint, tc['grade_criteria'])
            
            # Phase 2: Execute (with or without voting)
            final_answer = {}
            if use_voting:
                result = await acp.run_with_voting(tc['query'], num_votes=3)
                final_answer = result.get("answer", {}) if result else {}
            else:
                async for group_id in acp.run(tc['query'], execution_blueprint):
                    pass
                # Collect results
                if acp.communication_manager:
                    for agent_id, agent in acp.communication_manager.agents.items():
                        try:
                            final_answer[agent_id] = str(agent.get_results())[:2000]
                        except:
                            final_answer[agent_id] = "No results"
            
            # Grade the final answer
            answer_grade = await grade_answer(tc['query'], final_answer, tc['grade_criteria'])
            
            elapsed = time.time() - start_time
            
            result = {
                "id": tc['id'],
                "difficulty": tc['difficulty'],
                "category": tc['category'],
                "query": tc['query'],
                "blueprint_score": blueprint_grade.get("overall", 0),
                "blueprint_pass": blueprint_grade.get("pass", False),
                "answer_score": answer_grade.get("score", 0),
                "answer_pass": answer_grade.get("pass", False),
                "time_seconds": round(elapsed, 1),
                "reasoning": answer_grade.get("reasoning", ""),
            }
            
            status = "✅" if result["answer_pass"] else "❌"
            print(f"  {status} Blueprint: {result['blueprint_score']}/100 | Answer: {result['answer_score']}/100 | Time: {result['time_seconds']}s")
            
        except Exception as e:
            elapsed = time.time() - start_time
            result = {
                "id": tc['id'],
                "difficulty": tc['difficulty'],
                "category": tc['category'],
                "query": tc['query'],
                "blueprint_score": 0,
                "blueprint_pass": False,
                "answer_score": 0,
                "answer_pass": False,
                "time_seconds": round(elapsed, 1),
                "reasoning": f"Pipeline crashed: {e}",
            }
            print(f"  💥 CRASH: {e}")
        
        results.append(result)
    
    # Save results
    output_file = f"eval_results_{mode}{'_voting' if use_voting else ''}.json"
    with open(output_file, "w") as f:
        json.dump(results, f, indent=2)
    
    # Print summary
    print_summary(results, mode, use_voting)
    
    return results


def print_summary(results, mode, use_voting):
    """Print a formatted summary of evaluation results."""
    
    print(f"\n{'='*60}")
    print(f"EVALUATION SUMMARY — {mode.upper()} {'+ VOTING' if use_voting else ''}")
    print(f"{'='*60}\n")
    
    # Overall metrics
    total = len(results)
    bp_pass = sum(1 for r in results if r['blueprint_pass'])
    ans_pass = sum(1 for r in results if r['answer_pass'])
    avg_bp = sum(r['blueprint_score'] for r in results) / total if total else 0
    avg_ans = sum(r['answer_score'] for r in results) / total if total else 0
    avg_time = sum(r['time_seconds'] for r in results) / total if total else 0
    
    print(f"  Total Test Cases:     {total}")
    print(f"  Blueprint Pass Rate:  {bp_pass}/{total} ({100*bp_pass/total:.1f}%)")
    print(f"  Answer Pass Rate:     {ans_pass}/{total} ({100*ans_pass/total:.1f}%)")
    print(f"  Avg Blueprint Score:  {avg_bp:.1f}/100")
    print(f"  Avg Answer Score:     {avg_ans:.1f}/100")
    print(f"  Avg Time per Task:    {avg_time:.1f}s")
    
    # Per-difficulty breakdown
    print(f"\n  {'Difficulty':<12} {'Count':<8} {'BP Pass':<10} {'Ans Pass':<10} {'Avg BP':<10} {'Avg Ans':<10}")
    print(f"  {'─'*58}")
    
    for diff in ['easy', 'medium', 'hard']:
        d_results = [r for r in results if r['difficulty'] == diff]
        if not d_results:
            continue
        d_total = len(d_results)
        d_bp = sum(1 for r in d_results if r['blueprint_pass'])
        d_ans = sum(1 for r in d_results if r['answer_pass'])
        d_avg_bp = sum(r['blueprint_score'] for r in d_results) / d_total
        d_avg_ans = sum(r['answer_score'] for r in d_results) / d_total
        print(f"  {diff.upper():<12} {d_total:<8} {d_bp}/{d_total} ({100*d_bp/d_total:.0f}%)  {d_ans}/{d_total} ({100*d_ans/d_total:.0f}%)  {d_avg_bp:<10.1f} {d_avg_ans:<10.1f}")
    
    print()


def compare_results(baseline_file, acpplus_file):
    """Compare baseline vs ACP++ results side-by-side."""
    
    with open(baseline_file, "r") as f:
        baseline = json.load(f)
    with open(acpplus_file, "r") as f:
        acpplus = json.load(f)
    
    print(f"\n{'='*70}")
    print(f"A/B COMPARISON: BASELINE vs ACP++")
    print(f"{'='*70}\n")
    
    # Align by test case ID
    baseline_map = {r['id']: r for r in baseline}
    acpplus_map = {r['id']: r for r in acpplus}
    
    all_ids = sorted(set(list(baseline_map.keys()) + list(acpplus_map.keys())))
    
    improvements = 0
    regressions = 0
    unchanged = 0
    
    print(f"  {'ID':<6} {'Diff':<8} {'Baseline':<12} {'ACP++':<12} {'Delta':<10}")
    print(f"  {'─'*46}")
    
    for test_id in all_ids:
        b = baseline_map.get(test_id, {})
        a = acpplus_map.get(test_id, {})
        
        b_score = b.get('answer_score', 0)
        a_score = a.get('answer_score', 0)
        delta = a_score - b_score
        
        if delta > 5:
            improvements += 1
            marker = "📈"
        elif delta < -5:
            regressions += 1
            marker = "📉"
        else:
            unchanged += 1
            marker = "  "
        
        diff = b.get('difficulty', a.get('difficulty', '?'))
        print(f"  {test_id:<6} {diff:<8} {b_score:<12} {a_score:<12} {delta:+.0f} {marker}")
    
    # Summary
    b_avg = sum(r.get('answer_score', 0) for r in baseline) / len(baseline) if baseline else 0
    a_avg = sum(r.get('answer_score', 0) for r in acpplus) / len(acpplus) if acpplus else 0
    
    print(f"\n  {'─'*46}")
    print(f"  AVG SCORE:   Baseline: {b_avg:.1f}  |  ACP++: {a_avg:.1f}  |  Delta: {a_avg - b_avg:+.1f}")
    print(f"  Improvements: {improvements} | Regressions: {regressions} | Unchanged: {unchanged}")
    print()


# ============================================================================
# CLI Entry Point
# ============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ACP++ Evaluation Harness")
    parser.add_argument("--mode", choices=["baseline", "acpplus"], default="acpplus", help="Evaluation mode")
    parser.add_argument("--voting", action="store_true", help="Enable majority voting (3x runs)")
    parser.add_argument("--compare", action="store_true", help="Compare baseline vs ACP++ results")
    parser.add_argument("--test-file", default="test_cases.json", help="Path to test cases JSON")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of test cases to run")
    
    args = parser.parse_args()
    
    if args.compare:
        compare_results("eval_results_baseline.json", "eval_results_acpplus.json")
    else:
        asyncio.run(run_evaluation(
            mode=args.mode,
            use_voting=args.voting,
            test_file=args.test_file,
            limit=args.limit,
        ))
