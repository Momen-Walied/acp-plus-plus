"""
ReAct Agent Evaluation on AssistantBench
=========================================
Simple, fast evaluation using the ReAct agent instead of the DAG compiler.

Usage:
    python evaluate_react.py --limit 5
    python evaluate_react.py --limit 5 --difficulty Hard
    python evaluate_react.py  # All tasks
"""

import asyncio
import json
import time
import argparse
import os
import re
import math
import string
from datetime import datetime
from collections import Counter
from typing import List, Optional

from openai import AsyncOpenAI

# Load API key
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise ValueError("OPENAI_API_KEY not set. Run: export OPENAI_API_KEY='your-key'")

client_async = AsyncOpenAI(api_key=api_key)


# ============================================================================
# Data Loading (reused from evaluate_assistant_bench.py)
# ============================================================================

def load_assistant_bench(filepath: str, difficulty: Optional[str] = None) -> list:
    tasks = []
    with open(filepath, "r") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            
            task_difficulty = d.get("difficulty", "Unknown")
            if difficulty and task_difficulty.lower() != difficulty.lower():
                continue
            
            tasks.append({
                "id": d["id"][:8],
                "full_id": d["id"],
                "task": d["task"],
                "gold_answer": d.get("answer", ""),
                "difficulty": task_difficulty,
            })
    return tasks


# ============================================================================
# Scoring (official AssistantBench methodology)
# ============================================================================

def normalize_text(text: str) -> str:
    text = text.lower().strip()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return " ".join(text.split())

def tokenize(text: str) -> List[str]:
    return normalize_text(text).split()

def compute_f1(prediction: str, gold: str) -> float:
    pred_tokens = tokenize(prediction)
    gold_tokens = tokenize(gold)
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_common = sum(common.values())
    if num_common == 0:
        return 0.0
    precision = num_common / len(pred_tokens)
    recall = num_common / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)

def compute_number_score(prediction: str, gold: str) -> float:
    try:
        pred_num = float(re.sub(r"[^\d.\-]", "", prediction))
        gold_num = float(re.sub(r"[^\d.\-]", "", gold))
    except (ValueError, TypeError):
        return 0.0
    if gold_num == 0 and pred_num == 0:
        return 1.0
    if gold_num == 0 or pred_num == 0:
        return 0.0
    try:
        log_diff = abs(math.log10(abs(pred_num) / abs(gold_num)))
        score = max(0.0, 1.0 - log_diff)
    except (ValueError, ZeroDivisionError):
        score = 0.0
    if (pred_num > 0) != (gold_num > 0):
        score *= 0.5
    return score

def is_numeric(text: str) -> bool:
    cleaned = re.sub(r"[^\d.\-,%$€£]", "", text.strip())
    try:
        float(cleaned.replace(",", "").replace("%", "").replace("$", ""))
        return True
    except ValueError:
        return False

def is_list_answer(text: str) -> bool:
    return "\n" in text.strip()

def compute_list_f1(prediction: str, gold: str) -> float:
    gold_items = [item.strip() for item in gold.strip().split("\n") if item.strip()]
    if not gold_items:
        return 1.0 if not prediction.strip() else 0.0
    pred_text = prediction.strip()
    item_scores = [compute_f1(pred_text, gold_item) for gold_item in gold_items]
    return sum(item_scores) / len(item_scores)

def score_answer(prediction: str, gold: str) -> dict:
    if not prediction or not prediction.strip():
        return {"f1": 0.0, "accuracy": 0, "answer_type": "empty"}
    if prediction.strip().upper() in ["UNANSWERABLE", "NO_EVIDENCE_FOUND"]:
        return {"f1": 0.0, "accuracy": 0, "answer_type": "unanswerable"}
    if is_numeric(gold) and not is_list_answer(gold):
        f1 = compute_number_score(prediction, gold)
        answer_type = "number"
    elif is_list_answer(gold):
        f1 = compute_list_f1(prediction, gold)
        answer_type = "list"
    else:
        f1 = compute_f1(prediction, gold)
        answer_type = "string"
    return {"f1": round(f1, 4), "accuracy": 1 if f1 >= 0.5 else 0, "answer_type": answer_type}


# ============================================================================
# MCP Tool Manager Setup
# ============================================================================

async def setup_tools():
    """Initialize real MCP tools from config.yml."""
    from agent_context_protocol.mcp_node import MCPToolManager
    
    tool_manager = MCPToolManager()
    await tool_manager.load_from_config("config.yml")
    
    # Build tools dictionary for the ReAct agent
    tools_dict = {}
    for tool_name, server_client in tool_manager.tool_to_server.items():
        tool_info = server_client.tools.get(tool_name, {})
        tools_dict[tool_name] = {
            "description": tool_info.get("description", ""),
            "input_schema": tool_info.get("inputSchema", {}),
            "server_name": server_client.name,
        }
    
    tool_manager.tools_dict = tools_dict
    print(f"  🔌 Loaded {len(tools_dict)} tools: {', '.join(tools_dict.keys())}")
    return tool_manager


# ============================================================================
# Main Evaluation
# ============================================================================

async def run_evaluation(
    test_file: str = "assistant_bench_v1.0_dev.jsonl",
    limit: Optional[int] = None,
    difficulty: Optional[str] = None,
    max_steps: int = 10,
):
    """Run evaluation using the ReAct agent."""
    
    tasks = load_assistant_bench(test_file, difficulty=difficulty)
    if not tasks:
        print(f"❌ No tasks loaded from {test_file}")
        return
    if limit:
        tasks = tasks[:limit]
    
    print(f"\n{'='*70}")
    print(f"ReAct Agent Evaluation — ACP++ v2")
    print(f"Tasks: {len(tasks)} | Max steps: {max_steps}")
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*70}")
    
    # Setup MCP tools
    tool_manager = await setup_tools()
    
    # Import ReAct agent
    from acp_react_agent import ACPReActAgent
    
    results = []
    total_start = time.time()
    
    for i, task in enumerate(tasks):
        print(f"\n{'─'*65}")
        print(f"[{i+1}/{len(tasks)}] {task['id']} ({task['difficulty']})")
        print(f"  Q: {task['task'][:100]}")
        print(f"  Gold: {task['gold_answer'][:100]}")
        print(f"{'─'*65}")
        
        # Create fresh agent per task
        agent = ACPReActAgent(
            tool_manager=tool_manager,
            model="gpt-4o",
            max_steps=max_steps,
        )
        
        task_start = time.time()
        
        try:
            result = await agent.solve(task["task"])
            answer = result.get("answer", "UNANSWERABLE")
            
        except Exception as e:
            print(f"  ❌ Agent error: {e}")
            import traceback
            traceback.print_exc()
            answer = "UNANSWERABLE"
            result = {"answer": answer, "steps": 0, "llm_calls": 0, "tool_calls": 0, "total_tokens": 0, "elapsed_seconds": 0}
        
        task_elapsed = time.time() - task_start
        
        # Score
        scores = score_answer(answer, task["gold_answer"])
        
        print(f"\n  📊 Result:")
        print(f"     Answer:   {answer[:150]}")
        print(f"     Gold:     {task['gold_answer'][:150]}")
        print(f"     F1:       {scores['f1']:.3f}")
        print(f"     Accuracy: {scores['accuracy']}")
        print(f"     Type:     {scores['answer_type']}")
        print(f"     Steps:    {result.get('steps', 0)}")
        print(f"     LLM calls: {result.get('llm_calls', 0)}")
        print(f"     Tool calls: {result.get('tool_calls', 0)}")
        print(f"     Tokens:   {result.get('total_tokens', 0):,}")
        print(f"     Time:     {task_elapsed:.1f}s")
        
        results.append({
            "task_id": task["id"],
            "difficulty": task["difficulty"],
            "query": task["task"],
            "gold_answer": task["gold_answer"],
            "predicted_answer": answer,
            "f1": scores["f1"],
            "accuracy": scores["accuracy"],
            "answer_type": scores["answer_type"],
            "steps": result.get("steps", 0),
            "llm_calls": result.get("llm_calls", 0),
            "tool_calls": result.get("tool_calls", 0),
            "total_tokens": result.get("total_tokens", 0),
            "elapsed_seconds": round(task_elapsed, 1),
        })
        
        # Rate limit cooldown — wait 15s between tasks to stay under 30K TPM
        if i < len(tasks) - 1:
            print(f"\n  ⏳ Cooldown 15s (rate limit protection)...")
            await asyncio.sleep(15)
    
    total_elapsed = time.time() - total_start
    
    # Summary
    avg_f1 = sum(r["f1"] for r in results) / len(results) if results else 0
    avg_acc = sum(r["accuracy"] for r in results) / len(results) if results else 0
    total_tokens = sum(r["total_tokens"] for r in results)
    total_llm_calls = sum(r["llm_calls"] for r in results)
    total_tool_calls = sum(r["tool_calls"] for r in results)
    
    print(f"\n{'='*70}")
    print(f"FINAL RESULTS — ReAct Agent (ACP++ v2)")
    print(f"{'='*70}")
    print(f"  Tasks:         {len(results)}")
    print(f"  Avg F1:        {avg_f1:.4f}")
    print(f"  Accuracy:      {avg_acc:.2%}")
    print(f"  Total tokens:  {total_tokens:,}")
    print(f"  Total LLM:     {total_llm_calls} calls")
    print(f"  Total tools:   {total_tool_calls} calls")
    print(f"  Total time:    {total_elapsed:.1f}s")
    print(f"  Avg time/task: {total_elapsed/len(results):.1f}s")
    print()
    
    # Per-task summary
    print(f"  {'Task':<10} {'Diff':<10} {'F1':<8} {'Acc':<6} {'Steps':<7} {'LLM':<6} {'Tools':<7} {'Tokens':<10}")
    print(f"  {'─'*64}")
    for r in results:
        print(f"  {r['task_id']:<10} {r['difficulty']:<10} {r['f1']:<8.3f} {r['accuracy']:<6} {r['steps']:<7} {r['llm_calls']:<6} {r['tool_calls']:<7} {r['total_tokens']:<10,}")
    
    # Compare with paper
    print(f"\n  📈 vs Paper (ACP+Domain GPT-4o): 28.3% accuracy, ~30-50 LLM calls/task")
    print(f"  📈 Our result: {avg_acc:.1%} accuracy, {total_llm_calls/len(results):.1f} LLM calls/task")
    
    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = f"react_results_{timestamp}.json"
    with open(output_file, "w") as f:
        json.dump({
            "summary": {
                "avg_f1": avg_f1,
                "accuracy": avg_acc,
                "total_tokens": total_tokens,
                "total_llm_calls": total_llm_calls,
                "total_tool_calls": total_tool_calls,
                "total_time": total_elapsed,
                "tasks_count": len(results),
            },
            "results": results,
        }, f, indent=2)
    print(f"\n  💾 Results saved to {output_file}")
    
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ReAct Agent Evaluation")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of tasks")
    parser.add_argument("--difficulty", type=str, default=None, help="Filter by difficulty")
    parser.add_argument("--max-steps", type=int, default=10, help="Max ReAct steps per task")
    parser.add_argument("--test-file", type=str, default="assistant_bench_v1.0_dev.jsonl")
    args = parser.parse_args()
    
    asyncio.run(run_evaluation(
        test_file=args.test_file,
        limit=args.limit,
        difficulty=args.difficulty,
        max_steps=args.max_steps,
    ))
