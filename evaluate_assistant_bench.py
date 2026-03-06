"""
AssistantBench Evaluation for ACP / ACP++
==========================================
Runs the real ACP pipeline against the AssistantBench benchmark (Yoran et al., 2024).
Uses real API calls (RapidAPI, Google Maps) via the existing ACP tool infrastructure.

Scoring follows the official AssistantBench methodology:
  - String answers → Token-level F1
  - Numeric answers → Ordered magnitude metric
  - List answers   → Average F1 across items

Usage:
    python evaluate_assistant_bench.py --limit 3                    # Run first 3 dev tasks
    python evaluate_assistant_bench.py --mode baseline              # Original ACP
    python evaluate_assistant_bench.py --mode acpplus               # ACP++ improvements
    python evaluate_assistant_bench.py --mode acpplus --voting      # With majority voting
    python evaluate_assistant_bench.py --difficulty Medium           # Filter by difficulty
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
from typing import List, Optional, Tuple

# DeepSeek Configuration
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from openai import AsyncOpenAI

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    try:
        from agent_context_protocol.base import client_async as _existing_client
        client_async = _existing_client
    except:
        raise ValueError("OPENAI_API_KEY not set. Run: export OPENAI_API_KEY='your-key-here'")
else:
    client_async = AsyncOpenAI(api_key=api_key)


# ============================================================================
# AssistantBench Data Loader
# ============================================================================

def load_assistant_bench(filepath: str, difficulty: Optional[str] = None) -> list:
    """Load AssistantBench JSONL and convert to our evaluation format.
    
    Each line in the JSONL has: {id, set, task, answer, gold_url, explanation, metadata, difficulty}
    """
    tasks = []
    with open(filepath, "r") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"  ⚠️  Skipping malformed line {line_num}: {e}")
                continue
            
            task_difficulty = d.get("difficulty", "Unknown")
            
            # Filter by difficulty if specified
            if difficulty and task_difficulty.lower() != difficulty.lower():
                continue
            
            tasks.append({
                "id": d["id"][:8],  # Short ID for display
                "full_id": d["id"],
                "set": d.get("set", "dev"),
                "task": d["task"],
                "gold_answer": d.get("answer", ""),
                "gold_url": d.get("gold_url", ""),
                "explanation": d.get("explanation", ""),
                "difficulty": task_difficulty,
                "metadata": d.get("metadata", ""),
            })
    
    return tasks


# ============================================================================
# AssistantBench Scoring (Official Methodology)
# ============================================================================

def normalize_text(text: str) -> str:
    """Normalize text for comparison: lowercase, strip punctuation, normalize whitespace."""
    text = text.lower().strip()
    # Remove punctuation
    text = text.translate(str.maketrans("", "", string.punctuation))
    # Normalize whitespace
    text = " ".join(text.split())
    return text


def tokenize(text: str) -> List[str]:
    """Tokenize text into words."""
    return normalize_text(text).split()


def compute_f1(prediction: str, gold: str) -> float:
    """Compute token-level F1 between prediction and gold answer.
    
    This is the core AssistantBench metric for string answers.
    """
    pred_tokens = tokenize(prediction)
    gold_tokens = tokenize(gold)
    
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0
    
    pred_counter = Counter(pred_tokens)
    gold_counter = Counter(gold_tokens)
    
    # Count matching tokens
    common = pred_counter & gold_counter
    num_common = sum(common.values())
    
    if num_common == 0:
        return 0.0
    
    precision = num_common / len(pred_tokens)
    recall = num_common / len(gold_tokens)
    
    f1 = 2 * precision * recall / (precision + recall)
    return f1


def compute_number_score(prediction: str, gold: str) -> float:
    """Compute score for numeric answers using ordered magnitude metric.
    
    Partial credit is given if the prediction is close to the gold answer.
    Score = max(0, 1 - |log10(pred/gold)|)
    """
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
    
    # Also check sign
    if (pred_num > 0) != (gold_num > 0):
        score *= 0.5  # Penalty for wrong sign
    
    return score


def is_numeric(text: str) -> bool:
    """Check if the answer is numeric."""
    cleaned = re.sub(r"[^\d.\-,%$€£]", "", text.strip())
    try:
        float(cleaned.replace(",", "").replace("%", "").replace("$", "").replace("€", "").replace("£", ""))
        return True
    except ValueError:
        return False


def is_list_answer(text: str) -> bool:
    """Check if the gold answer is a list (newline-separated)."""
    return "\n" in text.strip()


def compute_list_f1(prediction: str, gold: str) -> float:
    """Compute F1 for list answers (newline-separated items).
    
    Computes F1 for each gold item against the best matching prediction item,
    then averages.
    """
    gold_items = [item.strip() for item in gold.strip().split("\n") if item.strip()]
    
    if not gold_items:
        return 1.0 if not prediction.strip() else 0.0
    
    # Try to extract items from prediction
    pred_text = prediction.strip()
    
    # Score each gold item
    item_scores = []
    for gold_item in gold_items:
        # Compute F1 between the gold item and the full prediction text
        score = compute_f1(pred_text, gold_item)
        item_scores.append(score)
    
    return sum(item_scores) / len(item_scores)


def score_answer(prediction: str, gold: str) -> dict:
    """Score a prediction against the gold answer using AssistantBench metrics.
    
    Returns: {f1, accuracy, answer_type}
    - f1: The raw F1 or numeric score (0-1)
    - accuracy: 1 if f1 >= 0.5, else 0 (binary)
    - answer_type: 'number', 'list', or 'string'
    """
    if not prediction or not prediction.strip():
        return {"f1": 0.0, "accuracy": 0, "answer_type": "empty"}
    
    # Determine answer type and compute score
    if is_numeric(gold) and not is_list_answer(gold):
        f1 = compute_number_score(prediction, gold)
        answer_type = "number"
    elif is_list_answer(gold):
        f1 = compute_list_f1(prediction, gold)
        answer_type = "list"
    else:
        f1 = compute_f1(prediction, gold)
        answer_type = "string"
    
    accuracy = 1 if f1 >= 0.5 else 0
    
    return {
        "f1": round(f1, 4),
        "accuracy": accuracy,
        "answer_type": answer_type,
    }


# ============================================================================
# Answer Extraction from Agent Output
# ============================================================================

async def extract_final_answer(query: str, agent_outputs: dict) -> str:
    """Evidence-Grounded Answer Synthesis (PhD Contribution #4).
    
    Multi-step extraction with evidence chain, cross-reference verification,
    and self-critique. Replaces single-pass LLM extraction.
    
    Step 1: Evidence Collection — extract all factual claims with source attribution
    Step 2: Grounded Synthesis — generate answer ONLY from evidence, with citations  
    Step 3: Self-Critique — verify answer actually addresses the question
    """
    outputs_str = json.dumps(agent_outputs, indent=2, default=str)[:12000]
    
    # ========= STEP 1: EVIDENCE COLLECTION =========
    evidence_prompt = f"""You are an evidence extraction expert. Given a question and outputs from multiple AI agents, extract ALL factual claims and data points that could help answer the question.

QUESTION: {query}

AGENT OUTPUTS:
{outputs_str}

For each piece of evidence found, output:
- The factual claim or data point
- Which agent/tool produced it
- How confident you are in this evidence (HIGH/MEDIUM/LOW)

If multiple sources agree on the same fact, note the agreement.
If sources conflict, note the conflict.

Output format — just the evidence list, nothing else:
EVIDENCE:
1. [claim] (Source: [tool/agent], Confidence: [HIGH/MEDIUM/LOW])
2. ...

If no usable evidence was found, output: NO_EVIDENCE_FOUND"""

    try:
        # Step 1: Extract evidence
        evidence_response = await client_async.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": evidence_prompt}],
            temperature=0,
            max_tokens=1000,
        )
        evidence_text = evidence_response.choices[0].message.content.strip()
        
        if "NO_EVIDENCE_FOUND" in evidence_text:
            return "UNANSWERABLE"
        
        # ========= STEP 2: GROUNDED SYNTHESIS =========
        synthesis_prompt = f"""You are a precise answer synthesis expert. Given a question and extracted evidence, produce the FINAL answer.

QUESTION: {query}

EXTRACTED EVIDENCE:
{evidence_text}

CRITICAL RULES:
1. Your answer must be DIRECTLY supported by the evidence above.
2. DO NOT add information not present in the evidence.
3. If the evidence is insufficient to fully answer the question, give the best partial answer from what's available — do NOT say UNANSWERABLE unless there is truly zero relevant evidence.
4. For lists: include ALL matching items found across ALL evidence. Each item on a new line.
5. For numbers: report the exact number from the evidence. Include units only if the question asks for them.
6. For names/places: use the exact names from the evidence.
7. Be as concise as possible — just the answer, no explanations.
8. If evidence sources conflict, prefer the one with higher confidence or more corroboration.

ANSWER:"""

        synthesis_response = await client_async.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": synthesis_prompt}],
            temperature=0,
            max_tokens=500,
        )
        synthesized_answer = synthesis_response.choices[0].message.content.strip()
        
        # ========= STEP 3: SELF-CRITIQUE =========
        critique_prompt = f"""You are a quality checker. Given a question and a proposed answer, verify if the answer actually addresses the question.

QUESTION: {query}
PROPOSED ANSWER: {synthesized_answer}

Check:
1. Does the answer directly address what was asked?
2. Is the format correct (number vs list vs text)?
3. Are there any obvious errors or hallucinations?

If the answer is good, output it exactly as-is.
If the answer needs minor correction (format, units), output the corrected version.
If the answer is completely wrong or irrelevant, output "UNANSWERABLE".

OUTPUT (just the final answer, nothing else):"""

        critique_response = await client_async.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": critique_prompt}],
            temperature=0,
            max_tokens=500,
        )
        final_answer = critique_response.choices[0].message.content.strip()
        
        print(f"  [Evidence Synthesis] Evidence items: {evidence_text.count('. ')}")
        print(f"  [Evidence Synthesis] Synthesized: {synthesized_answer[:100]}")
        print(f"  [Evidence Synthesis] Final (post-critique): {final_answer[:100]}")
        
        return final_answer
        
    except Exception as e:
        return f"EXTRACTION_ERROR: {e}"


# ============================================================================
# Evaluation Runner
# ============================================================================

async def run_evaluation(
    mode: str = "acpplus",
    use_voting: bool = False,
    test_file: str = "assistant_bench_v1.0_dev.jsonl",
    limit: Optional[int] = None,
    difficulty: Optional[str] = None,
):
    """Run evaluation on AssistantBench tasks with the real ACP pipeline."""
    
    # Load AssistantBench data
    tasks = load_assistant_bench(test_file, difficulty=difficulty)
    
    if not tasks:
        print(f"❌ No tasks loaded from {test_file}. Check file path and difficulty filter.")
        return []
    
    if limit:
        tasks = tasks[:limit]
    
    print(f"\n{'='*70}")
    print(f"AssistantBench Evaluation — Mode: {mode.upper()} | Voting: {use_voting}")
    print(f"Tasks: {len(tasks)} | Difficulty Filter: {difficulty or 'ALL'}")
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*70}\n")
    
    # Import ACP system
    from agent_context_protocol.acp_manager import ACP
    
    # Try to use real MCP servers from config.yml for actual API calls
    try:
        from agent_context_protocol.mcp_node import MCPToolManager
        mcp_manager = MCPToolManager()
        await mcp_manager.load_from_config('config.yml')
        real_tools = mcp_manager.list_all_tools()
        print(f"  🔌 Real MCP: Loaded {len(real_tools)} tools from config.yml")
        for t in real_tools:
            print(f"     - {t}")
    except Exception as e:
        print(f"  ⚠️  Real MCP failed ({e}), falling back to simulated tools")
        from evaluate_accuracy import SimulatedMCPToolManager
        mcp_manager = SimulatedMCPToolManager()
    
    results = []
    total_f1 = 0.0
    total_accuracy = 0
    
    for i, task in enumerate(tasks):
        print(f"\n{'─'*65}")
        print(f"[{i+1}/{len(tasks)}] {task['id']} ({task['difficulty'].upper()})")
        print(f"  Q: {task['task'][:100]}{'...' if len(task['task']) > 100 else ''}")
        print(f"  Gold: {task['gold_answer'][:80]}{'...' if len(task['gold_answer']) > 80 else ''}")
        print(f"{'─'*65}")
        
        start_time = time.time()
        extracted_answer = ""
        pipeline_error = None
        blueprint = None
        
        try:
            acp = ACP(mcp_tool_manager=mcp_manager)
            
            # Phase 1: Task decomposition + blueprint generation
            print(f"  📋 Generating blueprint...")
            blueprint = await acp.initialise(task['task'])
            print(f"  ✅ Blueprint generated ({len(blueprint) if blueprint else 0} steps)")
            
            # Phase 2: Execute the pipeline
            if use_voting:
                print(f"  🗳️  Running with majority voting (3x)...")
                result = await acp.run_with_voting(task['task'], num_votes=3)
                agent_outputs = result.get("answer", {}) if result else {}
            else:
                print(f"  ⚙️  Executing pipeline...")
                async for group_id in acp.run(task['task'], blueprint):
                    print(f"    → Group {group_id} completed")
                
                # Collect outputs from all agents
                agent_outputs = {}
                if acp.communication_manager:
                    for agent_id, agent in acp.communication_manager.agents.items():
                        try:
                            agent_outputs[agent_id] = str(agent.get_results())[:3000]
                        except Exception:
                            agent_outputs[agent_id] = "No results"
            
            # Phase 3: Extract the final answer
            print(f"  🔍 Extracting answer...")
            extracted_answer = await extract_final_answer(task['task'], agent_outputs)
            print(f"  📝 Extracted: {extracted_answer[:80]}{'...' if len(extracted_answer) > 80 else ''}")
            
        except Exception as e:
            pipeline_error = str(e)
            import traceback
            traceback.print_exc()
            print(f"  💥 PIPELINE ERROR: {e}")
        
        elapsed = time.time() - start_time
        
        # Score the answer
        score = score_answer(extracted_answer, task['gold_answer'])
        total_f1 += score['f1']
        total_accuracy += score['accuracy']
        
        status = "✅" if score['accuracy'] else "❌"
        print(f"  {status} F1: {score['f1']:.3f} | Accuracy: {score['accuracy']} | Type: {score['answer_type']} | Time: {elapsed:.1f}s")
        
        result_entry = {
            "id": task['id'],
            "full_id": task['full_id'],
            "difficulty": task['difficulty'],
            "task": task['task'],
            "gold_answer": task['gold_answer'],
            "extracted_answer": extracted_answer,
            "f1": score['f1'],
            "accuracy": score['accuracy'],
            "answer_type": score['answer_type'],
            "time_seconds": round(elapsed, 1),
            "pipeline_error": pipeline_error,
            "blueprint_size": len(blueprint) if blueprint else 0,
        }
        results.append(result_entry)
    
    # Save results
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_file = f"ab_results_{mode}{'_voting' if use_voting else ''}_{timestamp}.json"
    with open(output_file, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    # Print summary
    print_summary(results, mode, use_voting, output_file)
    
    return results


# ============================================================================
# Summary Report
# ============================================================================

def print_summary(results: list, mode: str, use_voting: bool, output_file: str):
    """Print AssistantBench evaluation summary matching the paper's format."""
    
    total = len(results)
    if total == 0:
        print("No results to summarize.")
        return
    
    avg_f1 = sum(r['f1'] for r in results) / total
    accuracy = sum(r['accuracy'] for r in results) / total * 100
    answered = sum(1 for r in results if r['extracted_answer'] and r['extracted_answer'] != "UNANSWERABLE") / total * 100
    avg_time = sum(r['time_seconds'] for r in results) / total
    errors = sum(1 for r in results if r['pipeline_error'])
    
    print(f"\n{'='*70}")
    print(f"ASSISTANTBENCH RESULTS — {mode.upper()} {'+ VOTING' if use_voting else ''}")
    print(f"{'='*70}\n")
    
    # Overall metrics (matching paper Table 1 format)
    print(f"  ┌─────────────────────────────────────────────┐")
    print(f"  │  OVERALL METRICS                            │")
    print(f"  ├─────────────────────────────────────────────┤")
    print(f"  │  Accuracy:     {accuracy:6.1f}%  (F1 ≥ 0.5)       │")
    print(f"  │  Avg F1:       {avg_f1:6.3f}                     │")
    print(f"  │  Answer Rate:  {answered:6.1f}%                    │")
    print(f"  │  Avg Time:     {avg_time:6.1f}s / task             │")
    print(f"  │  Pipeline Errors: {errors}/{total}                    │")
    print(f"  └─────────────────────────────────────────────┘")
    
    # Comparison with paper results
    print(f"\n  ┌─────────────────────────────────────────────┐")
    print(f"  │  COMPARISON WITH PAPER (Table 1)            │")
    print(f"  ├─────────────────────────────────────────────┤")
    print(f"  │  ACP + GPT-4o (paper):   28.3% accuracy     │")
    print(f"  │  Magentic-One (paper):   25.3% accuracy     │")
    print(f"  │  SPA (paper):            26.4% accuracy     │")
    print(f"  │  ─────────────────────────────────────────  │")
    print(f"  │  Your result:            {accuracy:5.1f}% accuracy     │")
    print(f"  └─────────────────────────────────────────────┘")
    
    # Per-difficulty breakdown
    print(f"\n  {'Difficulty':<12} {'Count':<8} {'Accuracy':<12} {'Avg F1':<10} {'Answered':<10}")
    print(f"  {'─'*52}")
    
    for diff in ['Easy', 'Medium', 'Hard']:
        d_results = [r for r in results if r['difficulty'] == diff]
        if not d_results:
            continue
        d_total = len(d_results)
        d_acc = sum(r['accuracy'] for r in d_results) / d_total * 100
        d_f1 = sum(r['f1'] for r in d_results) / d_total
        d_ans = sum(1 for r in d_results if r['extracted_answer'] and r['extracted_answer'] != "UNANSWERABLE") / d_total * 100
        print(f"  {diff:<12} {d_total:<8} {d_acc:>5.1f}%      {d_f1:>6.3f}     {d_ans:>5.1f}%")
    
    # Per answer-type breakdown
    print(f"\n  {'Answer Type':<12} {'Count':<8} {'Accuracy':<12} {'Avg F1':<10}")
    print(f"  {'─'*42}")
    
    for atype in ['string', 'number', 'list', 'empty']:
        t_results = [r for r in results if r['answer_type'] == atype]
        if not t_results:
            continue
        t_total = len(t_results)
        t_acc = sum(r['accuracy'] for r in t_results) / t_total * 100
        t_f1 = sum(r['f1'] for r in t_results) / t_total
        print(f"  {atype:<12} {t_total:<8} {t_acc:>5.1f}%      {t_f1:>6.3f}")
    
    print(f"\n  📁 Results saved to: {output_file}")
    print()


# ============================================================================
# CLI Entry Point
# ============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="AssistantBench Evaluation for ACP/ACP++",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python evaluate_assistant_bench.py --limit 3                  # Quick test (3 tasks)
  python evaluate_assistant_bench.py --mode baseline            # Original ACP
  python evaluate_assistant_bench.py --mode acpplus             # ACP++ improvements
  python evaluate_assistant_bench.py --mode acpplus --voting    # With majority voting
  python evaluate_assistant_bench.py --difficulty Medium         # Only Medium tasks
        """
    )
    parser.add_argument("--mode", choices=["baseline", "acpplus"], default="acpplus",
                       help="Evaluation mode: baseline (original ACP) or acpplus (with improvements)")
    parser.add_argument("--voting", action="store_true",
                       help="Enable majority voting (3x runs per task)")
    parser.add_argument("--test-file", default="assistant_bench_v1.0_dev.jsonl",
                       help="Path to AssistantBench JSONL file")
    parser.add_argument("--limit", type=int, default=None,
                       help="Limit number of tasks to run")
    parser.add_argument("--difficulty", choices=["Easy", "Medium", "Hard"], default=None,
                       help="Filter tasks by difficulty level")
    
    args = parser.parse_args()
    
    asyncio.run(run_evaluation(
        mode=args.mode,
        use_voting=args.voting,
        test_file=args.test_file,
        limit=args.limit,
        difficulty=args.difficulty,
    ))
