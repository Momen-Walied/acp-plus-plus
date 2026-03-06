import asyncio
import json
from .base import BaseNode, client_async, model_name
from .task_decomposer import TaskDecompositionNode
from .dag_compiler import DAGCompilerNode
from .agent import AgentNode
from concurrent.futures import ThreadPoolExecutor
from importlib import resources
import agent_context_protocol.prompts as root_prompts
import agent_context_protocol.prompts.agent as agent_prompts
import agent_context_protocol.prompts.dag_compiler as dag_compiler_prompts

class ACPManager:
    def __init__(self, execution_blueprint, dag_compiler, agent_system_prompt):
        self.dag_compiler = dag_compiler
        self.agent_system_prompt = agent_system_prompt
        self.groups = {}
        self.agents = {}
        self.thread_pool = ThreadPoolExecutor()
        self.completed_agents = []
        for group_id, group_data in execution_blueprint.items():            
            execution_list = {}
            max_depth = len(group_data.items())
            for sub_id, sub in group_data.items():
                execution_list[sub_id] = {
                    'dependent_on' : [],
                    'depth' : 0
                }
                for step in sub["steps"].values():
                    for inp in step["input_vars"]:
                        for dep in inp.get("dependencies", []):
                            if dep['sub_task'] not in execution_list[sub_id]['dependent_on']:
                                execution_list[sub_id]['dependent_on'].append(dep['sub_task'])
            for sub_id, meta_info in execution_list.items():
                for parent_node in meta_info['dependent_on']:
                    if meta_info['depth'] <= execution_list[str(parent_node)]['depth']:
                        meta_info['depth'] = execution_list[str(parent_node)]['depth'] + 1
            for agent_id, agent_data in group_data.items():
                agent = AgentNode(
                    int(agent_id),
                    agent_data["subtask_description"],
                    system_prompt=agent_system_prompt,
                    dag_compiler=self.dag_compiler
                )
                agent.group_execution_blueprint = group_data
                agent.group_id = group_id
                agent.sub_task_execution_blueprint = agent_data["steps"]
                self.agents[agent_id] = agent
            execution_sequence = []
            depth = 0
            for depth in range(max_depth):
                temp = []
                for sub_id, meta_info in execution_list.items():
                    
                    if meta_info['depth'] == depth:
                        temp.append(self.agents[sub_id])
                
                if temp == []:
                    break
                else:
                    execution_sequence.append(temp)
            print(execution_sequence)
            self.groups[group_id] = execution_sequence

    async def run(self):
        dag_compiler_task = asyncio.create_task(self.dag_compiler.process_queue())

        group_tasks = []
        for group_id in self.groups.keys():
            task = asyncio.create_task(self.run_group(group_id))
            group_tasks.append(task)

        for completed_task in asyncio.as_completed(group_tasks):
            group_id = await completed_task
            
            # ACP++ Dynamic Replanning: after each group, evaluate remaining plan
            remaining_groups = [gid for gid in self.groups.keys() if gid != group_id]
            if remaining_groups:
                await self.replan_remaining_groups(group_id, remaining_groups)
            
            yield group_id

        dag_compiler_task.cancel()
        try:
            await dag_compiler_task
        except asyncio.CancelledError:
            pass
    
    async def replan_remaining_groups(self, completed_group_id, remaining_group_ids):
        """
        ACP++ Dynamic Replanning: After a group completes, evaluate whether
        remaining groups should be adapted based on actual results.
        """
        try:
            with resources.open_text(dag_compiler_prompts, "replan_prompt.txt") as file:
                replan_prompt = file.read()
            
            # Gather completed results
            completed_results = {}
            for agent_id, agent in self.agents.items():
                if hasattr(agent, 'group_id') and str(agent.group_id) == str(completed_group_id):
                    try:
                        completed_results[agent_id] = str(agent.get_results())[:500]
                    except:
                        completed_results[agent_id] = "No results available"
            
            # Gather remaining blueprint
            remaining_blueprint = {}
            for gid in remaining_group_ids:
                if gid in self.groups:
                    remaining_blueprint[gid] = str(self.groups[gid])[:1000]
            
            replan_input = f"""
            Completed Group {completed_group_id} Results:
            {json.dumps(completed_results, indent=2)}
            
            Remaining Groups:
            {json.dumps(remaining_blueprint, indent=2)}
            """
            
            messages = [
                {"role": "system", "content": replan_prompt},
                {"role": "user", "content": replan_input}
            ]
            
            # Use the DAG compiler's stateless generation
            replan_str = await self.dag_compiler.async_generate_stateless(messages, temperature=0)
            replan_str = replan_str.replace("```json", "").replace("```", "").strip()
            replan_data = json.loads(replan_str)
            
            if replan_data.get("should_replan", False):
                print(f"  [Replanner] Replanning needed: {replan_data.get('reasoning', 'N/A')}")
                # Log the replan decision (actual DAG modification is complex;
                # for now we log and let agents adapt via their own error handling)
                print(f"  [Replanner] Steps to update: {replan_data.get('updated_steps', [])}")
                print(f"  [Replanner] Steps to remove: {replan_data.get('steps_to_remove', [])}")
            else:
                print(f"  [Replanner] No replanning needed: {replan_data.get('reasoning', 'Plan looks good')}")
                
        except Exception as e:
            print(f"  [Replanner] Replanning analysis failed (non-critical): {e}")

    async def modify_group(self, modified_execution_blueprint, group_id):
        for group_id, group_data in modified_execution_blueprint.items():
            execution_list = {}
            max_depth = len(group_data.items())
            for sub_id, sub in group_data.items():
                execution_list[sub_id] = {
                    'dependent_on' : [],
                    'depth' : 0
                }
                for step in sub["steps"].values():
                    for inp in step["input_vars"]:
                        for dep in inp.get("dependencies", []):
                            if dep['sub_task'] not in execution_list[sub_id]['dependent_on']:
                                execution_list[sub_id]['dependent_on'].append(dep['sub_task'])
            for sub_id, meta_info in execution_list.items():
                
                    # print(sub_id)
                for parent_node in meta_info['dependent_on']:
                    if meta_info['depth'] <= execution_list[str(parent_node)]['depth']:
                        meta_info['depth'] = execution_list[str(parent_node)]['depth'] + 1
            
            for agent_id, agent_data in group_data.items():
                agent = AgentNode(
                    int(agent_id),
                    agent_data["subtask_description"],
                    system_prompt=self.agent_system_prompt,
                    dag_compiler=self.dag_compiler
                )
                agent.group_execution_blueprint = group_data
                agent.group_id = group_id
                agent.sub_task_execution_blueprint = agent_data["steps"]
                self.agents[agent_id] = agent
            execution_sequence = []
            depth = 0
            for depth in range(max_depth):
                temp = []
                for sub_id, meta_info in execution_list.items():
                    
                    if meta_info['depth'] == depth and sub_id not in self.completed_agents:
                        temp.append(self.agents[sub_id])
                
                if temp == []:
                    break
                else:
                    execution_sequence.append(temp)
            # group_agents.append(agent)
            self.groups[group_id] = execution_sequence
            print(execution_sequence)

        print('Successfully Modified This Groups execution_blueprint.')

        await asyncio.sleep(0.1)

    async def run_agent(self, agent, group_id):
        group_done = True
        await agent.build_verify()
        if agent.drop:
            print('Dropping This execution_blueprint...')
            agent.drop = False
                    
        if agent.modify:
            print('Modifying This execution_blueprint...')
            print("\nagent.group_execution_blueprint : ",agent.group_execution_blueprint)
            group_done = False
            await self.modify_group(agent.group_execution_blueprint, group_id)
            agent.modify = False
        res = agent.get_results() 
        return group_done, agent.sub_task_no       

    async def run_group(self, group_id):
        
        group_done = False
        counter = 0
        while True and counter < 5:
            group_done = True
            # group_done = True
            print(f"\n#################\nTrial Attempt {counter}")
            for agents in self.groups[group_id]:
                agent_tasks = [
                    asyncio.create_task(self.run_agent(agent, group_id))
                    for agent in agents
                ] 
                # wait for _all_ of them to finish
                results = await asyncio.gather(*agent_tasks, return_exceptions=False)

                # process the batch’s results
                batch_done = True
                for group_done_flag, agent_id in results:
                    if group_done_flag:
                        self.completed_agents.append(agent_id)
                    else:
                        batch_done = False
                        
                if not batch_done:
                    group_done = False
                    break

            counter += 1
            if group_done:
                break 

        return group_id

    def __del__(self):
        self.thread_pool.shutdown(wait=True)

class ACP:
    def __init__(self, mcp_tool_manager):
        self.mcp_tool_manager = mcp_tool_manager
        self.get_system_prompts()
        self.task_decomposer = TaskDecompositionNode('task_decomposer', system_prompt=self.task_decomposer_system_prompt, mcp_tool_manager=self.mcp_tool_manager)
        self.dag_compiler = DAGCompilerNode('dag_compiler', self.dag_compiler_system_prompt, mcp_tool_manager=self.mcp_tool_manager)
        self.communication_manager = None

    def get_system_prompts(self):
        with resources.open_text(root_prompts, "task_decomposer_system_prompt.txt") as file:
            self.task_decomposer_system_prompt = file.read()

        with resources.open_text(dag_compiler_prompts, "dag_compiler_system_prompt.txt") as file:
            self.dag_compiler_system_prompt = file.read()

        with resources.open_text(agent_prompts, "agent_system_prompt.txt") as file:
            self.agent_system_prompt = file.read()

    async def initialise(self, user_query):
        self.task_decomposer.user_query = user_query
        subtask_list = self.task_decomposer.setup()
        execution_blueprint = await self.dag_compiler.setup(user_query, subtask_list)
        return execution_blueprint

    async def run(self, user_query, execution_blueprint):
        # Get initial setup from task_decomposer and send to dag compiler
       
        # For now, we're loading the execution_blueprint from a file
        with open("execution_blueprint.json", "r") as json_file:
            execution_blueprint = json.load(json_file)

        print("execution_blueprint:", execution_blueprint)

        self.communication_manager = ACPManager(execution_blueprint, self.dag_compiler, self.agent_system_prompt)
        async for group_id in self.communication_manager.run():
            yield group_id
    
    async def run_with_voting(self, user_query, num_votes=3):
        """
        ACP++ Majority Voting: Run the full pipeline num_votes times independently,
        then select the best answer via a voting judge.
        """
        print(f"\n{'='*50}")
        print(f"Starting Majority Voting with {num_votes} independent runs...")
        print(f"{'='*50}")
        
        candidate_answers = []
        
        for vote_i in range(num_votes):
            print(f"\n--- Vote Run {vote_i+1}/{num_votes} ---")
            try:
                # Re-initialize for each vote (fresh state)
                self.task_decomposer = TaskDecompositionNode(
                    'task_decomposer', 
                    system_prompt=self.task_decomposer_system_prompt, 
                    mcp_tool_manager=self.mcp_tool_manager
                )
                self.dag_compiler = DAGCompilerNode(
                    'dag_compiler', 
                    self.dag_compiler_system_prompt, 
                    mcp_tool_manager=self.mcp_tool_manager
                )
                
                # Initialize and run
                execution_blueprint = await self.initialise(user_query)
                
                results = []
                async for group_id in self.run(user_query, execution_blueprint):
                    results.append(group_id)
                
                # Collect final answer from the communication manager
                final_answer = {}
                if self.communication_manager:
                    for agent_id, agent in self.communication_manager.agents.items():
                        try:
                            final_answer[agent_id] = str(agent.get_results())[:2000]
                        except:
                            final_answer[agent_id] = "No results"
                
                candidate_answers.append({
                    "vote": vote_i + 1,
                    "answer": final_answer,
                    "groups_completed": len(results)
                })
                print(f"  Vote {vote_i+1} completed with {len(results)} groups.")
                
            except Exception as e:
                print(f"  Vote {vote_i+1} failed: {e}")
                candidate_answers.append({
                    "vote": vote_i + 1,
                    "answer": {"error": str(e)},
                    "groups_completed": 0
                })
        
        # Now vote on the best answer
        if len(candidate_answers) < 2:
            print("Not enough candidates for voting, returning first result.")
            return candidate_answers[0] if candidate_answers else None
        
        try:
            with resources.open_text(root_prompts, "voting_judge_prompt.txt") as file:
                voting_prompt = file.read()
            
            answers_str = "\n\n".join([
                f"--- Candidate {ca['vote']} (Groups completed: {ca['groups_completed']}) ---\n{json.dumps(ca['answer'], indent=2)[:3000]}" 
                for ca in candidate_answers
            ])
            
            voting_input = f"""
            User Query: {user_query}
            
            Candidate Answers:
            {answers_str}
            """
            
            messages = [
                {"role": "system", "content": voting_prompt},
                {"role": "user", "content": voting_input}
            ]
            
            # Use a temporary BaseNode for stateless generation
            voter = BaseNode("voting_judge")
            vote_result_str = await voter.async_generate_stateless(messages, temperature=0)
            vote_result_str = vote_result_str.replace("```json", "").replace("```", "").strip()
            vote_result = json.loads(vote_result_str)
            
            selected_idx = vote_result.get("selected_answer_index", 1) - 1  # 1-indexed to 0-indexed
            print(f"\n  [Voting Judge] Selected: Candidate {selected_idx + 1}")
            print(f"  [Voting Judge] Confidence: {vote_result.get('confidence', 'N/A')}")
            print(f"  [Voting Judge] Consensus: {vote_result.get('consensus_level', 'N/A')}")
            print(f"  [Voting Judge] Reasoning: {vote_result.get('reasoning', 'N/A')}")
            
            return candidate_answers[selected_idx]
            
        except Exception as e:
            print(f"Voting failed: {e}. Returning first candidate.")
            return candidate_answers[0]




# Mock MCP Manager to avoid dependency issues during verification
class MockMCPToolManager:
    def list_all_tools(self):
        return {}
    def return_documentation(self):
        return {
            "weather_get_current_weather": {"documentation": "Get current weather.", "parameters": "{}"},
            "flight_search": {"documentation": "Search flights.", "parameters": "{}"},
            "hotel_search": {"documentation": "Search hotels.", "parameters": "{}"},
            "restaurant_search": {"documentation": "Search restaurants.", "parameters": "{}"},
            "slack_list_channels": {"documentation": "List channels.", "parameters": "{}"},
            "slack_post_message": {"documentation": "Post message.", "parameters": "{}"},
            "quickchart_generate_chart": {"documentation": "Generate chart.", "parameters": "{}"}
        }
    async def call_tool(self, tool_name, tool_args):
        return False, {"error": "MCP Mocked"}

async def main():
    config_path = "config.yml"
    manager = MockMCPToolManager()
    # await manager.load_from_config(config_path)
    acp = ACP(mcp_tool_manager=manager)
    
    # Complex Verification Query
    user_query = "Plan a detailed 3-day itinerary for a trip to Tokyo, Japan. Include flights from SF, hotel in Shinjuku, and daily dinner reservations. Verify the weather for next week first."
    
    print(f"Starting Verification with Query: {user_query}")
    
    execution_blueprint = await acp.initialise(user_query)
    
    print("\nDiverse Blueprint Generated:")
    print(json.dumps(execution_blueprint, indent=2))
    
    async for group_id in acp.run(user_query, execution_blueprint):
        print(f"\nGroup {group_id} Completed.")

if __name__ == "__main__":
    asyncio.run(main())