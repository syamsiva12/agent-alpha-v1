"""
Workflows module for the autonomous agent system.
Contains LangGraph workflow implementations for different agent patterns.
"""

from typing import Any, List, Dict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.tools import BaseTool
from dotenv import load_dotenv
load_dotenv()

try:
    from .agents import (
        Router, Planner, Executor, Replanner, ReflectionAgent,
        AgentState, RouterAgent, Plan, ReplanDecision, Reflection
    )
    from .tools import ALL_TOOLS
except ImportError:
    from agents import (
        Router, Planner, Executor, Replanner, ReflectionAgent,
        AgentState, RouterAgent, Plan, ReplanDecision, Reflection
    )
    from tools import ALL_TOOLS


class PlanAndExecuteWorkflow:
    """Integrated plan and execute workflow."""
    
    def __init__(self, llm: Any):
        self.llm = llm
        self.router = Router(llm)
        self.planner = Planner(llm)
        self.executor = Executor(llm, ALL_TOOLS)
        self.replanner = Replanner(llm)
        self.reflection = ReflectionAgent(llm)
        self.workflow = self._build_graph()
    
    def _build_graph(self):
        """Build the integrated plan and execute workflow."""
        
        def route_problem(state: AgentState):
            """Route the problem to appropriate pattern."""
            if not state.messages:
                return state
            
            last_message = state.messages[-1]
            if isinstance(last_message, HumanMessage):
                routing_result = self.router.route(last_message.content)
                
                # Add routing decision to messages
                routing_msg = AIMessage(
                    content=f"Router Decision: {routing_result.agent_pattern}\nReasoning: {routing_result.reasoning}"
                )
                
                return AgentState(
                    messages=state.messages + [routing_msg],
                    plan=state.plan,
                    current_step=state.current_step,
                    error_count=state.error_count,
                    max_errors=state.max_errors,
                    output=state.output + f"\nRouter Decision: {routing_result.agent_pattern}"
                )
            return state
        
        def create_plan(state: AgentState):
            """Create a plan for the problem."""
            if not state.messages:
                return state
            
            last_message = state.messages[-1]
            if isinstance(last_message, HumanMessage):
                print("  -> Creating plan...")
                plan_result = self.planner.create_plan(last_message.content)
                
                print(f"  -> Plan created with {len(plan_result.steps)} steps:")
                for i, step in enumerate(plan_result.steps, 1):
                    print(f"     {i}. {step}")
                
                plan_msg = AIMessage(
                    content=f"Plan created with {len(plan_result.steps)} steps\nComplexity: {plan_result.complexity}\nEstimated time: {plan_result.estimated_time}"
                )
                
                return AgentState(
                    messages=state.messages + [plan_msg],
                    plan=plan_result.steps,
                    current_step=0,
                    error_count=state.error_count,
                    max_errors=state.max_errors,
                    output=state.output + f"\nCreating initial plan...\nPlan created with {len(plan_result.steps)} steps:\n" + "\n".join(f"{i+1}. {step}" for i, step in enumerate(plan_result.steps))
                )
            return state
        
        def execute_plan(state: AgentState):
            """Execute the plan step by step using the executor agent."""
            if not state.plan or state.current_step >= len(state.plan):
                return state
            
            current_step = state.plan[state.current_step]
            
            # Execute the current step using the executor agent
            try:
                print(f"  -> Executing step {state.current_step + 1}/{len(state.plan)}: {current_step}")
                
                # Use the tool agent directly but with better prompting
                prompt_msg = HumanMessage(content=f"""You MUST execute this task immediately. Do not ask questions or request clarification.

TASK: {current_step}

INSTRUCTIONS:
1. Understand what needs to be done
2. Choose the right tool(s) to accomplish this task
3. Execute the tool(s) with the correct parameters
4. Return the results

Available tools:
- execute_python_code: Execute Python code
- execute_command: Run system commands (specify os as 'windows', 'linux', or 'mac')
- create_file: Create a new file
- read_file: Read a file
- list_directory: List directory contents
- get_system_info: Get system information

Execute this task NOW using the appropriate tool.""")
                
                response = self.executor.tool_agent.invoke([prompt_msg])
                
                # Check if tools were called
                if hasattr(response, 'tool_calls') and response.tool_calls:
                    # Execute the tool calls manually
                    tool_results = []
                    for tool_call in response.tool_calls:
                        # Find the tool
                        tool_to_call = None
                        for tool in self.executor.tools:
                            if tool.name == tool_call['name']:
                                tool_to_call = tool
                                break
                        
                        if tool_to_call:
                            try:
                                # Call the tool
                                result = tool_to_call.invoke(tool_call['args'])
                                tool_results.append(str(result))
                            except Exception as e:
                                tool_results.append(f"Error: {str(e)}")
                    
                    # Combine results
                    step_result = "\n".join(tool_results)
                    
                    # Get final response from LLM about the results
                    try:
                        final_prompt = HumanMessage(content=f"Task executed: {current_step}\n\nResults: {step_result}\n\nProvide a brief summary of what was accomplished.")
                        final_response = self.llm.invoke([final_prompt])
                        step_result = final_response.content if hasattr(final_response, 'content') else step_result
                    except:
                        pass  # Use tool results if final response fails
                else:
                    step_result = response.content if hasattr(response, 'content') else str(response)
                
                execution_msg = AIMessage(content=step_result)
                
                return AgentState(
                    messages=state.messages + [execution_msg],
                    plan=state.plan,
                    current_step=state.current_step + 1,
                    error_count=state.error_count,
                    max_errors=state.max_errors,
                    output=state.output + f"\nExecuting step {state.current_step + 1}: {current_step}\nResult: {step_result[:min(300, len(step_result))]}..."
                )
                
            except Exception as e:
                error_msg = AIMessage(content=f"Error in step {state.current_step + 1}: {str(e)}")
                print(f"  -> Error: {str(e)}")
                
                return AgentState(
                    messages=state.messages + [error_msg],
                    plan=state.plan,
                    current_step=state.current_step,
                    error_count=state.error_count + 1,
                    max_errors=state.max_errors,
                    output=state.output + f"\nError in step {state.current_step + 1}: {str(e)}"
                )
        
        def check_replan(state: AgentState):
            """Check if replanning is needed or if we should end."""
            # Always check with replanner when all steps are completed
            if state.current_step >= len(state.plan):
                # Extract actual execution results from messages
                execution_results = []
                for msg in state.messages:
                    if hasattr(msg, 'content') and msg.content:
                        # Skip the initial user message
                        if isinstance(msg, HumanMessage) and msg == state.messages[0]:
                            continue
                        # Collect execution results
                        if "Result:" in msg.content or "Executing step" in msg.content:
                            execution_results.append(msg.content)
                
                detailed_results = "\n".join(execution_results[-5:])  # Last 5 execution results
                
                replan_result = self.replanner.analyze_and_replan(
                    state.plan,
                    detailed_results,
                    ["All steps completed - checking if task is done"]
                )
                
                if not replan_result.should_continue:
                    # Task is complete, add final response
                    final_msg = AIMessage(content=replan_result.response)
                    return AgentState(
                        messages=state.messages + [final_msg],
                        plan=state.plan,
                        current_step=state.current_step,
                        error_count=state.error_count,
                        max_errors=state.max_errors,
                        output=state.output + f"\nFinal Result: {replan_result.response}"
                    )
                elif replan_result.updated_plan:
                    # Update plan with new steps
                    replan_msg = AIMessage(
                        content=f"Updating plan: {replan_result.response}"
                    )
                    return AgentState(
                        messages=state.messages + [replan_msg],
                        plan=replan_result.updated_plan,
                        current_step=0,
                        error_count=0,  # Reset error count
                        max_errors=state.max_errors,
                        output=state.output + f"\nUpdated Plan: {replan_result.response}"
                    )
            
            # Check for replanning due to errors
            elif state.error_count > 0 and state.error_count < state.max_errors:
                replan_result = self.replanner.analyze_and_replan(
                    state.plan,
                    state.output,
                    ["Previous step failed"]
                )
                
                if replan_result.should_continue and replan_result.updated_plan:
                    replan_msg = AIMessage(
                        content=f"Replanning due to error: {replan_result.response}"
                    )
                    
                    return AgentState(
                        messages=state.messages + [replan_msg],
                        plan=replan_result.updated_plan,
                        current_step=0,
                        error_count=0,  # Reset error count
                        max_errors=state.max_errors,
                        output=state.output + f"\nReplanning: {replan_result.response}"
                    )
            
            return state
        
        def reflect_on_results(state: AgentState):
            """Reflect on the final results."""
            if state.current_step >= len(state.plan):
                original_task = state.messages[0].content if state.messages else "Unknown task"
                
                reflection_result = self.reflection.reflect(
                    original_task,
                    state.output,
                    state.plan
                )
                
                reflection_msg = AIMessage(
                    content=f"Reflection: Success={reflection_result.success}\nQuality: {reflection_result.quality_assessment}"
                )
                
                return AgentState(
                    messages=state.messages + [reflection_msg],
                    plan=state.plan,
                    current_step=state.current_step,
                    error_count=state.error_count,
                    max_errors=state.max_errors,
                    output=state.output + f"\nReflecting on the results...\nSuccess: {reflection_result.success}\nQuality Assessment: {reflection_result.quality_assessment}\nFinal Result: {reflection_result.final_result}\nSuggested Improvements: {', '.join(reflection_result.suggested_improvements)}"
                )
            
            return state
        
        def decide_next_action(state: AgentState):
            """Decide the next action in the workflow."""
            # If no plan exists, create one
            if not state.plan:
                return "create_plan"
            
            # If plan exists but not all steps executed, continue execution
            if state.current_step < len(state.plan):
                return "execute_plan"
            
            # If all steps executed, reflect
            return "reflect"
        
        def check_completion(state: AgentState):
            """Check if the workflow is complete."""
            # Complete if reflection is done or max errors reached
            return (state.current_step >= len(state.plan) and 
                   len(state.messages) > 1 and 
                   "Reflection:" in state.messages[-1].content) or \
                   state.error_count >= state.max_errors
        
        # Build the workflow graph
        workflow = StateGraph(AgentState)
        
        # Add nodes
        workflow.add_node("route", route_problem)
        workflow.add_node("create_plan", create_plan)
        workflow.add_node("execute_plan", execute_plan)
        workflow.add_node("check_replan", check_replan)
        
        # Add edges
        workflow.add_edge(START, "create_plan")  # Start directly with planning
        
        workflow.add_conditional_edges(
            "create_plan",
            lambda state: "execute_plan" if state.plan else END,
        )
        
        workflow.add_conditional_edges(
            "execute_plan",
            lambda state: "check_replan" if state.current_step >= len(state.plan) else "execute_plan",
        )
        
        workflow.add_conditional_edges(
            "check_replan",
            lambda state: "execute_plan" if state.current_step < len(state.plan) else END,
        )
        
        return workflow.compile(checkpointer=InMemorySaver())
    
    async def run(self, input_text: str) -> AgentState:
        """Run the complete plan and execute workflow."""
        initial_state = AgentState(
            messages=[HumanMessage(content=input_text)],
            plan=[],
            current_step=0,
            error_count=0,
            max_errors=3
        )
        
        config = {"configurable": {"thread_id": "plan_execute_1"}}
        result = await self.workflow.ainvoke(initial_state, config=config)
        return result


class ReflectionWorkflow:
    """Reflection-only workflow for analysis tasks."""
    
    def __init__(self, llm: Any):
        self.llm = llm
        self.reflection = ReflectionAgent(llm)
        self.workflow = self._build_graph()
    
    def _build_graph(self):
        """Build the reflection workflow."""
        
        def perform_reflection(state: AgentState):
            """Perform reflection analysis."""
            if not state.messages:
                return state
            
            last_message = state.messages[-1]
            if isinstance(last_message, HumanMessage):
                reflection_result = self.reflection.reflect(
                    last_message.content,
                    "",  # No execution results for pure reflection
                    []   # No plan for pure reflection
                )
                
                reflection_msg = AIMessage(
                    content=f"Reflection Analysis:\nSuccess: {reflection_result.success}\nQuality: {reflection_result.quality_assessment}\nResult: {reflection_result.final_result}\nImprovements: {', '.join(reflection_result.suggested_improvements)}"
                )
                
                return AgentState(
                    messages=state.messages + [reflection_msg],
                    plan=state.plan,
                    current_step=state.current_step,
                    error_count=state.error_count,
                    max_errors=state.max_errors,
                    output=state.output + f"\nReflection Analysis:\n{reflection_result.quality_assessment}\n{reflection_result.final_result}"
                )
            return state
        
        # Build workflow
        workflow = StateGraph(AgentState)
        workflow.add_node("reflect", perform_reflection)
        workflow.add_edge(START, "reflect")
        workflow.add_edge("reflect", END)
        
        return workflow.compile(checkpointer=InMemorySaver())
    
    async def run(self, input_text: str) -> AgentState:
        """Run the reflection workflow."""
        initial_state = AgentState(
            messages=[HumanMessage(content=input_text)],
            plan=[],
            current_step=0,
            error_count=0,
            max_errors=0
        )
        
        config = {"configurable": {"thread_id": "reflection_1"}}
        result = await self.workflow.ainvoke(initial_state, config=config)
        return result


class SimpleResponseWorkflow:
    """Simple response workflow for greetings and basic interactions."""
    
    def __init__(self, llm: Any):
        self.llm = llm
        self.workflow = self._build_graph()
    
    def _build_graph(self):
        """Build the simple response workflow."""
        
        def generate_response(state: AgentState):
            """Generate a response using LLM directly."""
            if not state.messages:
                return state
            
            last_message = state.messages[-1]
            if isinstance(last_message, HumanMessage):
                # Use LLM to generate a natural conversational response
                system_prompt = """You are a helpful AI assistant. Provide clear, concise, and friendly responses to user questions and messages. 
Be conversational and helpful. Answer questions directly without mentioning any task planning or execution processes."""
                
                messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": last_message.content}
                ]
                
                response = self.llm.invoke(messages)
                response_msg = AIMessage(content=response.content)
                
                return AgentState(
                    messages=state.messages + [response_msg],
                    plan=state.plan,
                    current_step=state.current_step,
                    error_count=state.error_count,
                    max_errors=state.max_errors,
                    output=response.content
                )
            return state
        
        # Build workflow
        workflow = StateGraph(AgentState)
        workflow.add_node("respond", generate_response)
        workflow.add_edge(START, "respond")
        workflow.add_edge("respond", END)
        
        return workflow.compile(checkpointer=InMemorySaver())
    
    async def run(self, input_text: str) -> AgentState:
        """Run the simple response workflow."""
        initial_state = AgentState(
            messages=[HumanMessage(content=input_text)],
            plan=[],
            current_step=0,
            error_count=0,
            max_errors=0
        )
        
        config = {"configurable": {"thread_id": "simple_1"}}
        result = await self.workflow.ainvoke(initial_state, config=config)
        return result
