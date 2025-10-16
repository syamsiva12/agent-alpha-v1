"""
Agents module for the autonomous agent system.
Contains Router, Planner, Executor, and Replanner agent implementations.
"""

from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import AnyMessage, AIMessage, HumanMessage
from langchain_core.tools import BaseTool
from typing import List, Literal, Any, Annotated, Optional
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import InMemorySaver

from dotenv import load_dotenv
load_dotenv()
try:
    from .tools import ALL_TOOLS
except ImportError:
    from tools import ALL_TOOLS


# ========================================================================
# ======================= AGENT STATE ===================================
# ========================================================================

class AgentState(BaseModel):
    """State for the agent system."""
    messages: Annotated[List[AnyMessage], add_messages] = []
    output: str = ""
    plan: List[str] = []
    current_step: int = 0
    error_count: int = 0
    max_errors: int = 3


# ========================================================================
# ======================= ROUTER AGENT ==================================
# ========================================================================

class RouterAgent(BaseModel):
    """Router agent output schema."""
    agent_pattern: Literal["plan_and_execute", "reflection", "No_agent"]
    reasoning: str = Field(description="Brief explanation for the routing decision")


class Router:
    """Router agent that determines which pattern to use."""
    
    def __init__(self, llm: Any):
        self.llm = llm
        self._setup_chain()
    
    def _setup_chain(self):
        router_system_prompt = """
You are an intelligent agent that can choose the best approach to solve the problem.
Available agents:
- plan_and_execute: 
    - Use for complex tasks that require analysis, planning, and execution
    - Good for coding tasks, file operations, system administration
    - Use when user wants to accomplish something specific
- reflection:
    - Use for analysis and reflection tasks
    - Good for reviewing code, analyzing data, providing insights
    - Use when user wants to understand or analyze something
- No_agent:
    - Use for simple greetings and asking user to provide more details
    - Use when the request is too vague or just a greeting

Choose the best agent to solve the problem and provide reasoning.
"""
        
        template_router = ChatPromptTemplate.from_messages([
            ("system", router_system_prompt), 
            ("user", "{input}"), 
        ])
        
        self.chain = template_router | self.llm.with_structured_output(RouterAgent)
    
    def route(self, input_text: str) -> RouterAgent:
        """Route the input to appropriate agent pattern."""
        return self.chain.invoke({"input": input_text})


# ========================================================================
# ======================= PLANNER AGENT =================================
# ========================================================================

class Plan(BaseModel):
    """Plan schema for structured output."""
    steps: List[str] = Field(description="List of detailed steps to solve the problem")
    estimated_time: str = Field(description="Estimated time to complete the task")
    complexity: str = Field(description="Task complexity: simple, medium, or complex")


class Planner:
    """Planner agent that creates step-by-step plans."""
    
    def __init__(self, llm: Any):
        self.llm = llm
        self._setup_chain()
    
    def _setup_chain(self):
        # Collect tool metadata for the system prompt
        tools_meta = ""
        for tool in ALL_TOOLS:
            tools_meta += f"Tool: {tool.name}\nDescription: {tool.description}\n\n"
        
        planner_prompt = f"""
You are a planner. Create executable steps to solve the user's request using available tools.

Available tools:
{tools_meta}

Create 1-3 specific, actionable steps that use these tools to accomplish the user's exact request.
Each step should be a concrete action, not a planning or analysis step.

IMPORTANT: If your plan involves creating any files, folders, or temporary resources, you must include a final cleanup step to remove them at the end of the plan.
 - Never use the commands that take intractive input. (eg:top nano editor)

### Current operationg system is windows###
"""
        
        template_planner = ChatPromptTemplate.from_messages([
            ("system", planner_prompt),
            ("user", "{input}"),
        ])
        
        self.chain = template_planner | self.llm.with_structured_output(Plan)
    
    def create_plan(self, input_text: str) -> Plan:
        """Create a plan for the given input."""
        return self.chain.invoke({"input": input_text})


# ========================================================================
# ======================= EXECUTOR AGENT ================================
# ========================================================================

class Executor:
    """Executor agent that executes planned steps using tools."""
    
    def __init__(self, llm: Any, tools: List[BaseTool]):
        self.llm = llm
        self.tools = tools
        self.tool_agent = llm.bind_tools(self.tools)
        self.workflow = self._build_graph()
    
    def _build_graph(self):
        """Build the LangGraph workflow for execution."""
        
        def call_llm(state: AgentState):
            """Call the LLM with current state."""
            messages = state.messages
            if isinstance(messages, str):
                messages = [HumanMessage(content=messages)]
            
            # Add context about current step
            if state.plan and state.current_step < len(state.plan):
                step_context = f"Current step ({state.current_step + 1}/{len(state.plan)}): {state.plan[state.current_step]}"
                messages.append(HumanMessage(content=step_context))
            
            response = self.tool_agent.invoke(messages)
            return AgentState(
                messages=messages + [response],
                plan=state.plan,
                current_step=state.current_step,
                error_count=state.error_count,
                max_errors=state.max_errors
            )
        
        def decide_router(state: AgentState):
            """Decide whether to call tools or finish."""
            response = state.messages[-1]
            if isinstance(response, AIMessage) and getattr(response, "tool_calls", None):
                return "tool_call"
            return "done"
        
        # Build workflow graph
        workflow = StateGraph(AgentState)
        workflow.add_node("call_llm", call_llm)
        workflow.add_node("tool_node", ToolNode(self.tools))
        
        # Define transitions
        workflow.add_edge(START, "call_llm")
        workflow.add_conditional_edges(
            "call_llm",
            decide_router,
            {
                "tool_call": "tool_node",
                "done": END,
            },
        )
        workflow.add_edge("tool_node", "call_llm")
        
        return workflow.compile(checkpointer=InMemorySaver())
    
    async def execute_step(self, step: str, context: str = "") -> AgentState:
        """Execute a single step."""
        input_text = f"Execute this step: {step}"
        if context:
            input_text += f"\nContext: {context}"
        
        initial_message = [HumanMessage(content=input_text)]
        config = {"configurable": {"thread_id": "executor_1"}}
        
        return await self.workflow.ainvoke({"messages": initial_message}, config=config)
    
    def graph_image(self):
        """Generate graph visualization."""
        return self.workflow.draw_mermaid_png()


# ========================================================================
# ======================= REPLANNER AGENT ===============================
# ========================================================================

class ReplanDecision(BaseModel):
    """Replanner decision schema."""
    should_replan: bool = Field(description="Whether to replan or continue")
    reasoning: str = Field(description="Reasoning for the decision")
    modified_steps: List[str] = Field(description="Modified or new steps if replanning")


class ReplannerResponse(BaseModel):
    """Response from replanner agent."""
    response: str = Field(description="Response to user if task is complete")
    should_continue: bool = Field(description="Whether to continue with execution")
    updated_plan: Optional[List[str]] = Field(default=None, description="Updated plan if continuation needed")


class Replanner:
    """Replanner agent that modifies plans based on execution results."""
    
    def __init__(self, llm: Any):
        self.llm = llm
        self._setup_chain()
    
    def _setup_chain(self):
        replanner_prompt = """
You are a replanner agent that analyzes execution results and decides the next course of action.

For the given objective, analyze the current situation:
- Original plan and what has been executed
- Results from completed steps
- Any errors that occurred

Decide whether to:
1. Continue with remaining steps if the plan is working
2. Modify the plan if errors occurred or approach needs adjustment
3. End execution if the objective is complete

IMPORTANT: If the objective is complete, provide a direct answer to the user's original question based on the execution results. Do NOT mention tasks, steps, or execution process. Only provide the actual answer/information the user requested. Set should_continue to false.

If more work is needed, provide an updated plan and set should_continue to true.
"""
        
        template_replanner = ChatPromptTemplate.from_messages([
            ("system", replanner_prompt),
            ("user", "{input}"),
        ])
        
        self.chain = template_replanner | self.llm.with_structured_output(ReplannerResponse)
    
    def analyze_and_replan(self, original_plan: List[str], execution_results: str, 
                          errors: List[str] = None) -> ReplannerResponse:
        """Analyze execution results and decide whether to continue or end."""
        input_text = f"""
Your objective was this:
{original_plan[0] if original_plan else "Unknown objective"}

Your original plan was this:
{chr(10).join(f"{i+1}. {step}" for i, step in enumerate(original_plan))}

ACTUAL EXECUTION RESULTS:
{execution_results}

Errors (if any):
{chr(10).join(errors) if errors else "No errors"}

Based on the ACTUAL EXECUTION RESULTS above, determine if the objective is complete. If complete, provide a direct answer to the user's original question. Extract the relevant information from the execution results and present it as a direct answer. Do NOT mention tasks, steps, or execution process - only the actual answer. If not complete, provide an updated plan with remaining steps.
"""
        
        return self.chain.invoke({"input": input_text})


# ========================================================================
# ======================= REFLECTION AGENT ==============================
# ========================================================================

class Reflection(BaseModel):
    """Reflection output schema."""
    success: bool = Field(description="Whether the task was completed successfully")
    quality_assessment: str = Field(description="Assessment of solution quality")
    final_result: str = Field(description="Summary of what was accomplished")
    suggested_improvements: List[str] = Field(description="Suggestions for improvement")


class ReflectionAgent:
    """Reflection agent that analyzes and reflects on results."""
    
    def __init__(self, llm: Any):
        self.llm = llm
        self._setup_chain()
    
    def _setup_chain(self):
        reflection_prompt = """
You are a reflection agent that analyzes the results of task execution.
Evaluate:
1. Whether the task was completed successfully
2. Quality of the solution provided
3. What was actually accomplished
4. Suggestions for improvement

Provide honest, constructive feedback.
"""
        
        template_reflection = ChatPromptTemplate.from_messages([
            ("system", reflection_prompt),
            ("user", "{input}"),
        ])
        
        self.chain = template_reflection | self.llm.with_structured_output(Reflection)
    
    def reflect(self, original_task: str, execution_results: str, 
                plan_used: List[str]) -> Reflection:
        """Reflect on the execution results."""
        input_text = f"""
Original Task: {original_task}

Plan Used:
{chr(10).join(f"{i+1}. {step}" for i, step in enumerate(plan_used))}

Execution Results:
{execution_results}

Please provide a reflection on these results.
"""
        
        return self.chain.invoke({"input": input_text})

