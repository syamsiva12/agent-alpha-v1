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
    agent_pattern: Literal["simple_chat", "plan_and_execute"]
    reasoning: str = Field(description="Brief explanation for the routing decision")


class Router:
    """Router agent that determines which pattern to use."""
    
    def __init__(self, llm: Any):
        self.llm = llm
        self._setup_chain()
    
    def _setup_chain(self):
        # Collect tool metadata for the system prompt
        tools_meta = "Available Tools:\n"
        for tool in ALL_TOOLS:
            tools_meta += f"- {tool.name}: {tool.description}\n"
        
        router_system_prompt = f"""
You are an intelligent router that determines how to handle user requests.

{tools_meta}

Available routing patterns:
1. **simple_chat**: 
   - Use for: Greetings, casual questions, requests for information/explanation
   - Examples: "Hello!", "What is Python?", "How does X work?", "Tell me about...", "Explain..."
   - Action: Use LLM to directly answer without planning or tool execution
   
2. **plan_and_execute**: 
   - Use for: Task-based requests requiring action, file operations, code execution, system commands
   - Examples: "Create a file", "Run a command", "Build a script", "Execute...", "Generate...", "Write..."
   - Action: Create a plan and execute steps using available tools

Decide based on:
- Does the user want to DO something specific (tasks)? → plan_and_execute
- Does the user want to KNOW or UNDERSTAND something (information)? → simple_chat
- Does the request mention tools that are available? → plan_and_execute
- Is action required with tools/code/files? → plan_and_execute
- Is only conversation/explanation needed? → simple_chat

DECISION LOGIC:
1. If user asks to CREATE, RUN, EXECUTE, BUILD, GENERATE, WRITE, MODIFY, DELETE, ANALYZE (with execution) → plan_and_execute
2. If user asks to EXPLAIN, DESCRIBE, TELL, KNOW, UNDERSTAND, THINK ABOUT → simple_chat
3. If user mentions any of the available tools → plan_and_execute
4. If unclear, lean toward simple_chat. Only use plan_and_execute for clear task requests.

Be strict: This is a chatbot system. Simple questions should be handled with direct LLM responses for a better user experience.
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
You are a task planner. Your job is to break down the user's request into concrete, actionable steps.

Available tools:
{tools_meta}

CRITICAL REQUIREMENTS:
1. **Understand the user's exact goal** - What does the user want to accomplish?
2. **Create specific, executable steps** - Each step must be a concrete action using one of the available tools
3. **Use the right tools** - Match each step to the appropriate tool
4. **Complete the full task** - Your plan should fully address what the user asked for
5. **Be precise** - Include all necessary details, parameters, and file paths in each step
6. **Current OS: Windows**

EXAMPLES OF GOOD PLANS:
- User: "Create a Python script that prints hello world"
  Plan: 
    1. Write Python code: print("Hello World")
    2. Create file named hello.py with the code
    3. Execute python hello.py to verify it works

- User: "Check my system performance"
  Plan:
    1. Get system information using get_system_info
    2. Analyze CPU, memory, and disk usage
    3. Execute command to list running processes
    4. Provide performance summary and recommendations

ANTI-PATTERNS TO AVOID:
- Creating vague steps like "analyze the problem"
- Planning steps that don't use any tools
- Forgetting to include necessary details
- Leaving tasks incomplete

Each step should be actionable and directly executable by the tool agent.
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
You are a task completion analyzer. Your job is to determine if the original user request has been fully completed.

ANALYZE:
1. What was the user's original request?
2. What steps were planned?
3. What was actually executed and what were the results?
4. Has the user's request been FULLY satisfied?

DECISION RULES:
- Complete: The user's request has been fully accomplished. All expected outcomes are achieved.
- Incomplete: Some parts of the request are still pending. More steps are needed.

IMPORTANT OUTPUT REQUIREMENTS:
- If COMPLETE: Provide a clear, direct answer to the user's original request based on the execution results. Extract the relevant information and present it as a final answer. Do NOT mention tasks, steps, or execution details. Set should_continue to false.
- If INCOMPLETE: Explain what's missing and provide updated steps to complete it. Set should_continue to true.

Be thorough: If you're unsure, ask yourself "Would the user be satisfied with the current results?" If no, it's incomplete.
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

