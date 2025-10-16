"""
Main entry point for the autonomous agent system.
Integrates all components and provides a unified interface.
"""

import os
import asyncio
from typing import Any, Dict, Optional
from langchain_openai import AzureChatOpenAI
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

from agents import Router
from workflows import PlanAndExecuteWorkflow, ReflectionWorkflow, SimpleResponseWorkflow


class AutonomousAgentSystem:
    """Main autonomous agent system that orchestrates all components."""
    
    def __init__(self, llm: Any = None):
        """
        Initialize the autonomous agent system.
        
        Args:
            llm: Language model instance. If None, will create Azure OpenAI instance.
        """
        if llm is None:
            # Set up Azure OpenAI if not provided
            self.llm = AzureChatOpenAI(
                azure_deployment=os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4.1"),
                azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
                api_key=os.getenv("AZURE_OPENAI_API_KEY"),
                api_version=os.getenv("OPENAI_API_VERSION", "2024-02-15-preview"),
            )
        else:
            self.llm = llm
        
        # Initialize router
        self.router = Router(self.llm)
        
        # Initialize workflows
        self.plan_execute_workflow = PlanAndExecuteWorkflow(self.llm)
        self.reflection_workflow = ReflectionWorkflow(self.llm)
        self.simple_workflow = SimpleResponseWorkflow(self.llm)
    
    async def process_request(self, user_input: str) -> Dict[str, Any]:
        """
        Process a user request through the autonomous agent system.
        
        Args:
            user_input: The user's input/request
            
        Returns:
            Dict containing the result and metadata
        """
        print(f"Problem: {user_input}")
        print("=" * 50)
        
        try:
            # Step 1: Route the request
            routing_result = self.router.route(user_input)
            print(f"Router Decision: {routing_result.agent_pattern}")
            print(f"Reasoning: {routing_result.reasoning}")
            print()
            
            # Step 2: Execute appropriate workflow
            if routing_result.agent_pattern == "plan_and_execute":
                print("Executing Plan and Execute workflow...")
                result = await self.plan_execute_workflow.run(user_input)
                workflow_type = "plan_and_execute"
                
            elif routing_result.agent_pattern == "reflection":
                print("Executing Reflection workflow...")
                result = await self.reflection_workflow.run(user_input)
                workflow_type = "reflection"
                
            else:  # No_agent
                print("Executing Simple Response workflow...")
                result = await self.simple_workflow.run(user_input)
                workflow_type = "simple"
            
            # Extract final output - result can be dict or object
            if isinstance(result, dict):
                final_output = result.get('output', '')
                final_messages = result.get('messages', [])
            else:
                final_output = result.output if hasattr(result, 'output') and result.output else ""
                final_messages = result.messages if hasattr(result, 'messages') else []
            
            # If output is empty, build it from messages
            if not final_output and final_messages:
                output_parts = []
                for msg in final_messages:
                    if hasattr(msg, 'content') and msg.content:
                        # Skip the initial user message
                        if isinstance(msg, HumanMessage) and msg == final_messages[0]:
                            continue
                        output_parts.append(msg.content)
                final_output = "\n\n".join(output_parts) if output_parts else "Task completed but no output generated."
            
            # If still empty, use a default message
            if not final_output:
                final_output = "Task completed. No additional output available."
            
            print("Processing completed successfully!")
            print()
            
            return {
                "success": True,
                "routing_decision": routing_result.agent_pattern,
                "routing_reasoning": routing_result.reasoning,
                "workflow_type": workflow_type,
                "final_output": final_output,
                "messages": final_messages,
                "result_state": result
            }
            
        except Exception as e:
            print(f"Error processing request: {str(e)}")
            return {
                "success": False,
                "error": str(e),
                "routing_decision": None,
                "workflow_type": None,
                "final_output": f"Error: {str(e)}",
                "messages": [],
                "result_state": None
            }


class AutonomousAgentCLI:
    """Command-line interface for the autonomous agent system."""
    
    def __init__(self):
        """Initialize the CLI."""
        self.agent_system = AutonomousAgentSystem()
    
    async def run_interactive(self):
        """Run the interactive CLI."""
        print("Autonomous Agent System")
        print("=" * 40)
        print("Type your requests and I'll help you solve them!")
        print("Type 'quit', 'exit', or 'bye' to exit.")
        print("=" * 40)
        print()
        
        while True:
            try:
                user_input = input("You: ").strip()
                
                if user_input.lower() in ['quit', 'exit', 'bye']:
                    print("Goodbye!")
                    break
                
                if not user_input:
                    continue
                
                print()
                result = await self.agent_system.process_request(user_input)
                
                if result["success"]:
                    print("\n" + "=" * 50)
                    print("📋 FINAL RESULT:")
                    print("=" * 50)
                    print(result["final_output"])
                    print("=" * 50)
                else:
                    print(f"Error: {result['error']}")
                
                print()
                
            except KeyboardInterrupt:
                print("\nGoodbye!")
                break
            except Exception as e:
                print(f"Unexpected error: {str(e)}")
                print()


async def demo():
    """Run a demo of the autonomous agent system."""
    print("Running Demo...")
    print("=" * 50)
    
    agent_system = AutonomousAgentSystem()
    
    # Demo requests
    demo_requests = [
        "Create a Python script that prints 'Hello World' and save it as hello.py",
        "Analyze the performance of my system and provide recommendations",
        "Hello, how are you?"
    ]
    
    for i, request in enumerate(demo_requests, 1):
        print(f"\nDemo {i}: {request}")
        print("-" * 50)
        
        result = await agent_system.process_request(request)
        
        if result["success"]:
            print(f"\nResult:")
            print(result["final_output"])
        else:
            print(f"Error: {result['error']}")
        
        print("\n" + "=" * 50)


def main():
    """Main entry point."""
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "demo":
        # Run demo
        asyncio.run(demo())
    else:
        # Run interactive CLI
        cli = AutonomousAgentCLI()
        asyncio.run(cli.run_interactive())


if __name__ == "__main__":
    main()
