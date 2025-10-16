"""Test execution with tools."""

import asyncio
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from main import AutonomousAgentSystem


async def test_execution():
    """Test with a task that requires tool execution."""
    agent_system = AutonomousAgentSystem()
    
    print("Testing with: 'print fibonacci series from 10 to 20'")
    print("=" * 50)
    
    result = await agent_system.process_request("print fibonacci series from 10 to 20")
    
    print("\n\nFINAL OUTPUT:")
    print("=" * 50)
    print(result['final_output'])
    print("=" * 50)


if __name__ == "__main__":
    asyncio.run(test_execution())

