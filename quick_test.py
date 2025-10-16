"""Quick test to debug the workflow output."""

import asyncio
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from main import AutonomousAgentSystem


async def quick_test():
    """Quick test of the system."""
    agent_system = AutonomousAgentSystem()
    
    print("Testing with: 'Hello, how are you?'")
    print("=" * 50)
    
    result = await agent_system.process_request("Hello, how are you?")
    
    print("\n\nDEBUG INFO:")
    print(f"Success: {result['success']}")
    print(f"Routing: {result['routing_decision']}")
    print(f"Workflow: {result['workflow_type']}")
    print(f"\nResult State Type: {type(result['result_state'])}")
    print(f"Result State: {result['result_state']}")
    
    if hasattr(result['result_state'], 'output'):
        print(f"\nRaw Output Field: '{result['result_state'].output}'")
        print(f"Output Length: {len(result['result_state'].output)}")
    
    if hasattr(result['result_state'], 'messages'):
        print(f"\nNumber of Messages: {len(result['result_state'].messages)}")
        for i, msg in enumerate(result['result_state'].messages):
            print(f"\nMessage {i}:")
            print(f"  Type: {type(msg).__name__}")
            if hasattr(msg, 'content'):
                print(f"  Content: {msg.content[:200]}...")
    
    print(f"\n\nFINAL OUTPUT SHOWN TO USER:")
    print(f"'{result['final_output']}'")


if __name__ == "__main__":
    asyncio.run(quick_test())

