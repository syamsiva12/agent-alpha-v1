# Autonomous Agent System

A complete autonomous agent system with planner-executor-replanner-reflection pattern integrated with LangGraph workflows.

## Features

### Core Components

1. **Router Agent** - Routes requests to appropriate pattern:
   - `plan_and_execute`: For complex tasks requiring planning and execution
   - `reflection`: For analysis and reflection tasks  
   - `No_agent`: For simple greetings and basic interactions

2. **Planner Agent** - Creates actionable, executable step-by-step plans

3. **Executor Agent** - Executes plans using available tools with LangGraph workflow

4. **Replanner Agent** - Modifies plans based on execution results and errors

5. **Reflection Agent** - Analyzes and reflects on execution results

### Available Tools

- `execute_python_code` - Execute Python code using Python REPL
- `execute_command` - Execute terminal commands (Windows/Linux/Mac)
- `create_file` - Create files with specified content
- `read_file` - Read file contents
- `list_directory` - List directory contents
- `get_system_info` - Get system information

### Workflows

- **Plan and Execute**: Integrated workflow with planning, execution, and reflection
- **Reflection**: For analysis tasks
- **Simple Response**: For greetings and basic interactions

## Installation

```bash
pip install -r requirements.txt
```

## Configuration

Set your Azure OpenAI credentials in `main.py` or as environment variables:

```python
os.environ["OPENAI_API_VERSION"] = "2024-12-01-preview"
os.environ["AZURE_OPENAI_ENDPOINT"] = "your-endpoint"
os.environ["AZURE_OPENAI_API_KEY"] = "your-api-key"
```

## Usage

### Interactive CLI

```bash
cd autonomous_agent
python main.py
```

### Demo Mode

```bash
python main.py demo
```

### Programmatic Usage

```python
from main import AutonomousAgentSystem
import asyncio

async def main():
    agent_system = AutonomousAgentSystem()
    result = await agent_system.process_request("Create a Python script that prints Hello World")
    print(result['final_output'])

asyncio.run(main())
```

### Testing

```bash
# Run test suite
python test_system.py

# Test specific functionality
python test_execution.py
python quick_test.py
```

## Example Interactions

### Example 1: Code Generation
```
You: print fibonacci series from 10 to 20

System:
- Router Decision: plan_and_execute
- Creates plan with 3 steps
- Executes Python code
- Returns Fibonacci numbers
```

### Example 2: File Operations
```
You: create a file called hello.txt with "Hello World"

System:
- Router Decision: plan_and_execute
- Plans file creation
- Executes create_file tool
- Confirms file creation
```

### Example 3: System Commands
```
You: list files in current directory

System:
- Router Decision: plan_and_execute
- Plans directory listing
- Executes list_directory tool
- Returns file list
```

## Architecture

```
User Input
    ↓
Router Agent (decides pattern)
    ↓
┌─────────────────────────────────┐
│  Plan and Execute Workflow      │
│  1. Planner creates steps       │
│  2. Executor runs each step     │
│  3. Tools are invoked           │
│  4. Reflection analyzes results │
└─────────────────────────────────┘
    ↓
Final Output
```

## File Structure

```
autonomous_agent/
├── __init__.py          # Package initialization
├── agents.py            # All agent implementations
├── workflows.py         # LangGraph workflow definitions
├── tools.py             # Tool implementations
├── main.py              # Main entry point and CLI
├── test_system.py       # Test suite
├── test_execution.py    # Execution tests
├── quick_test.py        # Quick debug tests
├── requirements.txt     # Dependencies
└── README.md            # This file
```

## Key Design Decisions

1. **Synchronous Tool Execution**: Tools are executed synchronously within the workflow to avoid async event loop issues
2. **Manual Tool Invocation**: Tools are invoked manually rather than using ToolNode to have better control over execution
3. **Simplified Replanning**: Replanning is disabled by default to avoid recursion issues
4. **Direct Planning**: Workflow starts directly with planning phase for efficiency

## Troubleshooting

### Issue: No output generated
- Check that tools are being invoked (look for tool execution messages)
- Verify the planner is creating actionable steps (not meta-planning steps)
- Check the final_output extraction in main.py

### Issue: Recursion limit reached
- Disable replanning in workflows.py
- Increase recursion limit in workflow compilation
- Simplify the plan steps

### Issue: Tool execution errors
- Verify tool parameters are correct
- Check tool implementations in tools.py
- Review error messages in console output

## Future Improvements

1. Enable replanning with better error handling
2. Add more sophisticated tool selection
3. Implement streaming responses
4. Add conversation memory
5. Support for multiple concurrent executions
6. Better error recovery mechanisms

## License

MIT License

## Credits

Based on LangChain, LangGraph, and Azure OpenAI.

