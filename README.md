# Agent Alpha v1

## Updated Agent Flow (Improved)

This autonomous agent system uses an intelligent router to determine the best way to handle each user request.

### Architecture Overview

```
User Input
    ↓
[Router Agent] - Decides routing path
    ↓
    ├─→ Simple Chat (Information Requests)
    │       ├─→ Direct LLM Response
    │       └─→ Natural Conversation
    │
    └─→ Plan & Execute (Task Requests)
            ├─→ Planner: Create task steps
            ├─→ Executor: Execute steps with tools
            ├─→ Replanner: Check completion
            └─→ Final Output
```

### Routing Logic

The **Router Agent** analyzes each user request and chooses between two patterns:

#### 1. **Simple Chat** (Information/Conversation)
Used for:
- Greetings and casual questions
- Requests for information or explanations
- "What is...", "How does...", "Tell me about..."
- Asking the AI to think or analyze (without execution)

Action: LLM directly responds with a natural, conversational answer

**Examples:**
- "Hello, how are you?" → Router chooses: **simple_chat**
- "What is Python?" → Router chooses: **simple_chat**
- "Explain how machine learning works" → Router chooses: **simple_chat**

#### 2. **Plan & Execute** (Task-based)
Used for:
- Tasks requiring specific actions
- File operations, code execution, system commands
- "Create...", "Run...", "Build...", "Generate..."
- Requests that need tools to accomplish

Action: Create a plan, execute steps with tools, verify completion

**Examples:**
- "Create a Python script that prints hello world" → Router chooses: **plan_and_execute**
- "Check my system performance" → Router chooses: **plan_and_execute**
- "List all files in the current directory" → Router chooses: **plan_and_execute**

### Workflow Details

#### Simple Chat Workflow
```
Input → LLM Direct Response → Output
```
- Clean, conversational responses
- No task planning or tool execution
- Immediate response

#### Plan & Execute Workflow
```
Input
  ↓
[Planner] → Create task steps
  ↓
[Executor] → Execute each step with tools
  ↓
[Replanner] → Check if task is complete
  ├─→ If complete: Return final answer
  └─→ If incomplete: Create new steps
  ↓
Output
```

**Key Components:**

1. **Planner**: Breaks down the task into concrete, executable steps
   - Each step is specific and actionable
   - Uses appropriate tools from the available toolset
   - Includes necessary parameters and details

2. **Executor**: Executes planned steps using available tools
   - Runs Python code
   - Executes system commands
   - Creates and reads files
   - Gets system information
   - Summarizes results

3. **Replanner**: Analyzes execution results
   - Determines if the original task is complete
   - If complete: Extracts final answer from results
   - If incomplete: Creates updated plan with remaining steps
   - Continues execution until task is fully done

### Available Tools

- `execute_python_code`: Run Python code and get output
- `execute_command`: Execute system commands (Windows/Linux/Mac)
- `create_file`: Create files with specified content
- `read_file`: Read and return file contents
- `list_directory`: List files and directories
- `get_system_info`: Get system information

### Key Improvements

1. **Smart Routing**: Router now properly distinguishes between information requests and task requests
2. **Task Awareness**: Planner creates concrete, executable steps that directly address user needs
3. **Better Execution**: Executor is more task-aware and understands what needs to be accomplished
4. **Proper Completion Detection**: Replanner verifies that tasks are fully completed before returning results
5. **Chatbot-like Responses**: Simple chat uses natural LLM responses for better user experience
6. **No Unnecessary Complexity**: Information requests skip planning and execute directly

### Usage

#### Interactive CLI
```bash
python main.py
```

#### Demo Mode
```bash
python main.py demo
```

#### Programmatic Usage
```python
import asyncio
from main import AutonomousAgentSystem

agent_system = AutonomousAgentSystem()
result = await agent_system.process_request("Your request here")
print(result["final_output"])
```

### Configuration

Set the following environment variables in a `.env` file:
- `AZURE_OPENAI_ENDPOINT`: Your Azure OpenAI endpoint
- `AZURE_OPENAI_API_KEY`: Your Azure OpenAI API key
- `AZURE_OPENAI_DEPLOYMENT`: Deployment name (default: gpt-4.1)
- `OPENAI_API_VERSION`: API version (default: 2024-02-15-preview)

