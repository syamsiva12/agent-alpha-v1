"""
Tools module for the autonomous agent system.
Contains all tool implementations for code execution, command execution, and file operations.
"""

import subprocess
import platform
from langchain_core.tools import tool
from langchain_experimental.utilities import PythonREPL
from typing import Dict, Any
import os


@tool
def execute_python_code(code: str) -> str:
    """
    Execute Python code using Python REPL.
    
    Args:
        code (str): Python code to execute
        
    Returns:
        str: Output from code execution
    """
    try:
        result = PythonREPL().run(code)
        return str(result)
    except Exception as e:
        return f"Error executing Python code: {str(e)}"


@tool
def execute_command(os_name: str, command: str) -> Dict[str, Any]:
    """
    Execute a terminal command based on the provided operating system.
    
    Args:
        os_name (str): Operating system name ('windows', 'linux', or 'mac').
        command (str): Command to execute.
    
    Returns:
        dict: Contains stdout, stderr, and returncode.
    """
    try:
        # Normalize OS name
        os_name = os_name.lower()

        # Choose shell based on OS
        if os_name == "windows":
            result = subprocess.run(
                ["cmd", "/c", command],
                capture_output=True,
                text=True,
                shell=True
            )
        elif os_name in ["linux", "mac", "darwin"]:
            result = subprocess.run(
                ["/bin/bash", "-c", command],
                capture_output=True,
                text=True
            )
        else:
            raise ValueError(f"Unsupported OS: {os_name}")

        return {
            "stdout": result.stdout.strip(),
            "stderr": result.stderr.strip(),
            "returncode": result.returncode
        }

    except Exception as e:
        return {"error": str(e)}

from langchain_community.tools import DuckDuckGoSearchResults

search = DuckDuckGoSearchResults()


@tool 
def search_web(query: str) -> str:
    """
    Search the web for information using DuckDuckGo.
    
    Args:
        query (str): Search query.
        
    Returns:
        str: Search results.

    """
    return search.invoke(query)


# Export all tools for easy import
ALL_TOOLS = [
    execute_python_code,
    execute_command,
    search_web,

]

