import getpass
import os
from typing import List
from typing_extensions import Annotated
from copy import deepcopy

from langchain_core.tools import tool, InjectedToolArg
from langchain_openai import ChatOpenAI
from langchain_core.messages import AIMessage, ToolMessage, HumanMessage

# Set your OpenAI API key
os.environ["OPENAI_API_KEY"] = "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"

# In-memory store for user favorite pets
user_to_pets = {}

@tool(parse_docstring=True)
def update_favorite_pets(
    pets: List[str], user_id: Annotated[str, InjectedToolArg]
) -> str:
    """Add the list of favorite pets.

    Args:
        pets: List of favorite pets to set.
        user_id: User's ID.
    """
    user_to_pets[user_id] = pets
    return f"Updated favorite pets for user {user_id}."

@tool(parse_docstring=True)
def list_favorite_pets(user_id: Annotated[str, InjectedToolArg]) -> List[str]:
    """List favorite pets if any.

    Args:
        user_id: User's ID.
    """
    return user_to_pets.get(user_id, [])

def main():
    # Initialize LLM and bind tools
    llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)
    tools = [update_favorite_pets, list_favorite_pets]
    llm_with_tools = llm.bind_tools(tools)

    # User input
    user_input = "My favorite pets are cats and parrots."

    # Runtime user_id to inject
    runtime_user_id = "user_123"

    # Step 1: LLM generates tool calls (without user_id)
    ai_msg = llm_with_tools.invoke(user_input)
    print("LLM generated tool calls:", ai_msg.tool_calls)

    # Step 2: Inject runtime-only args into each tool call
    injected_tool_calls = []
    for tool_call in ai_msg.tool_calls:
        tool_call_copy = deepcopy(tool_call)
        tool_call_copy["args"]["user_id"] = runtime_user_id
        injected_tool_calls.append(tool_call_copy)

    # Step 3: Execute only the tools requested by the LLM
    tool_map = {tool.name: tool for tool in tools}
    tool_msgs = []
    for call in injected_tool_calls:
        tool_func = tool_map[call["name"]]
        result = tool_func.invoke(call["args"])
        # Wrap result in a ToolMessage to pass back to LLM
        tool_msgs.append(ToolMessage(content=result, tool_call_id=call["id"], name=call["name"]))

    print("Tool execution results:", [msg.content for msg in tool_msgs])

    # Step 4: Pass tool outputs back to the LLM for final response
    # Combine original AI message and tool messages as context
    messages = [ai_msg] + tool_msgs
    final_response = llm_with_tools.invoke(messages)
    print("Final LLM response:", final_response.content)

if __name__ == "__main__":
    main()
