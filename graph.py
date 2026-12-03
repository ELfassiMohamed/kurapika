import os
import json
from typing import TypedDict, List, Annotated, Literal
import operator
from dotenv import load_dotenv
from openai import OpenAI
from langgraph.graph import StateGraph, END

load_dotenv()

client = OpenAI(
    base_url=os.environ["AZURE_AI_ENDPOINT"],
    api_key=os.environ["AZURE_AI_API_KEY"],
)
MODEL_NAME = "Phi-4-mini-instruct"


# --- 1. State Definition ---
class AgentState(TypedDict):
    pr_diff: str
    context_gathered: str
    review_draft: str
    reflection_feedback: str
    messages: Annotated[List[dict], operator.add]
    is_finished: bool


# --- 2. Tools ---
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_file_content",
            "description": "Retrieves the content of a specific file in the repository.",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "The path to the file, e.g., 'src/auth.py'",
                    }
                },
                "required": ["file_path"],
            },
        },
    }
]


def mock_get_file_content(file_path: str) -> str:
    """Mock tool execution returning sample file content."""
    mock_files = {
        "src/auth.py": (
            "import os\n\n"
            "SECRET_KEY = os.getenv('JWT_SECRET', 'dev-secret')\n\n"
            "def verify_token(token: str) -> bool:\n"
            "    if not token:\n"
            "        return False\n"
            "    return token.startswith('valid_')\n"
        )
    }
    return mock_files.get(file_path, f"File '{file_path}' not found in repository.")


# --- 3. Graph Nodes ---
def analyze_diff(state: AgentState) -> dict:
    """Sends the conversation + PR diff to the model."""
    messages = list(state["messages"])

    # Seed the initial prompt on the first turn
    if not messages:
        messages = [
            {
                "role": "system",
                "content": (
                    "You are AutoReview, an autonomous PR code reviewer. "
                    "Use `get_file_content` to inspect files referenced in the diff "
                    "before writing your final review."
                ),
            },
            {
                "role": "user",
                "content": f"Please review this PR diff:\n\n```diff\n{state['pr_diff']}\n```",
            },
        ]

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        tools=TOOLS,
        tool_choice="auto",
    )

    msg = response.choices[0].message

    # Convert OpenAI Pydantic message to a plain dict for operator.add
    assistant_msg: dict = {"role": "assistant", "content": msg.content or ""}
    if msg.tool_calls:
        assistant_msg["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.function.name,
                    "arguments": tc.function.arguments,
                },
            }
            for tc in msg.tool_calls
        ]

    # On the first turn, also persist the seeded system/user messages
    new_messages = (messages + [assistant_msg]) if not state["messages"] else [assistant_msg]
    return {"messages": new_messages}


def gather_context(state: AgentState) -> dict:
    """Executes any tool calls from the last assistant message."""
    last_message = state["messages"][-1]
    tool_calls = last_message.get("tool_calls", [])

    tool_messages = []
    gathered_chunks = []

    for tc in tool_calls:
        fn_name = tc["function"]["name"]
        args = json.loads(tc["function"]["arguments"])

        if fn_name == "get_file_content":
            result = mock_get_file_content(args["file_path"])
        else:
            result = f"Unknown tool: {fn_name}"

        gathered_chunks.append(f"--- {args.get('file_path', fn_name)} ---\n{result}")
        tool_messages.append(
            {
                "role": "tool",
                "tool_call_id": tc["id"],
                "content": result,
            }
        )

    existing_context = state.get("context_gathered", "")
    updated_context = (existing_context + "\n" + "\n".join(gathered_chunks)).strip()

    return {
        "messages": tool_messages,
        "context_gathered": updated_context,
    }


def finalize(state: AgentState) -> dict:
    """Captures the final review from the last assistant message."""
    last_content = state["messages"][-1].get("content", "")
    return {
        "review_draft": last_content,
        "is_finished": True,
    }


# --- 4. Routing & Graph Compilation ---
def route_after_analyze(state: AgentState) -> Literal["gather_context", "finalize"]:
    last_message = state["messages"][-1]
    if last_message.get("tool_calls"):
        return "gather_context"
    return "finalize"


def build_graph():
    workflow = StateGraph(AgentState)

    workflow.add_node("analyze_diff", analyze_diff)
    workflow.add_node("gather_context", gather_context)
    workflow.add_node("finalize", finalize)

    workflow.set_entry_point("analyze_diff")
    workflow.add_conditional_edges(
        "analyze_diff",
        route_after_analyze,
        {
            "gather_context": "gather_context",
            "finalize": "finalize",
        },
    )
    workflow.add_edge("gather_context", "analyze_diff")
    workflow.add_edge("finalize", END)

    return workflow.compile()
