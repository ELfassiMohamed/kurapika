import os
from dotenv import load_dotenv
from openai import OpenAI
from langgraph.graph import StateGraph, END
from state import AgentState

load_dotenv()

client = OpenAI(
    base_url=os.environ["AZURE_AI_ENDPOINT"],
    api_key=os.environ["AZURE_AI_API_KEY"],
)
MODEL_NAME = "Phi-4-mini-instruct"


# --- 1. Mock Tool Execution ---
def execute_mock_tool(tool_name: str, args: dict) -> str:
    """Executes a mock tool by name."""
    if tool_name == "get_file_content":
        file_path = args.get("file_path", "")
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
    return f"Unknown tool: {tool_name}"


# --- 2. Graph Nodes ---
def parse_diff(state: AgentState) -> dict:
    """Extracts modified file paths from the PR diff without calling the LLM."""
    files = []
    seen = set()

    for line in state["pr_diff"].splitlines():
        path = None
        if line.startswith("diff --git a/"):
            # Format: diff --git a/path/to/file b/path/to/file
            parts = line.split(" b/", 1)
            if len(parts) == 2:
                path = parts[1].strip()
        elif line.startswith("+++ b/"):
            path = line[len("+++ b/") :].strip()

        if path and path != "/dev/null" and path not in seen:
            seen.add(path)
            files.append(path)

    return {"files_to_review": files}


def gather_context(state: AgentState) -> dict:
    """Deterministically fetches file contents for all files_to_review."""
    tool_messages = []
    gathered_chunks = []

    for idx, file_path in enumerate(state.get("files_to_review", [])):
        result = execute_mock_tool("get_file_content", {"file_path": file_path})
        gathered_chunks.append(f"--- {file_path} ---\n{result}")
        tool_messages.append(
            {
                "role": "tool",
                "tool_call_id": f"call_{idx}",
                "content": result,
            }
        )

    return {
        "messages": tool_messages,
        "context_gathered": "\n".join(gathered_chunks).strip(),
    }


def analyze_diff(state: AgentState) -> dict:
    """Sends the diff and gathered context to the LLM to draft the review."""
    messages = [
        {
            "role": "system",
            "content": (
                "You are AutoReview, an expert PR code reviewer. "
                "Analyze the PR diff alongside the full file context provided, "
                "and write a concise, actionable code review highlighting any bugs, "
                "security risks, or regressions."
            ),
        },
        {
            "role": "user",
            "content": (
                f"### PR Diff\n```diff\n{state['pr_diff']}\n```\n\n"
                f"### Full File Context\n{state['context_gathered'] or '(none)'}"
            ),
        },
    ]

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
    )

    review_text = response.choices[0].message.content or ""
    return {
        "messages": [{"role": "assistant", "content": review_text}],
        "review_draft": review_text,
    }


def finalize(state: AgentState) -> dict:
    """Marks the review workflow as finished."""
    return {"is_finished": True}


# --- 3. Deterministic Graph Compilation ---
def build_graph():
    workflow = StateGraph(AgentState)

    workflow.add_node("parse_diff", parse_diff)
    workflow.add_node("gather_context", gather_context)
    workflow.add_node("analyze_diff", analyze_diff)
    workflow.add_node("finalize", finalize)

    workflow.set_entry_point("parse_diff")
    workflow.add_edge("parse_diff", "gather_context")
    workflow.add_edge("gather_context", "analyze_diff")
    workflow.add_edge("analyze_diff", "finalize")
    workflow.add_edge("finalize", END)

    return workflow.compile()
