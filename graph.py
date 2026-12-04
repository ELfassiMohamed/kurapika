import os
import json
import re
from pathlib import Path
from typing import Literal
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


# --- 1. Graph Nodes ---
def parse_diff(state: AgentState) -> dict:
    """Extracts modified file paths from the PR diff without calling the LLM."""
    files = []
    seen = set()

    for line in state["pr_diff"].splitlines():
        path = None
        if line.startswith("diff --git a/"):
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
    """Reads the actual modified files from the local filesystem using pathlib."""
    tool_messages = []
    gathered_chunks = []

    for idx, file_path in enumerate(state.get("files_to_review", [])):
        target = Path(file_path)
        try:
            content = target.read_text(encoding="utf-8")
        except FileNotFoundError:
            content = f"Error: File '{file_path}' does not exist on disk."
        except OSError as exc:
            content = f"Error reading '{file_path}': {exc}"

        gathered_chunks.append(f"--- {file_path} ---\n{content}")
        tool_messages.append(
            {
                "role": "tool",
                "tool_call_id": f"call_{idx}",
                "content": content,
            }
        )

    return {
        "messages": tool_messages,
        "context_gathered": "\n".join(gathered_chunks).strip(),
    }


def draft_review(state: AgentState) -> dict:
    """Drafts or revises the code review using the diff, context, and any reflection feedback."""
    feedback_section = ""
    if state.get("reflection_feedback"):
        feedback_section = (
            f"\n\n### Previous Review Draft\n{state.get('review_draft', '')}\n\n"
            f"### Critic Feedback (address these points)\n{state['reflection_feedback']}"
        )

    messages = [
        {
            "role": "system",
            "content": (
                "You are AutoReview, an expert PR code reviewer. "
                "Analyze the PR diff alongside the full file context provided, "
                "and write a concise, actionable code review highlighting real bugs, "
                "security risks, and performance issues. Avoid pedantic style nitpicks."
            ),
        },
        {
            "role": "user",
            "content": (
                f"### PR Diff\n```diff\n{state['pr_diff']}\n```\n\n"
                f"### Full File Context\n{state['context_gathered'] or '(none)'}"
                f"{feedback_section}"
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


def _parse_reflection_json(raw_text: str) -> tuple[int, str]:
    """Extracts score (0-10) and feedback from the critic's response."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)

    try:
        data = json.loads(cleaned)
        score = int(data.get("score", 5))
        score = max(0, min(10, score))
        feedback = str(data.get("feedback", "")).strip()
        return score, feedback
    except (json.JSONDecodeError, ValueError, TypeError):
        return 7, f"Critic returned non-JSON output; accepting draft. Raw: {raw_text[:200]}"


def reflect(state: AgentState) -> dict:
    """Critiques the draft review for hallucinations, pedantry, missing context, and actionability."""
    messages = [
        {
            "role": "system",
            "content": (
                "You are a strict Code Review Critic. Evaluate the draft review against the PR diff "
                "and full file context on four criteria:\n"
                "1. Hallucinations (claiming bugs that don't exist)\n"
                "2. Pedantry (focusing on style over logic/security/performance)\n"
                "3. Missing context (ignoring relevant parts of the full file)\n"
                "4. Actionability (clear, concrete fixes)\n\n"
                "Respond ONLY with valid JSON: {\"score\": <int 0-10>, \"feedback\": \"<concise critique>\"}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"### PR Diff\n```diff\n{state['pr_diff']}\n```\n\n"
                f"### Full File Context\n{state['context_gathered'] or '(none)'}\n\n"
                f"### Draft Review to Critique\n{state['review_draft']}"
            ),
        },
    ]

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
    )

    raw_text = response.choices[0].message.content or ""
    score, feedback = _parse_reflection_json(raw_text)

    return {
        "reflection_score": score,
        "reflection_feedback": feedback,
        "reflection_loops": state.get("reflection_loops", 0) + 1,
    }


def finalize(state: AgentState) -> dict:
    """Marks the review workflow as finished."""
    return {"is_finished": True}


# --- 2. Conditional Routing ---
def route_after_reflect(state: AgentState) -> Literal["draft_review", "finalize"]:
    if state.get("reflection_score", 0) < 7 and state.get("reflection_loops", 0) < 3:
        return "draft_review"
    return "finalize"


# --- 3. Graph Compilation ---
def build_graph():
    workflow = StateGraph(AgentState)

    workflow.add_node("parse_diff", parse_diff)
    workflow.add_node("gather_context", gather_context)
    workflow.add_node("draft_review", draft_review)
    workflow.add_node("reflect", reflect)
    workflow.add_node("finalize", finalize)

    workflow.set_entry_point("parse_diff")
    workflow.add_edge("parse_diff", "gather_context")
    workflow.add_edge("gather_context", "draft_review")
    workflow.add_edge("draft_review", "reflect")
    workflow.add_conditional_edges(
        "reflect",
        route_after_reflect,
        {
            "draft_review": "draft_review",
            "finalize": "finalize",
        },
    )
    workflow.add_edge("finalize", END)

    return workflow.compile()
