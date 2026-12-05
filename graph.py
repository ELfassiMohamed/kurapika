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


def _add_line_numbers(text: str) -> str:
    """Adds 1-based line numbers to context so the reviewer can cite exact lines."""
    if not text:
        return "(none)"
    return "\n".join(f"{i}: {line}" for i, line in enumerate(text.splitlines(), start=1))


def draft_review(state: AgentState) -> dict:
    """Drafts or revises the code review using strict grounding to prevent hallucinations."""
    feedback_section = ""
    if state.get("reflection_feedback"):
        feedback_section = (
            f"\n\n### Previous Review Draft\n{state.get('review_draft', '')}\n\n"
            f"### Critic Feedback (address these points)\n{state['reflection_feedback']}"
        )

    numbered_context = _add_line_numbers(state.get("context_gathered", ""))

    messages = [
        {
            "role": "system",
            "content": (
                "You are AutoReview, a strict, evidence-based PR code reviewer.\n"
                "RULES:\n"
                "1. You MUST only review the actual code shown in the diff and context.\n"
                "2. DO NOT invent issues that aren't in the code.\n"
                "3. Focus on REAL security vulnerabilities, performance issues, and bugs.\n"
                "4. If you're unsure about something, say 'I need more context' instead of guessing.\n"
                "5. Verification step: For EVERY issue you report, you MUST list the exact line number(s) "
                "and quote the offending code snippet."
            ),
        },
        {
            "role": "user",
            "content": (
                f"### PR Diff\n```diff\n{state['pr_diff']}\n```\n\n"
                f"### Full File Context (with line numbers)\n{numbered_context}"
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


def _parse_reflection_response(raw_text: str) -> tuple[int, int, str]:
    """Extracts score, hallucination_score, and feedback from JSON or simpler fallback format."""
    cleaned = raw_text.strip()

    # 1. Try extracting JSON object (even if wrapped in markdown code blocks)
    json_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if json_match:
        try:
            data = json.loads(json_match.group(0))
            print(f"[DEBUG reflect] Parsed JSON: {data}")
            score = max(0, min(10, int(data.get("score", 5))))
            hallucination_score = max(0, min(10, int(data.get("hallucination_score", score))))
            feedback = str(data.get("feedback", "")).strip()
            return score, hallucination_score, feedback
        except (json.JSONDecodeError, ValueError, TypeError) as exc:
            print(f"[DEBUG reflect] JSON parsing failed: {exc}")
    else:
        print("[DEBUG reflect] No JSON object found in response.")

    # 2. Fallback: ask the LLM for a simpler key-value format
    fallback_resp = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": (
                    "Convert the following critique into this exact 3-line format:\n"
                    "Score: <int 0-10>\n"
                    "Hallucination Score: <int 0-10>\n"
                    "Feedback: <one-line summary>"
                ),
            },
            {"role": "user", "content": raw_text},
        ],
    )
    fallback_text = fallback_resp.choices[0].message.content or ""
    print(f"[DEBUG reflect] Fallback response:\n{fallback_text}")

    score_m = re.search(r"Score:\s*(\d+)", fallback_text, re.IGNORECASE)
    hall_m = re.search(r"Hallucination Score:\s*(\d+)", fallback_text, re.IGNORECASE)
    fb_m = re.search(r"Feedback:\s*(.+)", fallback_text, re.IGNORECASE | re.DOTALL)

    score = max(0, min(10, int(score_m.group(1)))) if score_m else 5
    hallucination_score = max(0, min(10, int(hall_m.group(1)))) if hall_m else score
    feedback = fb_m.group(1).strip() if fb_m else fallback_text.strip()
    return score, hallucination_score, feedback


def reflect(state: AgentState) -> dict:
    """Critiques the draft review, with strict hallucination and line-number verification."""
    numbered_context = _add_line_numbers(state.get("context_gathered", ""))

    messages = [
        {
            "role": "system",
            "content": (
                "You are a strict Code Review Critic. Evaluate the draft review against the PR diff "
                "and numbered file context:\n"
                "1. Verify that every issue mentioned actually exists in the provided code.\n"
                "2. Check that line numbers match the actual code.\n"
                "3. Penalize heavily if the review mentions issues not present in the code.\n"
                "4. Check that real security/performance/bug issues were not missed.\n\n"
                "Respond ONLY with a valid JSON object (no markdown, no extra text):\n"
                '{"score": <int 0-10>, "hallucination_score": <int 0-10 where 10 = zero hallucinations>, '
                '"feedback": "<concise critique>"}'
            ),
        },
        {
            "role": "user",
            "content": (
                f"### PR Diff\n```diff\n{state['pr_diff']}\n```\n\n"
                f"### Full File Context (with line numbers)\n{numbered_context}\n\n"
                f"### Draft Review to Critique\n{state['review_draft']}"
            ),
        },
    ]

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
    )

    raw_text = response.choices[0].message.content or ""
    print(f"\n[DEBUG reflect] Raw LLM response:\n{raw_text}\n")

    score, hallucination_score, feedback = _parse_reflection_response(raw_text)
    print(
        f"[DEBUG reflect] Hallucination Check -> "
        f"hallucination_score={hallucination_score}/10, overall_score={score}/10"
    )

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
