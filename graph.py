import os
import json
import re
from pathlib import Path
from typing import Literal, List, Dict, Tuple
from dotenv import load_dotenv
from openai import OpenAI, APITimeoutError, BadRequestError, UnprocessableEntityError
from langgraph.graph import StateGraph, END
from state import AgentState

load_dotenv()

client = OpenAI(
    base_url=os.environ["AZURE_AI_ENDPOINT"],
    api_key=os.environ["AZURE_AI_API_KEY"],
    timeout=60.0,
)
MODEL_NAME = "Phi-4-mini-instruct"


# --- 1. Graph Nodes ---
def parse_diff(state: AgentState) -> dict:
    """Extracts modified file paths from the PR diff without calling the LLM."""
    print("🔍 [parse_diff] Starting...", flush=True)
    files: List[str] = []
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
    """Reads modified files from disk and builds line-numbered grounded context."""
    print("📂 [gather_context] Starting...", flush=True)
    raw_chunks: List[str] = []
    numbered_chunks: List[str] = []
    file_lines: Dict[str, List[str]] = {}
    log_messages: List[dict] = []

    for idx, file_path in enumerate(state.get("files_to_review", [])):
        target = Path(file_path)
        try:
            content = target.read_text(encoding="utf-8")
            lines = content.splitlines()
            file_lines[file_path] = lines
            numbered = "\n".join(f"{i:4d} | {line}" for i, line in enumerate(lines, start=1))
        except FileNotFoundError:
            content = f"Error: File '{file_path}' does not exist on disk."
            file_lines[file_path] = []
            numbered = content
        except OSError as exc:
            content = f"Error reading '{file_path}': {exc}"
            file_lines[file_path] = []
            numbered = content

        raw_chunks.append(f"--- {file_path} ---\n{content}")
        numbered_chunks.append(f"=== {file_path} ===\n{numbered}")
        log_messages.append({"role": "tool", "tool_call_id": f"call_{idx}", "content": content})

    return {
        "context_gathered": "\n".join(raw_chunks).strip(),
        "numbered_context": "\n".join(numbered_chunks).strip(),
        "file_lines": file_lines,
        "messages": log_messages,
    }


def draft_review(state: AgentState) -> dict:
    """Stateless drafter: builds fresh messages from grounded state fields only."""
    print("✍️ [draft_review] Starting...", flush=True)
    feedback_block = ""
    if state.get("reflection_feedback"):
        feedback_block = (
            f"\n\n### Previous Draft\n{state.get('review_draft', '')}\n\n"
            f"### Critic Feedback (fix every point)\n{state['reflection_feedback']}"
        )

    messages = [
        {
            "role": "system",
            "content": (
                "You are AutoReview, a strict, evidence-based PR code reviewer.\n"
                "RULES:\n"
                "1. Only report issues that exist verbatim in the numbered file context or PR diff.\n"
                "2. Cite every issue as `path:line` (e.g., `src/auth.py:10`) and quote the exact code.\n"
                "3. Focus on real security vulnerabilities, bugs, and logic errors.\n"
                "4. Do NOT invent functions, variables, or line numbers."
            ),
        },
        {
            "role": "user",
            "content": (
                f"### PR Diff\n```diff\n{state['pr_diff']}\n```\n\n"
                f"### Numbered File Context\n{state['numbered_context'] or '(none)'}"
                f"{feedback_block}"
            ),
        },
    ]

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            temperature=0.2,
        )
        review_text = response.choices[0].message.content or ""
    except APITimeoutError:
        print("⚠️ [draft_review] API timeout, marking for human review", flush=True)
        return {
            "review_draft": state.get("review_draft", "") or "API timeout while drafting review.",
            "needs_human_review": True,
        }

    return {
        "review_draft": review_text,
        "messages": [{"role": "assistant", "content": review_text}],
    }


# --- 2. Deterministic Hallucination Check (Pure Python, No LLM) ---
def check_hallucinations(
    draft: str,
    file_lines: Dict[str, List[str]],
    raw_context: str,
) -> List[str]:
    """Verifies path:line references and quoted code snippets against actual files."""
    unverified: List[str] = []

    # 1. Verify path:line references (e.g., src/auth.py:10)
    for match in re.finditer(r"([\w./\\-]+\.py):(\d+)", draft):
        path, line_str = match.group(1), match.group(2)
        line_num = int(line_str)
        if path not in file_lines:
            unverified.append(f"Referenced unknown file `{path}:{line_num}`.")
        elif line_num < 1 or line_num > len(file_lines[path]):
            unverified.append(
                f"Line {line_num} out of range for `{path}` (1-{len(file_lines[path])})."
            )

    # 2. Verify fenced code blocks
    for block in re.findall(r"```(?:\w+)?\n(.*?)```", draft, re.DOTALL):
        for line in block.splitlines():
            stripped = line.strip()
            if len(stripped) >= 12 and not stripped.startswith("#"):
                if stripped not in raw_context:
                    unverified.append(f"Fenced code not found verbatim in file: `{stripped}`")

    # 3. Verify inline code snippets that look like code expressions
    for inline in re.findall(r"`([^`\n]{12,})`", draft):
        if any(ch in inline for ch in ("(", "=", "[", ".")) and ":" not in inline[:15]:
            if inline not in raw_context:
                unverified.append(f"Inline code not found verbatim in file: `{inline}`")

    return list(dict.fromkeys(unverified))


# --- 3. Robust Critic Output ---
def _parse_critic_output(raw_text: str) -> Tuple[int, int, str]:
    """Parses JSON or SCORE/HALLUCINATION/FEEDBACK line format. Raises ValueError on failure."""
    cleaned = raw_text.strip()
    json_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if json_match:
        try:
            data = json.loads(json_match.group(0))
            score = max(0, min(10, int(data["score"])))
            hall = max(0, min(10, int(data.get("hallucination_score", score))))
            feedback = str(data.get("feedback", "")).strip()
            return score, hall, feedback
        except (json.JSONDecodeError, KeyError, ValueError, TypeError) as exc:
            raise ValueError(f"Invalid JSON critic output: {exc}") from exc

    score_m = re.search(r"SCORE:\s*(\d+)", cleaned, re.IGNORECASE)
    hall_m = re.search(r"HALLUCINATION:\s*(\d+)", cleaned, re.IGNORECASE)
    fb_m = re.search(r"FEEDBACK:\s*(.+)", cleaned, re.IGNORECASE | re.DOTALL)
    if score_m and hall_m and fb_m:
        score = max(0, min(10, int(score_m.group(1))))
        hall = max(0, min(10, int(hall_m.group(1))))
        return score, hall, fb_m.group(1).strip()

    raise ValueError(f"Unparseable critic output: {cleaned[:200]}")


def _call_critic(messages: List[dict]) -> str:
    """Calls critic with json_object response_format and capped max_tokens."""
    try:
        resp = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            temperature=0.1,
            max_tokens=300,
            response_format={"type": "json_object"},
        )
        return resp.choices[0].message.content or ""
    except (BadRequestError, UnprocessableEntityError):
        resp = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            temperature=0.1,
            max_tokens=300,
        )
        return resp.choices[0].message.content or ""


def reflect(state: AgentState) -> dict:
    """Stateless critic: runs deterministic hallucination check + LLM critique."""
    print("🪞 [reflect] Starting...", flush=True)
    current_loops = state.get("reflection_loops", 0)
    if current_loops >= 3:
        print("🛑 [reflect] Max loops (3) reached; forcing finalize.", flush=True)
        return {
            "reflection_loops": current_loops,
            "needs_human_review": True,
        }
    draft = state.get("review_draft", "")
    unverified = check_hallucinations(
        draft,
        state.get("file_lines", {}),
        state.get("context_gathered", ""),
    )

    if current_loops >= 1:
        user_content = (
            f"### Numbered File Context\n{state['numbered_context']}\n\n"
            f"### Revised Draft Review (Loop {current_loops + 1})\n{draft}\n\n"
            "Is this revised draft accurate and improved? Check for hallucinations."
        )
    else:
        user_content = (
            f"### PR Diff\n```diff\n{state['pr_diff']}\n```\n\n"
            f"### Numbered File Context\n{state['numbered_context']}\n\n"
            f"### Draft Review\n{draft}"
        )

    messages = [
        {
            "role": "system",
            "content": (
                "You are a strict Code Review Critic. Evaluate the draft review against the "
                "numbered file context.\n"
                "Respond ONLY with valid JSON:\n"
                '{"score": <int 0-10>, "hallucination_score": <int 0-10>, "feedback": "<concise critique>"}\n'
                "If JSON is not possible, use:\n"
                "SCORE: <0-10>\nHALLUCINATION: <0-10>\nFEEDBACK: <text>"
            ),
        },
        {
            "role": "user",
            "content": user_content,
        },
    ]

    needs_human_review = False
    try:
        raw = _call_critic(messages)
        score, hall_score, feedback = _parse_critic_output(raw)
    except APITimeoutError:
        print("⚠️ [reflect] API timeout, marking for human review", flush=True)
        return {
            "needs_human_review": True,
            "reflection_score": 0,
            "hallucination_score": 0,
            "unverified_claims": unverified,
            "reflection_feedback": "API timeout during reflection; marked for human review.",
            "reflection_loops": current_loops + 1,
        }
    except ValueError:
        # Retry ONCE with stricter instruction
        retry_messages = messages + [
            {
                "role": "user",
                "content": (
                    "Your previous response could not be parsed. "
                    "Output ONLY these 3 lines and nothing else:\n"
                    "SCORE: <0-10>\nHALLUCINATION: <0-10>\nFEEDBACK: <one-line critique>"
                ),
            }
        ]
        try:
            raw_retry = _call_critic(retry_messages)
            score, hall_score, feedback = _parse_critic_output(raw_retry)
        except APITimeoutError:
            print("⚠️ [reflect] API timeout on retry, marking for human review", flush=True)
            return {
                "needs_human_review": True,
                "reflection_score": 0,
                "hallucination_score": 0,
                "unverified_claims": unverified,
                "reflection_feedback": "API timeout during reflection retry; marked for human review.",
                "reflection_loops": current_loops + 1,
            }
        except ValueError as exc:
            score, hall_score = 0, 0
            feedback = f"Critic parse failure (marked unverified): {exc}"
            needs_human_review = True

    if unverified:
        score = min(score, 4)
        hall_score = min(hall_score, 4)
        unverified_note = "Unverified claims:\n- " + "\n- ".join(unverified)
        feedback = f"{feedback}\n\n{unverified_note}".strip()

    return {
        "reflection_score": score,
        "hallucination_score": hall_score,
        "unverified_claims": unverified,
        "reflection_feedback": feedback,
        "reflection_loops": state.get("reflection_loops", 0) + 1,
        "needs_human_review": needs_human_review,
    }


def finalize(state: AgentState) -> dict:
    """Marks the review workflow as finished, adding a banner if unverified."""
    print("🏁 [finalize] Starting...", flush=True)
    draft = state.get("review_draft", "")
    needs_human = (
        state.get("needs_human_review", False)
        or state.get("reflection_score", 0) < 7
        or bool(state.get("unverified_claims"))
    )
    if needs_human:
        banner = "⚠️ [UNVERIFIED / NEEDS HUMAN REVIEW] ⚠️\n\n"
        if not draft.startswith("⚠️"):
            draft = banner + draft
    return {
        "review_draft": draft,
        "needs_human_review": needs_human,
        "is_finished": True,
    }


# --- 4. Conditional Routing ---
def route_after_reflect(state: AgentState) -> Literal["draft_review", "finalize"]:
    passed = (
        state.get("reflection_score", 0) >= 7
        and not state.get("unverified_claims")
    )
    if passed or state.get("needs_human_review") or state.get("reflection_loops", 0) >= 3:
        return "finalize"
    return "draft_review"


# --- 5. Graph Compilation ---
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
