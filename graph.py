import os
import re
from pathlib import Path
from typing import List, Dict
from dotenv import load_dotenv
from openai import OpenAI, APITimeoutError
from langgraph.graph import StateGraph, END
from state import AgentState

load_dotenv()

client = OpenAI(
    base_url=os.environ["AZURE_AI_ENDPOINT"],
    api_key=os.environ["AZURE_AI_API_KEY"],
    timeout=120.0,
    # The SDK retries twice by default, so a 60s timeout actually hung for
    # ~180s (3x60) before raising. A single hard attempt keeps the worst case
    # at 120s and lets the needs_human_review fallback fire promptly.
    max_retries=0,
)
MODEL_NAME = "Phi-4-mini-instruct"

# Keep the prompt small so a 3.8B model responds quickly and cheaply.
MAX_CONTEXT_CHARS = 40_000  # ~10k tokens
MAX_DIFF_CHARS = 20_000
MAX_OUTPUT_TOKENS = 500


def _clip(text: str, budget: int, label: str) -> str:
    """Hard-cap a prompt section so we never ship megabytes to the model."""
    if len(text) <= budget:
        return text
    print(
        f"✂️ [draft_review] Truncating {label} from {len(text)} to {budget} chars",
        flush=True,
    )
    return text[:budget] + f"\n... [{label} truncated to stay within prompt budget]"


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

    raw_context = "\n".join(raw_chunks).strip()
    numbered_context = "\n".join(numbered_chunks).strip()
    print(
        f"📏 [gather_context] {len(state.get('files_to_review', []))} file(s): "
        f"{len(raw_context)} raw chars, {len(numbered_context)} numbered chars",
        flush=True,
    )

    return {
        # Kept at full size: the deterministic hallucination check compares
        # quotes against this, so truncation here would cause false positives.
        "context_gathered": raw_context,
        "numbered_context": numbered_context,
        "file_lines": file_lines,
        "messages": log_messages,
    }


def draft_review(state: AgentState) -> dict:
    """Stateless single-pass drafter: builds fresh messages from grounded state fields."""
    print("✍️ [draft_review] Starting...", flush=True)
    diff_text = _clip(state["pr_diff"], MAX_DIFF_CHARS, "diff")
    context_text = _clip(
        state["numbered_context"] or "(none)", MAX_CONTEXT_CHARS, "file context"
    )
    print(
        f"📏 [draft_review] prompt size: {len(diff_text)} diff chars + "
        f"{len(context_text)} context chars",
        flush=True,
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
                f"### PR Diff\n```diff\n{diff_text}\n```\n\n"
                f"### Numbered File Context\n{context_text}"
            ),
        },
    ]

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            temperature=0.2,
            max_tokens=MAX_OUTPUT_TOKENS,
        )
        review_text = response.choices[0].message.content or ""
    except APITimeoutError:
        print("⚠️ [draft_review] API timeout, marking for human review", flush=True)
        return {
            "review_draft": "API timeout while drafting review.",
            "needs_human_review": True,
        }
    except Exception as exc:  # noqa: BLE001 - never let a draft failure kill the run
        print(f"⚠️ [draft_review] API error ({exc}), marking for human review", flush=True)
        return {
            "review_draft": f"API error while drafting review: {exc}",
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

    for match in re.finditer(r"([\w./\\-]+\.py):(\d+)", draft):
        path, line_str = match.group(1), match.group(2)
        line_num = int(line_str)
        if path not in file_lines:
            unverified.append(f"Referenced unknown file `{path}:{line_num}`.")
        elif line_num < 1 or line_num > len(file_lines[path]):
            unverified.append(
                f"Line {line_num} out of range for `{path}` (1-{len(file_lines[path])})."
            )

    for block in re.findall(r"```(?:\w+)?\n(.*?)```", draft, re.DOTALL):
        for line in block.splitlines():
            stripped = line.strip()
            if len(stripped) >= 12 and not stripped.startswith("#"):
                if stripped not in raw_context:
                    unverified.append(f"Fenced code not found verbatim in file: `{stripped}`")

    for inline in re.findall(r"`([^`\n]{12,})`", draft):
        if any(ch in inline for ch in ("(", "=", "[", ".")) and ":" not in inline[:15]:
            if inline not in raw_context:
                unverified.append(f"Inline code not found verbatim in file: `{inline}`")

    return list(dict.fromkeys(unverified))


def finalize(state: AgentState) -> dict:
    """Runs deterministic hallucination check and finalizes the review."""
    print("🏁 [finalize] Starting...", flush=True)
    draft = state.get("review_draft", "")
    unverified = check_hallucinations(
        draft,
        state.get("file_lines", {}),
        state.get("context_gathered", ""),
    )

    needs_human = state.get("needs_human_review", False) or bool(unverified)
    if needs_human:
        banner = "⚠️ [UNVERIFIED / NEEDS HUMAN REVIEW] ⚠️\n\n"
        if not draft.startswith("⚠️"):
            draft = banner + draft

    return {
        "review_draft": draft,
        "unverified_claims": unverified,
        "needs_human_review": needs_human,
        "is_finished": True,
    }


# --- 3. Single-Pass Graph Compilation ---
def build_graph():
    workflow = StateGraph(AgentState)

    workflow.add_node("parse_diff", parse_diff)
    workflow.add_node("gather_context", gather_context)
    workflow.add_node("draft_review", draft_review)
    workflow.add_node("finalize", finalize)

    workflow.set_entry_point("parse_diff")
    workflow.add_edge("parse_diff", "gather_context")
    workflow.add_edge("gather_context", "draft_review")
    workflow.add_edge("draft_review", "finalize")
    workflow.add_edge("finalize", END)

    return workflow.compile()
