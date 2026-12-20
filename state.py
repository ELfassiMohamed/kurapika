from typing import TypedDict, List, Dict, Annotated
import operator


class AgentState(TypedDict):
    pr_diff: str
    files_to_review: List[str]
    context_gathered: str
    numbered_context: str
    file_lines: Dict[str, List[str]]
    review_draft: str
    unverified_claims: List[str]
    messages: Annotated[List[dict], operator.add]
    is_finished: bool
    needs_human_review: bool
