from typing import TypedDict, List, Annotated
import operator


class AgentState(TypedDict):
    pr_diff: str
    files_to_review: List[str]
    context_gathered: str
    review_draft: str
    reflection_feedback: str
    reflection_score: int
    reflection_loops: int
    messages: Annotated[List[dict], operator.add]
    is_finished: bool
