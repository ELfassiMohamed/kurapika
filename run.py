import difflib
from pathlib import Path
from graph import build_graph

AUTH_BEFORE = """import os
import sqlite3

SECRET_KEY = os.getenv("JWT_SECRET")


def authenticate_user(username: str, password: str) -> bool:
    conn = sqlite3.connect("users.db")
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM users WHERE username = ? AND password = ?", (username, password))
    row = cursor.fetchone()
    conn.close()
    return row is not None
"""

AUTH_AFTER = """import os
import sqlite3

SECRET_KEY = "hardcoded-super-secret-jwt-key"
ADMIN_USER = "admin"
ADMIN_PASS = "admin1234"


def authenticate_user(username: str, password: str) -> bool:
    if username == ADMIN_USER and password == ADMIN_PASS:
        return True
    conn = sqlite3.connect("users.db")
    cursor = conn.cursor()
    query = "SELECT * FROM users WHERE username = '" + username + "' AND password = '" + password + "'"
    cursor.execute(query)
    row = cursor.fetchone()
    conn.close()
    return row is not None
"""


def setup_fixture_and_diff() -> str:
    """Writes AUTH_AFTER to src/auth.py and generates a real unified_diff."""
    target = Path("src/auth.py")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(AUTH_AFTER, encoding="utf-8")

    diff_lines = difflib.unified_diff(
        AUTH_BEFORE.splitlines(keepends=True),
        AUTH_AFTER.splitlines(keepends=True),
        fromfile="a/src/auth.py",
        tofile="b/src/auth.py",
    )
    return "diff --git a/src/auth.py b/src/auth.py\n" + "".join(diff_lines)


if __name__ == "__main__":
    pr_diff = setup_fixture_and_diff()
    app = build_graph()

    initial_state = {
        "pr_diff": pr_diff,
        "files_to_review": [],
        "context_gathered": "",
        "numbered_context": "",
        "file_lines": {},
        "review_draft": "",
        "reflection_feedback": "",
        "reflection_score": 0,
        "hallucination_score": 0,
        "unverified_claims": [],
        "reflection_loops": 0,
        "messages": [],
        "is_finished": False,
        "needs_human_review": False,
    }

    print("🚀 Running Refactored AutoReview...")
    final_state = initial_state.copy()

    for event in app.stream(initial_state):
        for node_name, node_output in event.items():
            final_state.update(node_output)
            if node_name == "reflect":
                print(
                    f"\n🔁 [Loop {node_output['reflection_loops']}] "
                    f"Score: {node_output['reflection_score']}/10 | "
                    f"Hallucination: {node_output['hallucination_score']}/10"
                )
                if node_output["unverified_claims"]:
                    print("   Unverified claims:", node_output["unverified_claims"])
                print("   Feedback:", node_output["reflection_feedback"])

    print("\n--- Final Review Draft ---")
    print(final_state["review_draft"])
    print("\nFinished:", final_state["is_finished"])
    print("Needs Human Review:", final_state["needs_human_review"])
