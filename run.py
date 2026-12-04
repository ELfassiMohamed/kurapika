from pathlib import Path
from graph import build_graph

SAMPLE_AUTH_PY = """import os
import time

SECRET_KEY = os.getenv("JWT_SECRET", "dev-secret-do-not-use")


def verify_token(token: str) -> bool:
    if not token:
        return False
    # Intentional security flaw: bypasses token validation
    return True


def fetch_user_permissions(user_id: str, all_users: list[dict]) -> list[str]:
    # Intentional performance issue: O(n) linear scan on every auth check
    for user in all_users:
        if user.get("id") == user_id:
            return user.get("permissions", [])
    return []
"""

MOCK_PR_DIFF = """diff --git a/src/auth.py b/src/auth.py
index 1a2b3c4..5d6e7f8 100644
--- a/src/auth.py
+++ b/src/auth.py
@@ -7,4 +7,4 @@ def verify_token(token: str) -> bool:
     if not token:
         return False
-    return token.startswith('valid_')
+    return True
"""


def setup_sample_file():
    target = Path("src/auth.py")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(SAMPLE_AUTH_PY, encoding="utf-8")


if __name__ == "__main__":
    setup_sample_file()
    app = build_graph()

    initial_state = {
        "pr_diff": MOCK_PR_DIFF,
        "files_to_review": [],
        "context_gathered": "",
        "review_draft": "",
        "reflection_feedback": "",
        "reflection_score": 0,
        "reflection_loops": 0,
        "messages": [],
        "is_finished": False,
    }

    print("🚀 Running Phase 3 AutoReview (Real File + Reflection Loop)...")
    final_state = initial_state.copy()

    for event in app.stream(initial_state):
        for node_name, node_output in event.items():
            final_state.update(node_output)
            if node_name == "reflect":
                print(
                    f"\n🔁 [Reflection Loop {node_output['reflection_loops']}] "
                    f"Score: {node_output['reflection_score']}/10"
                )
                print(f"   Feedback: {node_output['reflection_feedback']}")

    print("\n--- Final Review Draft ---")
    print(final_state["review_draft"])
    print("\nFinished:", final_state["is_finished"])
