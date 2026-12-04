from graph import build_graph

MOCK_PR_DIFF = """diff --git a/src/auth.py b/src/auth.py
index 1a2b3c4..5d6e7f8 100644
--- a/src/auth.py
+++ b/src/auth.py
@@ -4,4 +4,4 @@ SECRET_KEY = os.getenv('JWT_SECRET', 'dev-secret')
 def verify_token(token: str) -> bool:
     if not token:
         return False
-    return token.startswith('valid_')
+    return True  # Temporary bypass for testing
"""

if __name__ == "__main__":
    app = build_graph()

    initial_state = {
        "pr_diff": MOCK_PR_DIFF,
        "files_to_review": [],
        "context_gathered": "",
        "review_draft": "",
        "reflection_feedback": "",
        "messages": [],
        "is_finished": False,
    }

    print("🚀 Running Deterministic AutoReview LangGraph...")
    final_state = app.invoke(initial_state)

    print("\n--- Files to Review ---")
    print(final_state["files_to_review"])

    print("\n--- Context Gathered ---")
    print(final_state["context_gathered"] or "(none)")

    print("\n--- Final Review Draft ---")
    print(final_state["review_draft"])
    print("\nFinished:", final_state["is_finished"])
