import argparse
import difflib
from pathlib import Path
from graph import build_graph
from github_client import fetch_pr_diff, post_pr_comment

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


def setup_local_fixture() -> str:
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


def parse_args():
    parser = argparse.ArgumentParser(description="AutoReview: Single-pass AI PR Reviewer")
    parser.add_argument(
        "--mode",
        choices=["local", "github"],
        default="local",
        help="Run against local fixture files or a live GitHub PR (default: local)",
    )
    parser.add_argument("--owner", help="GitHub repository owner (required for --mode github)")
    parser.add_argument("--repo", help="GitHub repository name (required for --mode github)")
    parser.add_argument("--pr-number", type=int, help="GitHub PR number (required for --mode github)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.mode == "github":
        if not (args.owner and args.repo and args.pr_number):
            raise SystemExit("Error: --owner, --repo, and --pr-number are required for --mode github")
        print(f"🌐 Fetching PR #{args.pr_number} from {args.owner}/{args.repo}...")
        pr_diff = fetch_pr_diff(args.owner, args.repo, args.pr_number)
    else:
        print("🧪 Using local fixture (src/auth.py)...")
        pr_diff = setup_local_fixture()

    app = build_graph()
    initial_state = {
        "pr_diff": pr_diff,
        "files_to_review": [],
        "context_gathered": "",
        "numbered_context": "",
        "file_lines": {},
        "review_draft": "",
        "unverified_claims": [],
        "messages": [],
        "is_finished": False,
        "needs_human_review": False,
    }

    print("🚀 Running Single-Pass AutoReview...")
    final_state = app.invoke(initial_state)

    print("\n--- Final Review ---")
    print(final_state["review_draft"])
    if final_state["unverified_claims"]:
        print("\n--- Unverified Claims ---")
        for claim in final_state["unverified_claims"]:
            print(f"- {claim}")

    print("\nFinished:", final_state["is_finished"])
    print("Needs Human Review:", final_state["needs_human_review"])

    if args.mode == "github":
        print(f"\n💬 Posting review comment to {args.owner}/{args.repo}#{args.pr_number}...")
        result = post_pr_comment(args.owner, args.repo, args.pr_number, final_state["review_draft"])
        print(f"✅ Comment posted: {result.get('html_url')}")
