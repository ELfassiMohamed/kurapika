import os
import requests
from dotenv import load_dotenv

load_dotenv()

GITHUB_API_BASE = "https://api.github.com"


def _get_headers(accept: str = "application/vnd.github.v3+json") -> dict:
    token = os.getenv("GITHUB_TOKEN")
    if not token:
        raise ValueError("GITHUB_TOKEN is not set in .env")
    return {
        "Authorization": f"Bearer {token}",
        "Accept": accept,
        "X-GitHub-Api-Version": "2022-11-28",
    }


def fetch_pr_diff(owner: str, repo: str, pr_number: int) -> str:
    """Fetches the unified diff for a GitHub Pull Request."""
    url = f"{GITHUB_API_BASE}/repos/{owner}/{repo}/pulls/{pr_number}"
    try:
        response = requests.get(
            url,
            headers=_get_headers(accept="application/vnd.github.v3.diff"),
            timeout=30,
        )
        response.raise_for_status()
        return response.text
    except requests.RequestException as exc:
        raise RuntimeError(f"Failed to fetch PR #{pr_number} diff from {owner}/{repo}: {exc}") from exc


def post_pr_comment(owner: str, repo: str, pr_number: int, comment: str) -> dict:
    """Posts a review comment on a GitHub Pull Request."""
    url = f"{GITHUB_API_BASE}/repos/{owner}/{repo}/issues/{pr_number}/comments"
    try:
        response = requests.post(
            url,
            headers=_get_headers(),
            json={"body": comment},
            timeout=30,
        )
        response.raise_for_status()
        return response.json()
    except requests.RequestException as exc:
        raise RuntimeError(f"Failed to post comment on PR #{pr_number} in {owner}/{repo}: {exc}") from exc
