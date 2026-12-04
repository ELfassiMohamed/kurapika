import os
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
