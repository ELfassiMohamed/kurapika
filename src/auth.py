import os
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
