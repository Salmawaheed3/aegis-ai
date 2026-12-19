from fastapi import Header, HTTPException, status

from app.governance.auth import User, authenticate


def current_user(x_api_key: str | None = Header(default=None, description="Demo keys: analyst-key, manager-key, admin-key")) -> User:
    user = authenticate(x_api_key)
    if user is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "invalid or missing X-API-Key")
    return user


def require(user: User, permission: str) -> None:
    if not user.can(permission):
        raise HTTPException(status.HTTP_403_FORBIDDEN, f"missing permission: {permission}")
