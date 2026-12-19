"""Prototype identity + RBAC. Production: enterprise IdP (OIDC/SSO) and a central policy engine."""
from __future__ import annotations

from dataclasses import dataclass, field

from app.core.config import get_settings
from app.core.errors import PermissionDenied


@dataclass(frozen=True)
class User:
    id: str
    name: str
    role: str
    clearance: str
    permissions: frozenset[str] = field(default_factory=frozenset)

    def can(self, permission: str) -> bool:
        return permission in self.permissions

    def require(self, permission: str) -> None:
        if not self.can(permission):
            raise PermissionDenied(f"user '{self.id}' lacks permission '{permission}'")


def _build_users() -> dict[str, User]:
    cfg = get_settings().users_cfg
    roles = cfg["roles"]
    users = {}
    for u in cfg["users"]:
        role = roles[u["role"]]
        users[u["api_key"]] = User(
            id=u["id"], name=u["name"], role=u["role"],
            clearance=role["clearance"], permissions=frozenset(role["permissions"]),
        )
    return users


_USERS: dict[str, User] | None = None


def authenticate(api_key: str | None) -> User | None:
    global _USERS
    if _USERS is None:
        _USERS = _build_users()
    return _USERS.get(api_key or "")


def user_by_id(user_id: str) -> User | None:
    authenticate("")  # ensure loaded
    return next((u for u in (_USERS or {}).values() if u.id == user_id), None)
