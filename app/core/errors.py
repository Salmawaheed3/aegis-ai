"""Typed errors used across layers."""


class AegisError(Exception):
    """Base error."""


class ModelError(AegisError):
    """Model runtime unavailable, timed out, or returned invalid output."""


class PermissionDenied(AegisError):
    """Caller (user or agent) is not allowed to perform the action."""


class ValidationFailed(AegisError):
    """Input or output failed validation."""


class NotFound(AegisError):
    pass
