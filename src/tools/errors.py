"""Tool error types."""
from __future__ import annotations


class ToolError(Exception):
    """A recoverable tool failure; logged with success=false."""

    def __init__(self, message: str, code: str = "tool_error", retryable: bool = False):
        super().__init__(message)
        self.message = message
        self.code = code
        self.retryable = retryable


class ValidationError(ToolError):
    def __init__(self, message: str, code: str = "validation_error"):
        super().__init__(message, code=code, retryable=False)
