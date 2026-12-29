"""Consistent error codes for synchronous Blender operators."""
from . import log
import re

from .runtime.errors import JobError, MESSAGES, describe_error


def describe_operator_error(exc, stage="scene", operation=None):
    """Keep a known operator diagnostic when bpy wraps its report in RuntimeError.

    This is a host boundary only; worker errors retain their existing contract.
    Unknown codes and multiline tracebacks never become a user-facing report.
    """
    match = re.fullmatch(r"(?:Error: )?\[([A-Z_]+)\] ([^\r\n]+)\s*", str(exc))
    if match and match[1] in MESSAGES:
        error = describe_error(JobError(match[1], str(exc)), stage, operation)
        reason = match[2].strip()
        if any("\u4e00" <= char <= "\u9fff" for char in reason):
            error["message"] = reason[:240]
        return error
    return describe_error(exc, stage, operation)


def report_error(operator, exc):
    error = describe_error(exc, stage="scene")
    technical = str(exc)
    # Keep useful existing Chinese geometry diagnostics and numeric limits.
    message = technical if any("\u4e00" <= char <= "\u9fff" for char in technical) else error["message"]
    log.logger().warning("%s: %s", error["code"], technical)
    operator.report({"ERROR"}, f"[{error['code']}] {message}")
    from . import feedback
    feedback.publish(message, outcome='rejected', details={'code': error['code']})
