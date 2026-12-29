"""Protocol v1: strict JSONL, bounded framing, identity and task transitions.

This module is standard-library only and can be shared with Blender transport.
"""
from collections import OrderedDict
import hashlib
import json
import re
import uuid

PROTOCOL_VERSION = 1
MAX_LINE_BYTES = 65536
MAX_BUFFER_BYTES = 1024 * 1024
COMMAND_TYPES = frozenset({"configure", "run_job", "cancel_job", "shutdown"})
EVENT_TYPES = frozenset({"hello", "configured", "job_accepted", "job_progress", "job_result",
                         "cancel_ack", "job_cancelled", "job_error", "shutdown_ack"})
HASH_FIELDS = ("source_hash", "input_hash", "geometry_params_hash", "inference_params_hash", "mesh_signature")
TERMINAL_STATES = frozenset({"SUCCEEDED", "FAILED", "STALE", "CANCELLED"})
_HASH = re.compile(r"[0-9a-f]{64}\Z")


class ProtocolError(ValueError):
    pass


def canonical_bytes(value):
    try:
        return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                          separators=(",", ":")).encode("utf-8")
    except (ValueError, TypeError, UnicodeError, OverflowError, RecursionError) as exc:
        raise ProtocolError("Value is not finite, UTF-8 JSON") from exc


def canonical_hash(value):
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def validate_uuid(value, name="UUID"):
    if not isinstance(value, str):
        raise ProtocolError(name + " must be a UUID string")
    try:
        parsed = uuid.UUID(value)
    except (ValueError, AttributeError) as exc:
        raise ProtocolError(name + " is not a valid UUID") from exc
    if str(parsed) != value.lower():
        raise ProtocolError(name + " must use hyphenated UUID notation")
    return value


def validate_hash(value, name="hash"):
    if not isinstance(value, str) or not _HASH.fullmatch(value):
        raise ProtocolError(name + " must be a lowercase SHA-256")
    return value


def validate_identity(identity, allow_none=False):
    if identity is None and allow_none:
        return None
    if not isinstance(identity, dict):
        raise ProtocolError("identity must be an object")
    target = identity.get('target_kind', 'object')
    if target not in {'object', 'draft'}:
        raise ProtocolError('Unknown identity target kind')
    names = ('project_session_id', 'draft_uuid', 'project_uuid', 'scene_uuid') if target == 'draft' else ('project_session_id', 'object_uuid')
    for name in names:
        validate_uuid(identity.get(name), name)
    if target == 'draft' and (type(identity.get('draft_revision')) is not int or identity['draft_revision'] < 1):
        raise ProtocolError('draft_revision must be a positive integer')
    for name in ("mutation_epoch", "source_revision"):
        if type(identity.get(name)) is not int or identity[name] < 0:
            raise ProtocolError(name + " must be a nonnegative integer")
    for name in HASH_FIELDS:
        validate_hash(identity.get(name), name)
    canonical_bytes(identity)
    return identity


def identity_matches(expected, actual):
    try:
        validate_identity(expected, allow_none=True)
        validate_identity(actual, allow_none=True)
        return canonical_bytes(expected) == canonical_bytes(actual)
    except ProtocolError:
        return False


def validate_message(message, direction=None):
    if not isinstance(message, dict):
        raise ProtocolError("Protocol message must be a JSON object")
    required = {"protocol_version", "type", "worker_instance_id", "seq", "request_id", "job_id", "identity", "payload"}
    if not required.issubset(message):
        raise ProtocolError("Missing envelope field: " + ", ".join(sorted(required - set(message))))
    if type(message["protocol_version"]) is not int or message["protocol_version"] != 1:
        raise ProtocolError("Unsupported protocol_version")
    allowed = COMMAND_TYPES if direction == "command" else EVENT_TYPES if direction == "event" else COMMAND_TYPES | EVENT_TYPES
    if not isinstance(message["type"], str) or message["type"] not in allowed:
        raise ProtocolError("Unknown message type or wrong direction")
    validate_uuid(message["worker_instance_id"], "worker_instance_id")
    if type(message["seq"]) is not int or message["seq"] < 1:
        raise ProtocolError("seq must be a positive integer")
    request_id, job_id = message["request_id"], message["job_id"]
    if request_id is None:
        if message["type"] not in {"hello", "job_error", "shutdown_ack"}:
            raise ProtocolError("request_id is required")
    else:
        validate_uuid(request_id, "request_id")
    if job_id is not None:
        validate_uuid(job_id, "job_id")
        validate_identity(message["identity"], allow_none=True)
    elif message["identity"] is not None:
        raise ProtocolError("Global messages must have null identity")
    if message["type"] in {"run_job", "cancel_job", "job_accepted", "job_progress", "job_result", "job_cancelled", "cancel_ack"} and job_id is None:
        raise ProtocolError("Task message requires job_id")
    if message["type"] in {"hello", "configure", "configured", "shutdown", "shutdown_ack"} and job_id is not None:
        raise ProtocolError("Global message must have null job_id")
    if not isinstance(message["payload"], dict):
        raise ProtocolError("payload must be an object")
    canonical_bytes(message)
    return message


def encode_message(message):
    encoded = canonical_bytes(validate_message(message)) + b"\n"
    if len(encoded) > MAX_LINE_BYTES:
        raise ProtocolError("Protocol line exceeds 65536 bytes")
    return encoded


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ProtocolError("Duplicate JSON field: " + key)
        result[key] = value
    return result


def _constant(value):
    raise ProtocolError("Non-finite JSON constant: " + value)


def decode_message(line, direction=None):
    if not isinstance(line, bytes) or not line.endswith(b"\n"):
        raise ProtocolError("Protocol line must be bytes terminated by LF")
    if len(line) > MAX_LINE_BYTES:
        raise ProtocolError("Protocol line exceeds 65536 bytes")
    if line.startswith(b"\xef\xbb\xbf"):
        raise ProtocolError("BOM is not permitted")
    try:
        text = line.decode("utf-8", errors="strict")
        value = json.loads(text, object_pairs_hook=_pairs, parse_constant=_constant)
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ProtocolError("Invalid UTF-8 JSON protocol line") from exc
    return validate_message(value, direction)


class JsonLineFramer:
    def __init__(self, direction=None):
        self.buffer = bytearray()
        self.direction = direction
        self.failed = False

    def feed(self, chunk):
        if self.failed:
            raise ProtocolError("Framer already failed")
        try:
            if not isinstance(chunk, bytes) or len(self.buffer) + len(chunk) > MAX_BUFFER_BYTES:
                raise ProtocolError("Protocol buffered data exceeds budget")
            self.buffer.extend(chunk)
            messages = []
            while True:
                end = self.buffer.find(b"\n")
                if end < 0:
                    if len(self.buffer) >= MAX_LINE_BYTES:
                        raise ProtocolError("Unterminated protocol line exceeds budget")
                    return messages
                line = bytes(self.buffer[:end + 1])
                del self.buffer[:end + 1]
                messages.append(decode_message(line, self.direction))
        except ProtocolError:
            self.failed = True
            self.buffer.clear()
            raise

    def eof(self):
        if self.failed or self.buffer:
            self.failed = True
            self.buffer.clear()
            raise ProtocolError("Truncated or failed protocol stream")


class SequenceGuard:
    def __init__(self, instance_id, history_size=256):
        self.instance_id = validate_uuid(instance_id)
        self.last_seq = 0
        self.history_size = max(1, min(int(history_size), 4096))
        self.history = OrderedDict()
        self.ignored_old = 0

    def accept(self, message):
        validate_message(message)
        if message["worker_instance_id"] != self.instance_id:
            raise ProtocolError("Worker instance mismatch")
        seq = message["seq"]
        digest = canonical_hash(message)
        if seq <= self.last_seq:
            known = self.history.get(seq)
            if known is not None and known != digest:
                raise ProtocolError("Same sequence number contains different content")
            self.ignored_old += 1
            return False
        if seq != self.last_seq + 1:
            raise ProtocolError("Sequence gap; new connections start at 1")
        self.last_seq = seq
        self.history[seq] = digest
        while len(self.history) > self.history_size:
            self.history.popitem(last=False)
        return True


class TaskState:
    """Host task gate. Cancellation/staleness always veto later results."""
    def __init__(self, job_id, identity, worker_instance_id=None):
        self.job_id = validate_uuid(job_id, "job_id")
        validate_identity(identity, allow_none=True)
        self.identity = json.loads(canonical_bytes(identity))
        self.worker_instance_id = worker_instance_id
        self.status = "QUEUED"
        self.last_error = None

    @property
    def terminal(self):
        return self.status in TERMINAL_STATES

    def mark_preparing(self):
        if self.status == "QUEUED":
            self.status = "PREPARING"
            return True
        return False

    def cancel(self):
        if self.terminal:
            return False
        self.status = "CANCELLED" if self.status in {"QUEUED", "READY_TO_IMPORT"} else "CANCELLING"
        return True

    def mark_stale(self):
        if self.terminal:
            return False
        self.status = "STALE"
        return True

    def mark_applied(self):
        if self.status != "READY_TO_IMPORT":
            return False
        self.status = "SUCCEEDED"
        return True

    def accept(self, event):
        validate_message(event, "event")
        if (event["job_id"] != self.job_id or not identity_matches(self.identity, event["identity"])
                or (self.worker_instance_id is not None and event["worker_instance_id"] != self.worker_instance_id)):
            return False
        if self.terminal:
            return False
        kind = event["type"]
        if self.status == "READY_TO_IMPORT":
            return False  # A committed result cannot be replaced by late worker events.
        if kind == "cancel_ack":
            return False
        if kind == "job_cancelled":
            self.status = "CANCELLED"
        elif kind == "job_error":
            self.status = "FAILED"
            self.last_error = event["payload"]
        elif kind == "job_accepted" and self.status in {"QUEUED", "PREPARING"}:
            self.status = "RUNNING"
        elif kind == "job_progress" and self.status in {"PREPARING", "RUNNING", "VALIDATING"}:
            if event["payload"].get("stage") == "validating":
                self.status = "VALIDATING"
            return True
        elif kind == "job_result" and self.status in {"RUNNING", "VALIDATING"}:
            self.status = "READY_TO_IMPORT"
        else:
            return False
        return True
