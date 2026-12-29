"""Windows-only, thread-free byte transport for one owned worker process tree.

All parent pipe handles are OVERLAPPED. send() only queues bytes; poll() uses
zero-wait queries and bounded work. close() is a separate, bounded cleanup call
and must not run inside a frame-budgeted Blender timer. No bpy dependency.
"""

from collections import deque
import ctypes
from ctypes import wintypes as w
import os
from pathlib import Path
import subprocess
import time
import uuid


MAX_QUEUED_BYTES = 256 * 1024
MAX_POLL_BYTES = 256 * 1024
IO_CHUNK = 64 * 1024
POLL_WORK_SECONDS = 0.008
_RETAINED = []  # Timeout keeps native buffers alive; caller may retry close().


class TransportError(OSError):
    pass


class TransportClosedError(TransportError):
    pass


class TransportBackpressureError(TransportError):
    pass


class TransportCloseTimeout(TransportError):
    pass


if os.name == "nt":
    _kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    ULONG_PTR = ctypes.c_size_t
    SIZE_T = ctypes.c_size_t
    INVALID_HANDLE = ctypes.c_void_p(-1).value
    ERROR_IO_PENDING = 997
    ERROR_IO_INCOMPLETE = 996
    ERROR_OPERATION_ABORTED = 995
    ERROR_BROKEN_PIPE = 109
    ERROR_PIPE_NOT_CONNECTED = 233
    ERROR_NO_DATA = 232
    ERROR_NOT_FOUND = 1168
    ERROR_PIPE_CONNECTED = 535
    TERMINAL_PIPE_ERRORS = {ERROR_BROKEN_PIPE, ERROR_PIPE_NOT_CONNECTED, ERROR_NO_DATA, ERROR_OPERATION_ABORTED}

    class OVERLAPPED(ctypes.Structure):
        _fields_ = [("Internal", ULONG_PTR), ("InternalHigh", ULONG_PTR),
                    ("Offset", w.DWORD), ("OffsetHigh", w.DWORD), ("hEvent", w.HANDLE)]

    class SECURITY_ATTRIBUTES(ctypes.Structure):
        _fields_ = [("nLength", w.DWORD), ("lpSecurityDescriptor", w.LPVOID), ("bInheritHandle", w.BOOL)]

    class STARTUPINFO(ctypes.Structure):
        _fields_ = [("cb", w.DWORD), ("lpReserved", w.LPWSTR), ("lpDesktop", w.LPWSTR), ("lpTitle", w.LPWSTR),
                    ("dwX", w.DWORD), ("dwY", w.DWORD), ("dwXSize", w.DWORD), ("dwYSize", w.DWORD),
                    ("dwXCountChars", w.DWORD), ("dwYCountChars", w.DWORD), ("dwFillAttribute", w.DWORD),
                    ("dwFlags", w.DWORD), ("wShowWindow", w.WORD), ("cbReserved2", w.WORD),
                    ("lpReserved2", ctypes.POINTER(w.BYTE)),
                    ("hStdInput", w.HANDLE), ("hStdOutput", w.HANDLE), ("hStdError", w.HANDLE)]

    class STARTUPINFOEX(ctypes.Structure):
        _fields_ = [("StartupInfo", STARTUPINFO), ("lpAttributeList", w.LPVOID)]

    class PROCESS_INFORMATION(ctypes.Structure):
        _fields_ = [("hProcess", w.HANDLE), ("hThread", w.HANDLE), ("dwProcessId", w.DWORD), ("dwThreadId", w.DWORD)]

    class BASIC_LIMIT(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong), ("PerJobUserTimeLimit", ctypes.c_longlong),
                    ("LimitFlags", w.DWORD), ("MinimumWorkingSetSize", SIZE_T), ("MaximumWorkingSetSize", SIZE_T),
                    ("ActiveProcessLimit", w.DWORD), ("Affinity", ULONG_PTR),
                    ("PriorityClass", w.DWORD), ("SchedulingClass", w.DWORD)]

    class IO_COUNTERS(ctypes.Structure):
        _fields_ = [(name, ctypes.c_ulonglong) for name in (
            "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
            "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

    class EXTENDED_LIMIT(ctypes.Structure):
        _fields_ = [("BasicLimitInformation", BASIC_LIMIT), ("IoInfo", IO_COUNTERS),
                    ("ProcessMemoryLimit", SIZE_T), ("JobMemoryLimit", SIZE_T),
                    ("PeakProcessMemoryUsed", SIZE_T), ("PeakJobMemoryUsed", SIZE_T)]

    class BASIC_ACCOUNTING(ctypes.Structure):
        _fields_ = [("TotalUserTime", ctypes.c_longlong), ("TotalKernelTime", ctypes.c_longlong),
                    ("ThisPeriodTotalUserTime", ctypes.c_longlong), ("ThisPeriodTotalKernelTime", ctypes.c_longlong),
                    ("TotalPageFaultCount", w.DWORD), ("TotalProcesses", w.DWORD),
                    ("ActiveProcesses", w.DWORD), ("TotalTerminatedProcesses", w.DWORD)]

    def _signature(name, result, *arguments):
        function = getattr(_kernel, name)
        function.restype = result
        function.argtypes = arguments
        return function

    _signature("CloseHandle", w.BOOL, w.HANDLE)
    _signature("CreateEventW", w.HANDLE, w.LPVOID, w.BOOL, w.BOOL, w.LPCWSTR)
    _signature("CreateNamedPipeW", w.HANDLE, w.LPCWSTR, w.DWORD, w.DWORD, w.DWORD,
               w.DWORD, w.DWORD, w.DWORD, w.LPVOID)
    _signature("ConnectNamedPipe", w.BOOL, w.HANDLE, ctypes.POINTER(OVERLAPPED))
    _signature("CreateFileW", w.HANDLE, w.LPCWSTR, w.DWORD, w.DWORD, ctypes.POINTER(SECURITY_ATTRIBUTES),
               w.DWORD, w.DWORD, w.HANDLE)
    _signature("GetOverlappedResult", w.BOOL, w.HANDLE, ctypes.POINTER(OVERLAPPED), ctypes.POINTER(w.DWORD), w.BOOL)
    _signature("ReadFile", w.BOOL, w.HANDLE, w.LPVOID, w.DWORD, ctypes.POINTER(w.DWORD), ctypes.POINTER(OVERLAPPED))
    _signature("WriteFile", w.BOOL, w.HANDLE, w.LPVOID, w.DWORD, ctypes.POINTER(w.DWORD), ctypes.POINTER(OVERLAPPED))
    _signature("PeekNamedPipe", w.BOOL, w.HANDLE, w.LPVOID, w.DWORD, ctypes.POINTER(w.DWORD),
               ctypes.POINTER(w.DWORD), ctypes.POINTER(w.DWORD))
    _signature("CancelIoEx", w.BOOL, w.HANDLE, ctypes.POINTER(OVERLAPPED))
    _signature("WaitForSingleObject", w.DWORD, w.HANDLE, w.DWORD)
    _signature("GetExitCodeProcess", w.BOOL, w.HANDLE, ctypes.POINTER(w.DWORD))
    _signature("TerminateProcess", w.BOOL, w.HANDLE, w.UINT)
    _signature("CreateJobObjectW", w.HANDLE, w.LPVOID, w.LPCWSTR)
    _signature("SetInformationJobObject", w.BOOL, w.HANDLE, ctypes.c_int, w.LPVOID, w.DWORD)
    _signature("AssignProcessToJobObject", w.BOOL, w.HANDLE, w.HANDLE)
    _signature("TerminateJobObject", w.BOOL, w.HANDLE, w.UINT)
    _signature("QueryInformationJobObject", w.BOOL, w.HANDLE, ctypes.c_int, w.LPVOID, w.DWORD, w.LPVOID)
    _signature("InitializeProcThreadAttributeList", w.BOOL, w.LPVOID, w.DWORD, w.DWORD, ctypes.POINTER(SIZE_T))
    _signature("UpdateProcThreadAttribute", w.BOOL, w.LPVOID, w.DWORD, ULONG_PTR, w.LPVOID, SIZE_T, w.LPVOID, w.LPVOID)
    _signature("DeleteProcThreadAttributeList", None, w.LPVOID)
    _signature("CreateProcessW", w.BOOL, w.LPCWSTR, w.LPWSTR, w.LPVOID, w.LPVOID, w.BOOL, w.DWORD,
               w.LPVOID, w.LPCWSTR, ctypes.POINTER(STARTUPINFOEX), ctypes.POINTER(PROCESS_INFORMATION))
    _signature("ResumeThread", w.DWORD, w.HANDLE)


def _error(action, code=None):
    code = ctypes.get_last_error() if code is None else code
    return TransportError(code, f"{action}: {ctypes.FormatError(code).strip()}")


def _close_handle(handle):
    if handle and handle != INVALID_HANDLE:
        _kernel.CloseHandle(handle)


def _retain(value):
    if not any(item is value for item in _RETAINED):
        _RETAINED.append(value)


class _Operation:
    """Retain the exact native structures and buffer until completion."""

    def __init__(self, buffer=None):
        self.buffer = buffer
        self.overlapped = OVERLAPPED()
        self.overlapped.hEvent = _kernel.CreateEventW(None, True, False, None)
        if not self.overlapped.hEvent:
            raise _error("CreateEvent")
        self.pending = False

    def completion(self, handle):
        transferred = w.DWORD()
        result = _kernel.GetOverlappedResult(handle, ctypes.byref(self.overlapped), ctypes.byref(transferred), False)
        if not result:
            code = ctypes.get_last_error()
            if code == ERROR_IO_INCOMPLETE:
                return None
            self.pending = False
            return transferred.value, code
        self.pending = False
        return transferred.value, 0

    def cancel(self, handle):
        if self.pending and not _kernel.CancelIoEx(handle, ctypes.byref(self.overlapped)):
            code = ctypes.get_last_error()
            if code != ERROR_NOT_FOUND:
                raise _error("CancelIoEx", code)

    def release(self):
        if self.pending:
            raise RuntimeError("An unfinished OVERLAPPED buffer cannot be released")
        _close_handle(self.overlapped.hEvent)
        self.overlapped.hEvent = None
        self.buffer = None


class _Endpoint:
    def __init__(self, handle):
        self.handle = handle
        self.operation = None
        self.ready = bytearray()
        self.eof = False


def _create_pipe(parent_writes):
    name = rf"\\.\pipe\isb-{uuid.uuid4().hex}"
    access = (2 if parent_writes else 1) | 0x40000000 | 0x00080000
    server = _kernel.CreateNamedPipeW(name, access, 0x8, 1, IO_CHUNK, IO_CHUNK, 0, None)
    if server == INVALID_HANDLE:
        raise _error("CreateNamedPipe")
    endpoint = _Endpoint(server)
    client = None
    operation = None
    try:
        operation = _Operation()
        endpoint.operation = operation
        connected = _kernel.ConnectNamedPipe(server, ctypes.byref(operation.overlapped))
        if not connected:
            code = ctypes.get_last_error()
            if code not in (ERROR_IO_PENDING, ERROR_PIPE_CONNECTED):
                raise _error("ConnectNamedPipe", code)
            operation.pending = code == ERROR_IO_PENDING
        security = SECURITY_ATTRIBUTES(ctypes.sizeof(SECURITY_ATTRIBUTES), None, True)
        client = _kernel.CreateFileW(name, 0x80000000 if parent_writes else 0x40000000,
                                     0, ctypes.byref(security), 3, 0x80, None)
        if client == INVALID_HANDLE:
            client = None
            raise _error("Open child pipe endpoint")
        if operation.pending:
            # Construction is outside poll; client opening completes the local
            # connect. A bounded wait handles a delayed completion notification.
            _kernel.WaitForSingleObject(operation.overlapped.hEvent, 100)
            completed = operation.completion(server)
            if completed is None or completed[1]:
                raise TransportError("Local named-pipe connection did not complete")
        operation.release()
        endpoint.operation = None
        return endpoint, client
    except BaseException:
        _close_handle(client)
        try:
            if operation is not None:
                if operation.pending:
                    operation.cancel(server)
                    _kernel.WaitForSingleObject(operation.overlapped.hEvent, 1000)
                    if operation.completion(server) is None:
                        raise TransportCloseTimeout("Named-pipe connect cancellation did not complete")
                operation.release()
        except BaseException:
            # Even cancellation errors must not free an in-use native buffer.
            _retain(endpoint)
            raise
        _close_handle(server)
        raise


class ProcessTransport:
    """A hidden, owned Windows process tree with bounded, nonblocking byte I/O.

    `send(bytes)` queues up to 256 KiB including pending writes.
    `poll(max_bytes=262144)` returns (stdout, stderr, returncode); no decoding.
    `terminate()` targets the owned Job Object, never a process name or saved PID.
    `close()` cancels native I/O and reaps resources within one second or raises
    TransportCloseTimeout while retaining unfinished native buffers safely.
    """

    def __init__(self, command, cwd=None, env=None):
        if os.name != "nt":
            raise NotImplementedError("ProcessTransport currently supports Windows only")
        if not isinstance(command, (list, tuple)) or not command:
            raise ValueError("command must be a nonempty argument sequence")
        arguments = [os.fspath(argument) for argument in command]
        executable = Path(arguments[0])
        if not executable.is_absolute() or not executable.is_file():
            raise ValueError("Use an existing absolute executable path")
        if any("\x00" in argument for argument in arguments):
            raise ValueError("NUL is not allowed in command arguments")
        self.command = tuple(arguments)
        self.pid = None
        self._process = self._job = None
        self._assigned = False
        self._endpoints = {}
        self._queue = deque()
        self._queue_offset = 0
        self._queued_bytes = 0
        self._returncode = None
        self._closed = self._closing = self._terminating = False
        self._stderr_first = False
        self.write_error = None
        self.max_poll_seconds = 0.0
        self.poll_count = 0
        child_handles = []
        thread_handle = None
        attributes = None
        initialized_attributes = False
        try:
            self._job = _kernel.CreateJobObjectW(None, None)
            if not self._job:
                raise _error("CreateJobObject")
            limits = EXTENDED_LIMIT()
            limits.BasicLimitInformation.LimitFlags = 0x2000  # KILL_ON_JOB_CLOSE; no breakaway.
            if not _kernel.SetInformationJobObject(self._job, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
                raise _error("SetInformationJobObject")
            for name in ("stdin", "stdout", "stderr"):
                endpoint, child = _create_pipe(name == "stdin")
                self._endpoints[name] = endpoint
                child_handles.append(child)
            size = SIZE_T()
            _kernel.InitializeProcThreadAttributeList(None, 1, 0, ctypes.byref(size))
            attributes = ctypes.create_string_buffer(size.value)
            if not _kernel.InitializeProcThreadAttributeList(attributes, 1, 0, ctypes.byref(size)):
                raise _error("InitializeProcThreadAttributeList")
            initialized_attributes = True
            handle_list = (w.HANDLE * len(child_handles))(*child_handles)
            if not _kernel.UpdateProcThreadAttribute(attributes, 0, 0x00020002, handle_list,
                                                      ctypes.sizeof(handle_list), None, None):
                raise _error("Restrict inherited handles")
            startup = STARTUPINFOEX()
            startup.StartupInfo.cb = ctypes.sizeof(startup)
            startup.StartupInfo.dwFlags = 0x100 | 0x1  # USESTDHANDLES | USESHOWWINDOW.
            startup.StartupInfo.wShowWindow = 0
            startup.StartupInfo.hStdInput, startup.StartupInfo.hStdOutput, startup.StartupInfo.hStdError = child_handles
            startup.lpAttributeList = ctypes.cast(attributes, w.LPVOID)
            environment = None
            if env is not None:
                items = []
                for key, value in env.items():
                    if not isinstance(key, str) or not isinstance(value, str) or "\x00" in key + value:
                        raise ValueError("Environment keys and values must be NUL-free strings")
                    if not key or "=" in key:
                        raise ValueError("Invalid environment key")
                    items.append((key, value))
                environment = ctypes.create_unicode_buffer("\x00".join(f"{key}={value}" for key, value in
                                                                       sorted(items, key=lambda item: item[0].upper())) + "\x00\x00")
            command_line = ctypes.create_unicode_buffer(subprocess.list2cmdline(arguments))
            information = PROCESS_INFORMATION()
            flags = 0x08000000 | 0x00000004 | 0x00080000 | 0x00000400
            if not _kernel.CreateProcessW(str(executable), command_line, None, None, True, flags,
                                           environment, os.fspath(cwd) if cwd is not None else None,
                                           ctypes.byref(startup), ctypes.byref(information)):
                raise _error("CreateProcess")
            self._process, thread_handle, self.pid = information.hProcess, information.hThread, information.dwProcessId
            if not _kernel.AssignProcessToJobObject(self._job, self._process):
                raise _error("Assign suspended process to owned Job Object")
            self._assigned = True
            if _kernel.ResumeThread(thread_handle) == 0xFFFFFFFF:
                raise _error("ResumeThread")
        except BaseException:
            self.close()
            raise
        finally:
            _close_handle(thread_handle)
            for handle in child_handles:
                _close_handle(handle)
            if initialized_attributes:
                _kernel.DeleteProcThreadAttributeList(attributes)

    @property
    def closed(self):
        return self._closed

    @property
    def queued_bytes(self):
        return self._queued_bytes

    @property
    def output_closed(self):
        return all(self._endpoints[name].eof and not self._endpoints[name].ready
                   and self._endpoints[name].operation is None for name in ("stdout", "stderr"))

    def send(self, data):
        if (self._closed or self._closing or self._terminating or self._returncode is not None
                or self._endpoints["stdin"].eof):
            raise TransportClosedError("Transport is not accepting input")
        if not isinstance(data, bytes):
            raise TypeError("send requires bytes")
        if self._queued_bytes + len(data) > MAX_QUEUED_BYTES:
            raise TransportBackpressureError("Worker input queue exceeds 256 KiB")
        if data:
            self._queue.append(data)
            self._queued_bytes += len(data)

    def _process_status(self):
        if self._returncode is None and self._process:
            status = _kernel.WaitForSingleObject(self._process, 0)
            if status == 0:
                code = w.DWORD()
                if not _kernel.GetExitCodeProcess(self._process, ctypes.byref(code)):
                    raise _error("GetExitCodeProcess")
                self._returncode = code.value
            elif status == 0xFFFFFFFF:
                raise _error("Poll owned process")
        return self._returncode

    def _finish_write(self, endpoint):
        operation = endpoint.operation
        completed = operation.completion(endpoint.handle)
        if completed is None:
            return False
        count, error = completed
        operation.release()
        endpoint.operation = None
        if error:
            if error not in TERMINAL_PIPE_ERRORS:
                raise _error("Complete stdin write", error)
            endpoint.eof = True
            self.write_error = f"stdin closed ({error})"
            self._queue.clear()
            self._queue_offset = self._queued_bytes = 0
            return False
        if count == 0:
            raise TransportError("A nonempty stdin write completed with zero bytes")
        self._queue_offset += count
        self._queued_bytes -= count
        if self._queue_offset == len(self._queue[0]):
            self._queue.popleft()
            self._queue_offset = 0
        return True

    def _pump_write(self, deadline):
        endpoint = self._endpoints["stdin"]
        while not endpoint.eof and time.perf_counter() < deadline:
            if endpoint.operation is not None and not self._finish_write(endpoint):
                return
            if not self._queue:
                return
            chunk = self._queue[0][self._queue_offset:self._queue_offset + IO_CHUNK]
            operation = _Operation(ctypes.create_string_buffer(chunk, len(chunk)))
            endpoint.operation = operation
            success = _kernel.WriteFile(endpoint.handle, operation.buffer, len(chunk), None,
                                         ctypes.byref(operation.overlapped))
            operation.pending = True
            if not success:
                error = ctypes.get_last_error()
                if error == ERROR_IO_PENDING:
                    return
                operation.pending = False
                operation.release()
                endpoint.operation = None
                if error in TERMINAL_PIPE_ERRORS:
                    endpoint.eof = True
                    self.write_error = f"stdin closed ({error})"
                    self._queue.clear()
                    self._queue_offset = self._queued_bytes = 0
                    return
                raise _error("WriteFile stdin", error)

    def _read(self, endpoint, budget, deadline):
        output = bytearray()
        while len(output) < budget and time.perf_counter() < deadline:
            if endpoint.operation is not None:
                operation = endpoint.operation
                completed = operation.completion(endpoint.handle)
                if completed is None:
                    break
                count, error = completed
                if not error:
                    endpoint.ready.extend(operation.buffer.raw[:count])
                operation.release()
                endpoint.operation = None
                if error:
                    if error not in TERMINAL_PIPE_ERRORS:
                        raise _error("Complete output read", error)
                    endpoint.eof = True
            if endpoint.ready:
                count = min(budget - len(output), len(endpoint.ready))
                output.extend(endpoint.ready[:count])
                del endpoint.ready[:count]
            if len(output) == budget or endpoint.eof:
                break
            available = w.DWORD()
            if not _kernel.PeekNamedPipe(endpoint.handle, None, 0, None, ctypes.byref(available), None):
                error = ctypes.get_last_error()
                if error in TERMINAL_PIPE_ERRORS:
                    endpoint.eof = True
                    break
                raise _error("PeekNamedPipe", error)
            if not available.value:
                break
            count = min(available.value, IO_CHUNK, budget - len(output))
            operation = _Operation(ctypes.create_string_buffer(count))
            endpoint.operation = operation
            success = _kernel.ReadFile(endpoint.handle, operation.buffer, count, None,
                                        ctypes.byref(operation.overlapped))
            operation.pending = True
            if not success:
                error = ctypes.get_last_error()
                if error == ERROR_IO_PENDING:
                    break
                operation.pending = False
                operation.release()
                endpoint.operation = None
                if error in TERMINAL_PIPE_ERRORS:
                    endpoint.eof = True
                    break
                raise _error("ReadFile output", error)
        return bytes(output)

    def poll(self, max_bytes=MAX_POLL_BYTES):
        if self._closed:
            return b"", b"", self._returncode
        if self._closing:
            raise TransportClosedError("Transport cleanup is in progress")
        if type(max_bytes) is not int or max_bytes < 1:
            raise ValueError("max_bytes must be a positive integer")
        budget = min(max_bytes, MAX_POLL_BYTES)
        started = time.perf_counter()
        deadline = started + POLL_WORK_SECONDS
        try:
            self._pump_write(deadline)
            order = ("stderr", "stdout") if self._stderr_first else ("stdout", "stderr")
            self._stderr_first = not self._stderr_first
            result = {}
            result[order[0]] = self._read(self._endpoints[order[0]], max(1, budget // 2), deadline)
            result[order[1]] = self._read(self._endpoints[order[1]], budget - len(result[order[0]]), deadline)
            return result["stdout"], result["stderr"], self._process_status()
        finally:
            self.poll_count += 1
            self.max_poll_seconds = max(self.max_poll_seconds, time.perf_counter() - started)

    def terminate(self):
        if self._closed:
            return
        self._terminating = True
        if self._job and self._assigned:
            if not _kernel.TerminateJobObject(self._job, 1):
                raise _error("Terminate owned Job Object")
        elif self._process:
            # Constructor failed before assignment: this exact suspended process
            # handle is still ours and cannot have created descendants.
            if not _kernel.TerminateProcess(self._process, 1):
                raise _error("Terminate unstarted owned process")

    def _job_empty(self):
        if not self._job or not self._assigned:
            return True
        accounting = BASIC_ACCOUNTING()
        if not _kernel.QueryInformationJobObject(self._job, 1, ctypes.byref(accounting), ctypes.sizeof(accounting), None):
            raise _error("Query owned Job Object")
        return accounting.ActiveProcesses == 0

    def close(self, timeout=1.0):
        if self._closed:
            return
        timeout = float(timeout)
        if not 0 <= timeout <= 1:
            raise ValueError("close timeout must be between zero and one second")
        self._closing = True
        deadline = time.perf_counter() + timeout
        try:
            self._close_until(deadline)
        except BaseException:
            # An OS error or interruption has the same lifetime rule as a
            # timeout: never let an outstanding native buffer be collected.
            _retain(self)
            raise

    def _close_until(self, deadline):
        self.terminate()
        for endpoint in self._endpoints.values():
            if endpoint.operation is not None:
                endpoint.operation.cancel(endpoint.handle)
        while True:
            pending = False
            for endpoint in self._endpoints.values():
                if endpoint.operation is not None:
                    if endpoint.operation.completion(endpoint.handle) is None:
                        pending = True
                    else:
                        endpoint.operation.release()
                        endpoint.operation = None
            exited = self._process is None or self._process_status() is not None
            if not pending and exited and self._job_empty():
                break
            if time.perf_counter() >= deadline:
                raise TransportCloseTimeout("Owned process/I/O did not finish within close budget; native buffers retained")
            time.sleep(min(0.001, max(0, deadline - time.perf_counter())))
        for endpoint in self._endpoints.values():
            _close_handle(endpoint.handle)
            endpoint.handle = None
            endpoint.ready.clear()
            endpoint.eof = True
        _close_handle(self._process)
        _close_handle(self._job)
        self._process = self._job = None
        self._queue.clear()
        self._queue_offset = self._queued_bytes = 0
        self._closed = True
        _RETAINED[:] = [item for item in _RETAINED if item is not self]

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()
