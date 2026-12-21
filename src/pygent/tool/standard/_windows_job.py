"""Own a Windows shell tree from before its first instruction until cleanup.

asyncio retains the process handle but subprocess closes the initial thread
handle. Reopen that thread while the child is still suspended. A child must
never run between creation and assignment to its private job.
"""

from __future__ import annotations

import asyncio
import ctypes as ct
from ctypes import wintypes as wt
from typing import Any

CREATE_SUSPENDED = 0x00000004
_PROCESS_SET_QUOTA = 0x0100
_PROCESS_TERMINATE = 0x0001
_THREAD_SUSPEND_RESUME = 0x0002
_THREAD_QUERY_LIMITED_INFORMATION = 0x0800
_SNAPSHOT_THREADS = 0x00000004
_JOB_BASIC_ACCOUNTING = 1
_INVALID_HANDLE = ct.c_void_p(-1).value
_kernel = ct.WinDLL("kernel32", use_last_error=True)


class _ThreadEntry(ct.Structure):
    _fields_ = [
        ("size", wt.DWORD),
        ("usage", wt.DWORD),
        ("thread_id", wt.DWORD),
        ("owner_pid", wt.DWORD),
        ("priority", wt.LONG),
        ("delta", wt.LONG),
        ("flags", wt.DWORD),
    ]


class _Accounting(ct.Structure):
    _fields_ = [
        ("times", ct.c_longlong * 4),
        ("page_faults", wt.DWORD),
        ("total", wt.DWORD),
        ("active", wt.DWORD),
        ("terminated", wt.DWORD),
    ]


def _api(name: str, result: Any, *args: Any) -> Any:
    function = getattr(_kernel, name)
    function.argtypes = args
    function.restype = result
    return function


_close = _api("CloseHandle", wt.BOOL, wt.HANDLE)
_create = _api("CreateJobObjectW", wt.HANDLE, wt.LPVOID, wt.LPCWSTR)
_assign = _api("AssignProcessToJobObject", wt.BOOL, wt.HANDLE, wt.HANDLE)
_terminate = _api("TerminateJobObject", wt.BOOL, wt.HANDLE, wt.UINT)
_query = _api(
    "QueryInformationJobObject",
    wt.BOOL,
    wt.HANDLE,
    wt.INT,
    ct.POINTER(_Accounting),
    wt.DWORD,
    wt.LPDWORD,
)
_process = _api("OpenProcess", wt.HANDLE, wt.DWORD, wt.BOOL, wt.DWORD)
_snapshot = _api("CreateToolhelp32Snapshot", wt.HANDLE, wt.DWORD, wt.DWORD)
_first = _api("Thread32First", wt.BOOL, wt.HANDLE, ct.POINTER(_ThreadEntry))
_next = _api("Thread32Next", wt.BOOL, wt.HANDLE, ct.POINTER(_ThreadEntry))
_thread = _api("OpenThread", wt.HANDLE, wt.DWORD, wt.BOOL, wt.DWORD)
_owner = _api("GetProcessIdOfThread", wt.DWORD, wt.HANDLE)
_resume = _api("ResumeThread", wt.DWORD, wt.HANDLE)


def _initial_thread(pid: int) -> int:
    snapshot = _snapshot(_SNAPSHOT_THREADS, 0)
    if snapshot == _INVALID_HANDLE:
        raise ct.WinError(ct.get_last_error())
    try:
        entry = _ThreadEntry()
        entry.size = ct.sizeof(entry)
        found = _first(snapshot, ct.byref(entry))
        while found:
            if entry.owner_pid == pid:
                return entry.thread_id
            entry.size = ct.sizeof(entry)
            found = _next(snapshot, ct.byref(entry))
        raise ProcessLookupError("Suspended shell has no initial thread")
    finally:
        _close(snapshot)


class WindowsJob:
    def __init__(self) -> None:
        self.handle = _create(None, None)
        if not self.handle:
            raise ct.WinError(ct.get_last_error())

    def start(self, pid: int) -> None:
        process = _process(_PROCESS_SET_QUOTA | _PROCESS_TERMINATE, False, pid)
        if not process:
            raise ct.WinError(ct.get_last_error())
        try:
            if not _assign(self.handle, process):
                raise ct.WinError(ct.get_last_error())
            thread = _thread(
                _THREAD_SUSPEND_RESUME | _THREAD_QUERY_LIMITED_INFORMATION,
                False,
                _initial_thread(pid),
            )
            if not thread:
                raise ct.WinError(ct.get_last_error())
            try:
                if _owner(thread) != pid or _resume(thread) != 1:
                    raise OSError("Could not resume the suspended shell")
            finally:
                _close(thread)
        finally:
            _close(process)

    def active_count(self) -> int:
        info = _Accounting()
        if not _query(
            self.handle, _JOB_BASIC_ACCOUNTING, ct.byref(info), ct.sizeof(info), None
        ):
            raise ct.WinError(ct.get_last_error())
        return info.active

    async def terminate(self) -> None:
        if not _terminate(self.handle, 1):
            raise ct.WinError(ct.get_last_error())
        # The caller owns the shared termination/pipe-drain deadline.
        while self.active_count():
            await asyncio.sleep(0.01)

    def close(self) -> None:
        # Normal command completion must not kill intentionally launched apps.
        if self.handle:
            _close(self.handle)
            self.handle = None
