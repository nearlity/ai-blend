"""Cached DXGI hardware discovery shared by Blender and standalone workers.

Importing this module does not enumerate devices. UI drawing uses
``cached_status``; the host lifecycle timer and worker use ``detect_hardware``.
No ONNX Runtime, numpy or Blender dependency is needed.
"""
from __future__ import annotations

from copy import deepcopy
import logging
import os
import threading

LOG = logging.getLogger(__name__)
_STATUS = None
_LOCK = threading.Lock()


def enumerate_adapters():
    """Return every DXGI adapter in its original, unfiltered EP index order.

    Enumeration failures raise instead of masquerading as a successful empty
    hardware list. Each acquired COM interface is released in this function;
    these are discovery interfaces, never DirectML inference sessions.
    """
    if os.name != "nt":
        raise OSError("DXGI hardware detection is only available on Windows")
    import ctypes
    from ctypes import wintypes

    class GUID(ctypes.Structure):
        _fields_ = [("Data1", ctypes.c_uint32), ("Data2", ctypes.c_uint16),
                    ("Data3", ctypes.c_uint16), ("Data4", ctypes.c_ubyte * 8)]

    class LUID(ctypes.Structure):
        _fields_ = [("LowPart", wintypes.DWORD), ("HighPart", wintypes.LONG)]

    class DESC1(ctypes.Structure):
        _fields_ = [("Description", ctypes.c_wchar * 128), ("VendorId", ctypes.c_uint),
                    ("DeviceId", ctypes.c_uint), ("SubSysId", ctypes.c_uint), ("Revision", ctypes.c_uint),
                    ("DedicatedVideoMemory", ctypes.c_size_t), ("DedicatedSystemMemory", ctypes.c_size_t),
                    ("SharedSystemMemory", ctypes.c_size_t), ("AdapterLuid", LUID), ("Flags", ctypes.c_uint)]

    def call(obj, index, *argtypes):
        table = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
        return ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, *argtypes)(table[index])

    def checked(result, operation):
        if result != 0:
            raise OSError(f"{operation} failed: HRESULT 0x{result & 0xffffffff:08x}")

    iid = GUID(0x770aae78, 0xf26f, 0x4dba, (ctypes.c_ubyte * 8)(0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87))
    factory = ctypes.c_void_p()
    create = ctypes.WinDLL("dxgi").CreateDXGIFactory1
    create.argtypes = [ctypes.POINTER(GUID), ctypes.POINTER(ctypes.c_void_p)]
    create.restype = ctypes.c_long
    checked(create(ctypes.byref(iid), ctypes.byref(factory)), "CreateDXGIFactory1")
    adapters = []
    try:
        index = 0
        while True:
            adapter = ctypes.c_void_p()
            result = call(factory, 12, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p))(
                factory, index, ctypes.byref(adapter))
            if result & 0xffffffff == 0x887A0002:  # DXGI_ERROR_NOT_FOUND
                break
            checked(result, "EnumAdapters1")
            try:
                desc = DESC1()
                checked(call(adapter, 10, ctypes.POINTER(DESC1))(adapter, ctypes.byref(desc)), "GetDesc1")
                adapters.append({"device_id": index, "name": desc.Description,
                    "vendor_id": int(desc.VendorId), "hardware_device_id": int(desc.DeviceId),
                    "dedicated_video_memory": int(desc.DedicatedVideoMemory),
                    "dedicated_system_memory": int(desc.DedicatedSystemMemory),
                    "shared_system_memory": int(desc.SharedSystemMemory), "flags": int(desc.Flags)})
            finally:
                call(adapter, 2)(adapter)
            index += 1
    finally:
        call(factory, 2)(factory)
    return adapters


def select_adapter(adapters, override=None):
    """Choose maximum dedicated VRAM, then smallest original DXGI index.

    The private test override must name an enumerated hardware adapter. It
    cannot enable software/Basic Render or invent an adapter index.
    """
    hardware = [item for item in adapters if not item["flags"] & 2 and item["vendor_id"] != 0x1414]
    if override is not None and override != "":
        if isinstance(override, bool) or not str(override).isdecimal():
            raise ValueError("ISB_DML_DEVICE_ID must be a nonnegative DXGI hardware index")
        index = int(override)
        selected = next((item for item in hardware if item["device_id"] == index), None)
        if selected is None:
            raise ValueError("ISB_DML_DEVICE_ID does not identify an available hardware adapter")
        return dict(selected)
    return dict(min(hardware, key=lambda item: (-item["dedicated_video_memory"], item["device_id"]))) if hardware else None


def detect_hardware():
    """Discover once per process; return {ok, adapters, selected, error}.

    ``ok=True, selected=None`` means no hardware. ``ok=False`` means detection
    (or the private override) failed; hosts must leave preferences unchanged.
    All returned values are copies, so callers cannot mutate the cache.
    """
    global _STATUS
    with _LOCK:
        if _STATUS is None:
            adapters = []
            try:
                adapters = enumerate_adapters()
                selected = select_adapter(adapters, os.environ.get("ISB_DML_DEVICE_ID"))
                _STATUS = {"ok": True, "adapters": adapters, "selected": selected, "error": ""}
                if selected:
                    LOG.info("DirectML adapter: device_id=%d name=%s VendorId=0x%04x dedicated_video_memory=%d",
                        selected["device_id"], selected["name"], selected["vendor_id"], selected["dedicated_video_memory"])
                else:
                    LOG.info("No DXGI hardware adapter; DirectML requests use CPU")
            except Exception as exc:
                _STATUS = {"ok": False, "adapters": adapters, "selected": None, "error": str(exc)}
                LOG.warning("Cannot select DirectML hardware: %s", exc)
        return deepcopy(_STATUS)


def cached_status():
    """Return cached discovery or None, without enumeration or disk access."""
    return deepcopy(_STATUS)


def selected_adapter():
    """Return the selected adapter, or None for no hardware/detection errors."""
    return detect_hardware()["selected"]
