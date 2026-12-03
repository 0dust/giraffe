"""Win32 operations for managed run files. Imported only on Windows."""

import ctypes
from ctypes import wintypes
import msvcrt
import os


_kernel = ctypes.WinDLL("kernel32", use_last_error=True)
_kernel.CreateFileW.argtypes = (
    wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
    wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
)
_kernel.CreateFileW.restype = wintypes.HANDLE
_kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
_kernel.CloseHandle.restype = wintypes.BOOL
_kernel.MoveFileExW.argtypes = (wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD)
_kernel.MoveFileExW.restype = wintypes.BOOL
_kernel.SetFileInformationByHandle.argtypes = (wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD)
_kernel.SetFileInformationByHandle.restype = wintypes.BOOL

_GENERIC_READ = 0x80000000
_GENERIC_WRITE = 0x40000000
_FILE_APPEND_DATA = 0x4
_FILE_WRITE_EA = 0x10
_FILE_WRITE_ATTRIBUTES = 0x100
_READ_CONTROL = 0x20000
_SYNCHRONIZE = 0x100000
_SHARE_READ_WRITE_DELETE = 0x7
_CREATE_NEW = 1
_OPEN_EXISTING = 3
_OPEN_ALWAYS = 4
_BACKUP_SEMANTICS = 0x02000000   # Open directories so callers can classify them.
_OPEN_REPARSE_POINT = 0x00200000  # Inspect the final link itself on the opened handle.
_WRITE_THROUGH = 0x80000000
_DELETE = 0x10000
_FILE_RENAME_INFO_EX = 22
_INVALID_HANDLE = ctypes.c_void_p(-1).value


def open_file(path, flags, *, follow_symlinks=False):
    """Open a reader, append-only journal, or lock. Readers permit concurrent replacement."""
    if flags & os.O_RDWR:
        access = _GENERIC_READ | _GENERIC_WRITE
    elif flags & os.O_WRONLY:
        access = _GENERIC_WRITE
    else:
        access = _GENERIC_READ
    if flags & os.O_APPEND:
        # Request GENERIC_WRITE's rights except FILE_WRITE_DATA so the kernel
        # appends atomically even when multiple writers hold the journal lock.
        access = ((access & ~_GENERIC_WRITE) | _FILE_APPEND_DATA | _FILE_WRITE_EA
                  | _FILE_WRITE_ATTRIBUTES | _READ_CONTROL | _SYNCHRONIZE)
    disposition = _OPEN_EXISTING
    if flags & os.O_CREAT:
        disposition = _CREATE_NEW if flags & os.O_EXCL else _OPEN_ALWAYS
    attributes = _BACKUP_SEMANTICS
    if not follow_symlinks:
        attributes |= _OPEN_REPARSE_POINT
    handle = _kernel.CreateFileW(os.fspath(path), access, _SHARE_READ_WRITE_DELETE, None,
                                 disposition, attributes, None)
    if handle == _INVALID_HANDLE:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        return msvcrt.open_osfhandle(handle, os.O_BINARY | os.O_NOINHERIT | (flags & os.O_APPEND))
    except BaseException:
        _kernel.CloseHandle(handle)
        raise


class _RenameInfo(ctypes.Structure):
    _fields_ = [("Flags", wintypes.DWORD), ("RootDirectory", wintypes.HANDLE),
                ("FileNameLength", wintypes.DWORD), ("FileName", wintypes.WCHAR * 1)]


def move_file(source, destination, *, replace):
    """Publish on the same volume, including over a Giraffe reader holding the old file."""
    flags = 0x8  # MOVEFILE_WRITE_THROUGH
    if replace:
        flags |= 0x1  # MOVEFILE_REPLACE_EXISTING
    if _kernel.MoveFileExW(os.fspath(source), os.fspath(destination), flags):
        return
    error = ctypes.get_last_error()
    if not replace or error not in (5, 32):  # access denied or sharing violation
        raise ctypes.WinError(error)

    # MoveFileEx cannot replace an open destination even when the reader shared
    # delete access. FileRenameInfoEx keeps the old file alive for existing readers
    # and switches the directory entry atomically. NTFS flushes the metadata for a
    # rename requested on a FILE_FLAG_WRITE_THROUGH handle.
    name = os.path.abspath(destination).encode("utf-16-le", errors="surrogatepass")
    buffer = ctypes.create_string_buffer(max(ctypes.sizeof(_RenameInfo), _RenameInfo.FileName.offset + len(name) + 2))
    info = _RenameInfo.from_buffer(buffer)
    info.Flags = 0x1 | 0x2  # FILE_RENAME_FLAG_REPLACE_IF_EXISTS | FILE_RENAME_FLAG_POSIX_SEMANTICS
    info.FileNameLength = len(name)
    ctypes.memmove(ctypes.addressof(buffer) + _RenameInfo.FileName.offset, name, len(name))
    handle = _kernel.CreateFileW(os.fspath(source), _DELETE, _SHARE_READ_WRITE_DELETE, None,
                                 _OPEN_EXISTING, _WRITE_THROUGH | _OPEN_REPARSE_POINT, None)
    if handle == _INVALID_HANDLE:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        if not _kernel.SetFileInformationByHandle(handle, _FILE_RENAME_INFO_EX, buffer, len(buffer)):
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        _kernel.CloseHandle(handle)


class _Overlapped(ctypes.Structure):
    _fields_ = [("Internal", ctypes.c_size_t), ("InternalHigh", ctypes.c_size_t),
                ("Offset", wintypes.DWORD), ("OffsetHigh", wintypes.DWORD),
                ("hEvent", wintypes.HANDLE)]


_kernel.LockFileEx.argtypes = (wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD,
                               wintypes.DWORD, ctypes.POINTER(_Overlapped))
_kernel.LockFileEx.restype = wintypes.BOOL


def lock_file(descriptor, *, blocking, shared=False):
    """Lock byte zero, including on an empty file. Closing the handle releases it."""
    flags = 0 if shared else 0x2  # LOCKFILE_EXCLUSIVE_LOCK
    if not blocking:
        flags |= 0x1  # LOCKFILE_FAIL_IMMEDIATELY
    if _kernel.LockFileEx(msvcrt.get_osfhandle(descriptor), flags, 0, 1, 0,
                          ctypes.byref(_Overlapped())):
        return True
    error = ctypes.get_last_error()
    if not blocking and error == 33:  # ERROR_LOCK_VIOLATION
        return False
    raise ctypes.WinError(error)
