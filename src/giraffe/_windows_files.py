"""Win32 operations for managed run files. Imported only on Windows."""

import ctypes
from ctypes import wintypes
import errno
import msvcrt
import os

from . import clock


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
_kernel.GetFileInformationByHandleEx.argtypes = (wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD)
_kernel.GetFileInformationByHandleEx.restype = wintypes.BOOL


class _AttributeTagInfo(ctypes.Structure):
    _fields_ = [("FileAttributes", wintypes.DWORD), ("ReparseTag", wintypes.DWORD)]


class _HandleInfo(ctypes.Structure):  # BY_HANDLE_FILE_INFORMATION
    _fields_ = [("FileAttributes", wintypes.DWORD), ("CreationTime", wintypes.FILETIME),
                ("LastAccessTime", wintypes.FILETIME), ("LastWriteTime", wintypes.FILETIME),
                ("VolumeSerialNumber", wintypes.DWORD), ("FileSizeHigh", wintypes.DWORD),
                ("FileSizeLow", wintypes.DWORD), ("NumberOfLinks", wintypes.DWORD),
                ("FileIndexHigh", wintypes.DWORD), ("FileIndexLow", wintypes.DWORD)]


_kernel.GetFileInformationByHandle.argtypes = (wintypes.HANDLE, ctypes.POINTER(_HandleInfo))
_kernel.GetFileInformationByHandle.restype = wintypes.BOOL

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
_FILE_ATTRIBUTE_TAG_INFO = 9
_FILE_ATTRIBUTE_REPARSE_POINT = 0x400
_INVALID_HANDLE = ctypes.c_void_p(-1).value
_RETRYABLE_PUBLISH_ERRORS = (5, 32, 33)  # access denied, sharing violation, lock violation
PUBLISH_RETRY_SECONDS = 2.0
# FAT/exFAT, many SMB shares and Windows before 1709 lack FileRenameInfoEx; there the
# MoveFileEx sharing error is the real cause and stays retryable.
_RENAME_FALLBACK_UNSUPPORTED = (1, 50, 87)  # invalid function, not supported, invalid parameter


def reparse_tag(handle):
    """Return the handle's reparse tag, or None when it is not a reparse point."""
    info = _AttributeTagInfo()
    if not _kernel.GetFileInformationByHandleEx(handle, _FILE_ATTRIBUTE_TAG_INFO,
                                                ctypes.byref(info), ctypes.sizeof(info)):
        raise ctypes.WinError(ctypes.get_last_error())
    if not info.FileAttributes & _FILE_ATTRIBUTE_REPARSE_POINT:
        return None
    return info.ReparseTag


def descriptor_reparse_tag(descriptor):
    return reparse_tag(msvcrt.get_osfhandle(descriptor))


def _identity(handle):
    info = _HandleInfo()
    if not _kernel.GetFileInformationByHandle(handle, ctypes.byref(info)):
        raise ctypes.WinError(ctypes.get_last_error())
    return info.VolumeSerialNumber, info.FileIndexHigh, info.FileIndexLow


def _create(path, access, disposition, attributes):
    handle = _kernel.CreateFileW(path, access, _SHARE_READ_WRITE_DELETE, None,
                                 disposition, attributes, None)
    if handle == _INVALID_HANDLE:
        raise ctypes.WinError(ctypes.get_last_error())
    return handle


def _refuse_link(path):
    return OSError(errno.ELOOP, "Refusing a symbolic link or junction", path)


def _open_handle(path, access, disposition, follow_symlinks):
    if follow_symlinks:
        return _create(path, access, disposition, _BACKUP_SEMANTICS)
    from .run_files import is_name_surrogate

    # Only name surrogates (symlinks, junctions) are links. Data reparse points such
    # as OneDrive placeholders or deduplicated files must be reopened without
    # FILE_FLAG_OPEN_REPARSE_POINT so their filter driver serves the real contents.
    handle = _create(path, access, disposition, _BACKUP_SEMANTICS | _OPEN_REPARSE_POINT)
    second = None
    try:
        tag = reparse_tag(handle)
        if tag is None:
            result, handle = handle, None
            return result
        if is_name_surrogate(tag):
            raise _refuse_link(path)
        second = _create(path, access, _OPEN_EXISTING, _BACKUP_SEMANTICS)
        second_tag = reparse_tag(second)
        if (second_tag is not None and is_name_surrogate(second_tag)) or _identity(handle) != _identity(second):
            raise _refuse_link(path)
        result, second = second, None
        return result
    finally:
        if handle is not None:
            _kernel.CloseHandle(handle)
        if second is not None:
            _kernel.CloseHandle(second)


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
    handle = _open_handle(os.fspath(path), access, disposition, follow_symlinks)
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
    # Antivirus, search indexers and editors briefly open files without
    # FILE_SHARE_DELETE; retry such transient denials for a bounded time.
    deadline = clock.monotonic() + PUBLISH_RETRY_SECONDS
    delay = 0.005
    while True:
        error = _publish_once(source, destination, replace)
        if error is None:
            return
        if error not in _RETRYABLE_PUBLISH_ERRORS:
            raise ctypes.WinError(error)
        remaining = deadline - clock.monotonic()
        if remaining <= 0:
            raise ctypes.WinError(error)
        clock.thread_sleep(min(delay, remaining))
        delay = min(delay * 2, 0.1)


def _publish_once(source, destination, replace):
    """Return None on success or the Win32 error code of the failed attempt."""
    flags = 0x8  # MOVEFILE_WRITE_THROUGH
    if replace:
        flags |= 0x1  # MOVEFILE_REPLACE_EXISTING
    if _kernel.MoveFileExW(os.fspath(source), os.fspath(destination), flags):
        return None
    error = ctypes.get_last_error()
    if not replace or error not in (5, 32):  # access denied or sharing violation
        return error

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
        fallback_error = ctypes.get_last_error()
        return error if fallback_error in _RENAME_FALLBACK_UNSUPPORTED else fallback_error
    try:
        if not _kernel.SetFileInformationByHandle(handle, _FILE_RENAME_INFO_EX, buffer, len(buffer)):
            fallback_error = ctypes.get_last_error()
            return error if fallback_error in _RENAME_FALLBACK_UNSUPPORTED else fallback_error
    finally:
        _kernel.CloseHandle(handle)
    return None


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
