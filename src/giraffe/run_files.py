"""Open and publish regular files used by Giraffe's run directory."""

import errno
import os
from pathlib import Path
import stat

if os.name == "nt":
    from . import _windows_files


_NAME_SURROGATE_BIT = 0x20000000


def is_name_surrogate(tag: int) -> bool:
    """IsReparseTagNameSurrogate: symlinks, junctions and WSL links, not OneDrive or dedup data."""
    return bool(tag & _NAME_SURROGATE_BIT)


def is_link(path: Path) -> bool:
    """Include Windows junctions and other name-surrogate reparse points in managed path checks."""
    if os.name != "nt":
        return path.is_symlink()
    try:
        info = path.lstat()
        return bool(info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT
                    and is_name_surrogate(info.st_reparse_tag))
    except (FileNotFoundError, NotADirectoryError):
        return False


def replace_run_file(source: Path, destination: Path) -> None:
    if os.name == "nt":
        _windows_files.move_file(source, destination, replace=True)
    else:
        source.replace(destination)


class NonRegularFileError(OSError):
    """The opened descriptor identifies a directory, pipe or other non-regular file."""


def open_regular(path: Path | str, flags: int, mode: int = 0o600, *, follow_symlinks: bool = False) -> int:
    """Check the opened descriptor, including when an existing file is opened for append."""
    if os.name == "nt":
        fd = _windows_files.open_file(path, flags, follow_symlinks=follow_symlinks)
    else:
        flags |= os.O_NONBLOCK
        if not follow_symlinks:
            flags |= os.O_NOFOLLOW
        fd = os.open(path, flags, mode)
    try:
        info = os.fstat(fd)
        if os.name == "nt" and not follow_symlinks:
            tag = _windows_files.descriptor_reparse_tag(fd)
            if tag is not None and is_name_surrogate(tag):
                raise OSError(errno.ELOOP, "Refusing a symbolic link or junction", os.fspath(path))
        if not stat.S_ISREG(info.st_mode):
            raise NonRegularFileError(errno.EINVAL, "Not a regular file", os.fspath(path))
    except BaseException:
        os.close(fd)
        raise
    return fd
