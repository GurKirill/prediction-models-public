"""Local POSIX publication of complete immutable records."""

from collections.abc import Iterator
from contextlib import contextmanager, suppress
import fcntl
import os
from pathlib import Path
import stat
from uuid import uuid4


@contextmanager
def storage_errors() -> Iterator[None]:
    try:
        yield
    except OSError as exc:
        raise ValueError("Stage store filesystem operation failed") from exc


@contextmanager
def directory(parent: int, name: str) -> Iterator[int]:
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    with storage_errors():
        child = os.open(name, flags, dir_fd=parent)
    try:
        yield child
    finally:
        os.close(child)


@contextmanager
def owned_path(path: Path) -> Iterator[int]:
    if not path.is_absolute() or path.anchor != "/" or ".." in path.parts:
        raise ValueError("Expected a non-traversing absolute owning path")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    with storage_errors():
        fd = os.open("/", flags)
        try:
            for name in path.parts[1:]:
                child = os.open(name, flags, dir_fd=fd)
                os.close(fd)
                fd = child
        except BaseException:
            os.close(fd)
            raise
    try:
        yield fd
    finally:
        os.close(fd)


def mkdir(parent: int, name: str, *, exist_ok: bool = False) -> None:
    with storage_errors():
        try:
            os.mkdir(name, mode=0o700, dir_fd=parent)
        except FileExistsError:
            if not exist_ok:
                raise
        os.fsync(parent)


def _regular(fd: int) -> None:
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        raise ValueError("Expected a regular stage store file")


def read(parent: int, name: str, *, optional: bool = False, sync: bool = False) -> bytes | None:
    with storage_errors():
        try:
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        except FileNotFoundError:
            if optional:
                return None
            raise
        with os.fdopen(fd, "rb") as file:
            _regular(file.fileno())
            data = file.read()
            if sync:
                os.fsync(file.fileno())
            return data


def publish(parent: int, pending: int, name: str, data: bytes, *, terminal: bool = False) -> bool:
    """Link synced bytes exclusively, then sync the directory holding the new name."""
    temp = uuid4().hex
    with storage_errors():
        fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=pending)
        try:
            with os.fdopen(fd, "wb") as file:
                file.write(data)
                file.flush()
                os.fsync(file.fileno())
            try:
                os.link(temp, name, src_dir_fd=pending, dst_dir_fd=parent, follow_symlinks=False)
            except FileExistsError:
                os.fsync(parent)
                return False
            try:
                os.fsync(parent)
            except OSError as error:
                if terminal:
                    # The caller still holds the publication lock. Remove only
                    # the exact inode linked by this call, never an older receipt.
                    try:
                        source = os.stat(temp, dir_fd=pending, follow_symlinks=False)
                        dest = os.stat(name, dir_fd=parent, follow_symlinks=False)
                        if (source.st_dev, source.st_ino) == (dest.st_dev, dest.st_ino):
                            os.unlink(name, dir_fd=parent)
                            os.fsync(parent)
                    except OSError as cleanup_error:
                        error.add_note(f"Terminal publication cleanup failed: {cleanup_error}")
                raise
            return True
        finally:
            with suppress(OSError):
                os.unlink(temp, dir_fd=pending)


@contextmanager
def lock(parent: int, name: str) -> Iterator[None]:
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    with storage_errors():
        fd = os.open(name, flags, dir_fd=parent)
    try:
        _regular(fd)
        with storage_errors():
            fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)
