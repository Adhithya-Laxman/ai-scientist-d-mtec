"""Hash-addressed frozen source; hard links preserve executable historical paths."""
import hashlib
import os
from pathlib import Path
import shutil
import stat
import tempfile

from ai_scientist import PipelineError
from .storage import file_hash, require_private


class SourceStore:
    """A copyfile-compatible writer for one private, immutable runtime tree."""

    def __init__(self, repo, destination, *, sync_each=True):
        self.repo = Path(repo).resolve()
        self.destination = Path(destination).absolute()
        self.objects = self.repo/'results/runtime-sources/objects'
        self.sync_each = sync_each
        self.pending_directories = set()
        require_private(self.repo, [self.destination, self.objects])
        self.objects.mkdir(parents=True, exist_ok=True, mode=0o700)

    def copyfile(self, source, destination):
        source, destination = Path(source).absolute(), Path(destination).absolute()
        if (not destination.is_relative_to(self.destination) or '..' in destination.parts
                or any(p.is_symlink() for p in (destination, *destination.parents)
                       if p.is_relative_to(self.repo))
                or any(p.is_symlink() for p in (self.objects, *self.objects.parents)
                       if p.is_relative_to(self.repo))):
            raise PipelineError('Frozen source references must stay in private regular paths.')
        if (any(p.is_symlink() for p in (source, *source.parents))
                or not source.is_file()):
            raise PipelineError('Frozen source must be a regular file without symlinks.')
        before = source.stat()
        raw = source.read_bytes()
        key = hashlib.sha256(raw).hexdigest()
        obj = self.objects/key
        created = False
        if obj.is_symlink():
            raise PipelineError('Shared source object must not be a symlink.')
        if not obj.exists():
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(dir=self.objects, delete=False) as stream:
                    temporary = Path(stream.name)
                    stream.write(raw); stream.flush()
                    temporary.chmod(0o400)
                    os.utime(temporary, ns=(before.st_atime_ns, before.st_mtime_ns))
                    os.fsync(stream.fileno())
                try:
                    os.link(temporary, obj)
                    created = True
                except FileExistsError:
                    pass
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
        if (not obj.is_file() or obj.is_symlink() or stat.S_IMODE(obj.stat().st_mode) != 0o400
                or file_hash(obj) != key):
            raise PipelineError('Shared source object is corrupt or writable.')
        if created:
            self.pending_directories.add(self.objects)
            self.flush()  # The object must be durable before replacing an original.
        after = source.stat()
        if ((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
                != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
                or file_hash(source) != key):
            raise PipelineError('Source changed while freezing; no reference was published.')
        destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        if destination.exists() and os.path.samefile(obj, destination):
            return str(destination)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
                temporary = Path(stream.name)
            temporary.unlink()
            os.link(obj, temporary)
            os.replace(temporary, destination)
            self.pending_directories.add(destination.parent)
            if self.sync_each:
                self.flush()
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return str(destination)

    def flush(self):
        """Commit staged directory changes before reporting a historical batch done."""
        for directory in sorted(self.pending_directories):
            fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        self.pending_directories.clear()


def freeze_package(repo, source, destination):
    """Freeze a new package without duplicating bytes already saved by another run."""
    store = SourceStore(repo, destination)
    return shutil.copytree(source, destination, copy_function=store.copyfile,
                           ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
