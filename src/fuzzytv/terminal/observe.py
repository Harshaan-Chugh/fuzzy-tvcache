"""Turn before/after filesystem manifests into the writes a command made.

A sandbox lists every entry of its root filesystem (no file contents) right
before and right after a command the canonicalizer can't analyze. An entry
whose type, mode, owner, size, inode, ctime or mtime differs, or that exists
on one side only, was changed by the command. The kernel sets ctime on every
content or metadata change and programs can't set it back, so an unchanged
entry was not written, provided the command started on a later clock tick
than the before-listing (the sandbox waits for that) and no other process
runs meanwhile (the sandbox checks that). docs/state-tracking.md, "Observed
writes".

This module is pure: sandboxes do the listing and the hashing.
"""

import hashlib
import posixpath
import re
import uuid
from typing import NamedTuple

from fuzzytv.interfaces import ObservedWrites, fs_dir, fs_file

FIELDS = 9
# GNU find: type, path, mode, uid, gid, size, inode, ctime, mtime, link target.
FIND_FORMAT = r"%y\0%p\0%m\0%U\0%G\0%s\0%i\0%C@\0%T@\0%l\0"

# The commands the fs canonicalizer reuses are bash builtins (echo, cd) and
# external programs found on PATH and linked against shared libraries (cat,
# ls, mkdir). A command that replaces any of them, or the shell, or the
# dynamic loader's inputs, changes what every later read prints.
TOOL_NAMES = frozenset({"cat", "ls", "mkdir", "bash", "sh", "dash", "env"})
_SHARED_LIBRARY = re.compile(r"\.so(\.[0-9]+)*$")
# Language package trees are not on the loader's search path.
_PACKAGE_DIRS = frozenset({"site-packages", "dist-packages", "node_modules"})

HASH_FILE_LIMIT = 1 << 20  # larger changed files get a unique, never-shared state
HASH_TOTAL_LIMIT = 64 << 20


class Entry(NamedTuple):
    kind: str  # find %y: f d l p s c b
    mode: str
    uid: str
    gid: str
    size: str
    inode: str
    ctime: str
    mtime: str
    target: str  # symlink target, "" otherwise


Manifest = dict[str, Entry]


def parse_manifest(raw: str) -> Manifest:
    """Records written with FIND_FORMAT. Raises ValueError if malformed."""
    fields = raw.split("\0")
    if fields[-1] != "":
        raise ValueError("manifest does not end with a separator")
    fields.pop()
    if len(fields) % (FIELDS + 1):
        raise ValueError("manifest has a partial record")
    manifest: Manifest = {}
    for start in range(0, len(fields), FIELDS + 1):
        kind, path, *rest = fields[start:start + FIELDS + 1]
        if not path.startswith("/") or len(kind) != 1:
            raise ValueError(f"bad manifest record for {path!r}")
        manifest[path] = Entry(kind, *rest)
    if "/" not in manifest:
        raise ValueError("manifest does not include /")
    return manifest


def parse_mount_points(mountinfo: str) -> frozenset[str]:
    """Mount points other than / from /proc/self/mountinfo."""
    points = set()
    for line in mountinfo.splitlines():
        if not line:
            continue
        parts = line.split(" ")
        if len(parts) < 5:
            raise ValueError("malformed mountinfo line")
        point = re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), parts[4])
        if point != "/":
            points.add(point)
    return frozenset(points)


def changed_paths(before: Manifest, after: Manifest) -> set[str]:
    return {
        path for path in before.keys() | after.keys()
        if before.get(path) != after.get(path)
    }


def refusal(changed: set[str], before: Manifest, after: Manifest) -> str | None:
    """Why these changes can't be tracked by path, or None."""
    for path in sorted(changed):
        kinds = {entry.kind for entry in (before.get(path), after.get(path)) if entry}
        if "l" in kinds:
            return f"symlink changed: {path}"
        name = posixpath.basename(path)
        if name in TOOL_NAMES:
            return f"command binary changed: {path}"
        if path.startswith("/etc/ld.so"):
            return f"loader configuration changed: {path}"
        if _SHARED_LIBRARY.search(name) and not _PACKAGE_DIRS & set(path.split("/")):
            return f"shared library changed: {path}"
    return None


def files_to_hash(changed: set[str], after: Manifest) -> list[str]:
    """Changed regular files small enough to hash, within the total budget."""
    chosen, total = [], 0
    for path in sorted(changed):
        entry = after.get(path)
        if entry is None or entry.kind != "f":
            continue
        size = int(entry.size)
        if size > HASH_FILE_LIMIT or total + size > HASH_TOTAL_LIMIT:
            continue
        chosen.append(path)
        total += size
    return chosen


def parse_sha256sum(raw: str) -> dict[str, str]:
    """`sha256sum -z` output: `<64 hex>  <path>` records ending in NUL."""
    digests = {}
    for record in raw.split("\0"):
        if not record:
            continue
        digest, sep, path = record[:64], record[64:66], record[66:]
        if sep != "  " or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("malformed sha256sum output")
        digests[path] = digest
    return digests


def observed_writes(
    changed: set[str], after: Manifest, digests: dict[str, str],
    mount_points: frozenset[str],
) -> ObservedWrites:
    """New states of every changed path's file and directory components.

    A file's state is its type, mode, owner and content digest; a file whose
    content was not hashed gets a random state that no other rollout shares.
    A directory's state is its sorted entry names (what plain `ls` prints)
    plus its mode and owner. Entries are grouped by parent, so a changed
    directory gets its listing from the after-manifest.
    """
    children: dict[str, list[str]] = {}
    for path in after:
        if path != "/":
            children.setdefault(posixpath.dirname(path), []).append(
                posixpath.basename(path)
            )
    states: dict[str, str] = {}
    for path in changed:
        entry = after.get(path)
        if entry is None:
            file_state = dir_state = "absent"
        else:
            owner = f"{entry.mode}:{entry.uid}:{entry.gid}"
            if entry.kind == "f":
                content = digests.get(path) or f"unhashed:{uuid.uuid4().hex}"
                file_state = f"file:{owner}:{content}"
            else:
                file_state = f"{entry.kind}:{owner}"
            if entry.kind == "d":
                names = "\0".join(sorted(children.get(path, [])))
                dir_state = "entries:" + hashlib.sha256(names.encode()).hexdigest()
            else:
                dir_state = f"not a directory:{entry.kind}"
        states[fs_file(path)] = file_state
        states[fs_dir(path)] = dir_state
    links = frozenset(path for path, entry in after.items() if entry.kind == "l")
    return ObservedWrites(states, links | mount_points)
