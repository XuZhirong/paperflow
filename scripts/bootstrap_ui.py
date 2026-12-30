"""Install the verified frontend asset for an exact GitHub release checkout."""

import ctypes
import errno
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from urllib.parse import quote
from urllib.request import urlopen

ASSET = "paperflow-frontend-dist.tar.gz"
CHECKSUMS = "scripts/release_checksums.json"
INSTALL_RECORD = ".paperflow-release.json"
MAX_ARCHIVE_BYTES = 256 * 1024 * 1024
REPO_PATTERN = r"[A-Za-z0-9][A-Za-z0-9-]*/[A-Za-z0-9_.-]+"
FALLBACK = 1
DEVELOPMENT = 2


class BootstrapError(Exception):
    """A release could not be installed safely."""


def git(root: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(root), *args], text=True, stderr=subprocess.DEVNULL, timeout=5,
    ).strip()


def release_repo(root: Path) -> str:
    repo = os.environ.get("PAPERFLOW_GITHUB_REPO", "").strip()
    if not repo:
        try:
            origin = git(root, "remote", "get-url", "origin")
        except subprocess.CalledProcessError:
            origin = ""
        match = re.fullmatch(rf"(?:https://github\.com/|git@github\.com:|ssh://git@github\.com/)({REPO_PATTERN})/?", origin)
        if match:
            repo = match[1].removesuffix(".git")
    if not re.fullmatch(REPO_PATTERN, repo) or repo.split("/")[1] in {".", ".."}:
        raise BootstrapError("set PAPERFLOW_GITHUB_REPO to the GitHub release repository (owner/repo)")
    return repo


def pinned_digest(root: Path, commit: str, tag: str) -> str | None:
    # Read the manifest from the tagged commit, so local edits cannot change its trust policy.
    manifest = json.loads(git(root, "show", f"{commit}:{CHECKSUMS}"))
    if not isinstance(manifest, dict):
        raise BootstrapError("invalid release checksum manifest")
    if tag not in manifest:
        return None
    digest = manifest[tag]
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise BootstrapError(f"invalid pinned SHA-256 for {tag}")
    return digest


def download(url: str, archive: Path) -> None:
    with urlopen(url, timeout=15) as response, archive.open("wb") as output:
        while chunk := response.read(1024 * 1024):
            if output.tell() + len(chunk) > MAX_ARCHIVE_BYTES:
                raise BootstrapError("release archive exceeds 256 MiB")
            output.write(chunk)


def verify_checksum(archive: Path, expected: str) -> None:
    with archive.open("rb") as file:
        actual = hashlib.file_digest(file, "sha256").hexdigest()
    if actual != expected:
        raise BootstrapError(f"SHA-256 mismatch for {archive.name}")


def verify_attestation(gh: str, archive: Path, repo: str, tag: str, commit: str) -> None:
    result = subprocess.run(
        [
            gh, "attestation", "verify", str(archive), "--hostname", "github.com", "--repo", repo,
            "--signer-workflow", f"{repo}/.github/workflows/release.yml",
            "--source-ref", f"refs/tags/{tag}", "--source-digest", commit, "--deny-self-hosted-runners",
        ],
        env={**os.environ, "GH_PROMPT_DISABLED": "1"}, stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=45,
    )
    if result.returncode != 0:
        raise BootstrapError(f"GitHub provenance verification failed for {repo}@{tag}")


def extract_dist(archive: Path, target: Path) -> None:
    target.mkdir()
    with tarfile.open(archive, "r:gz") as tar:
        members = tar.getmembers()
        for member in members:
            path = PurePosixPath(member.name)
            if path.is_absolute() or ".." in path.parts or "\\" in member.name or path == PurePosixPath(INSTALL_RECORD):
                raise BootstrapError(f"unsafe archive path: {member.name!r}")
            if not (member.isdir() or member.isfile()) or member.issparse():
                raise BootstrapError(f"unsafe archive entry: {member.name!r}")
        tar.extractall(target, members=members, filter="data")

    for path in target.rglob("*"):
        if path.is_symlink() or ".." in path.relative_to(target).parts:
            raise BootstrapError(f"unsafe extracted path: {path.name!r}")
    if not (target / "index.html").is_file():
        raise BootstrapError("release archive is missing index.html")


def publish_dist(staged: Path, dist: Path) -> None:
    """Publish with one rename, including when dist already contains a build."""
    try:
        os.replace(staged, dist)
        return
    except OSError as exc:
        if exc.errno not in {errno.ENOTEMPTY, errno.EEXIST}:
            raise

    # A nonempty directory cannot be replaced by POSIX rename. Exchange the
    # names instead, leaving the old build at staged for temporary-dir cleanup.
    libc = ctypes.CDLL(None, use_errno=True)
    source, destination = os.fsencode(staged), os.fsencode(dist)
    if sys.platform == "darwin" and hasattr(libc, "renamex_np"):
        swap = libc.renamex_np
        swap.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        result = swap(source, destination, 2)  # RENAME_SWAP
    elif sys.platform == "linux" and hasattr(libc, "renameat2"):
        swap = libc.renameat2
        swap.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
        result = swap(-100, source, -100, destination, 2)  # AT_FDCWD, RENAME_EXCHANGE
    else:
        raise BootstrapError("atomic frontend replacement is unavailable on this platform")
    if result != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(dist))


def already_installed(dist: Path, record: dict[str, str | None]) -> bool:
    marker = dist / INSTALL_RECORD
    index = dist / "index.html"
    if dist.is_symlink() or marker.is_symlink() or index.is_symlink() or not index.is_file():
        return False
    try:
        return json.loads(marker.read_text(encoding="utf-8")) == record
    except (OSError, ValueError):
        return False


def bootstrap(root: Path) -> int:
    try:
        tag = git(root, "describe", "--tags", "--exact-match", "--match", "v[0-9]*")
    except (OSError, subprocess.SubprocessError):
        print("  Prebuilt frontend skipped (no exact release tag in this checkout).")
        return DEVELOPMENT

    try:
        if not re.fullmatch(r"v[0-9][A-Za-z0-9._+-]*", tag):
            raise BootstrapError("unsupported release tag format")
        commit = git(root, "rev-parse", "HEAD")
        repo = release_repo(root)
        digest = pinned_digest(root, commit, tag)
        record = {"tag": tag, "commit": commit, "repo": repo, "sha256": digest}
        dist = root / "frontend" / "dist"
        if already_installed(dist, record):
            print(f"  Verified frontend already installed ({tag}).")
            return 0

        gh = shutil.which("gh") if digest is None else None
        if digest is None and gh is None:
            raise BootstrapError(f"{tag} has no pinned checksum and GitHub CLI is unavailable")
        print(f"  Downloading the frontend for {tag} from {repo}.")
        url = f"https://github.com/{repo}/releases/download/{quote(tag, safe='')}/{ASSET}"
        with tempfile.TemporaryDirectory(prefix=".paperflow-ui-", dir=dist.parent) as temp:
            work = Path(temp)
            archive = work / ASSET
            download(url, archive)
            if digest is not None:
                verify_checksum(archive, digest)
            else:
                verify_attestation(gh, archive, repo, tag, commit)
            staged = work / "dist"
            extract_dist(archive, staged)
            (staged / INSTALL_RECORD).write_text(json.dumps(record), encoding="utf-8")
            publish_dist(staged, dist)
        print(f"  Verified frontend installed ({tag}).")
        return 0
    except (BootstrapError, OSError, EOFError, ValueError, tarfile.TarError, subprocess.SubprocessError) as exc:
        print(f"  Prebuilt frontend skipped ({exc}).")
        return FALLBACK


if __name__ == "__main__":
    sys.exit(bootstrap(Path(__file__).resolve().parents[1]))
