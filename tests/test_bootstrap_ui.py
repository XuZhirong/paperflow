import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import tarfile

import pytest

from scripts import bootstrap_ui as ui


TAG = "v0.1.0"
REPO = "example/paperflow"
INDEX = b"<html>PaperFlow</html>"


def make_archive(path: Path, *entries: tuple[tarfile.TarInfo, bytes]) -> Path:
    with tarfile.open(path, "w:gz") as tar:
        for member, data in entries:
            member.size = len(data)
            tar.addfile(member, io.BytesIO(data))
    return path


def tagged_checkout(root: Path, manifest: dict[str, str], *, tag: str | None = TAG) -> None:
    (root / "scripts").mkdir()
    (root / "frontend").mkdir()
    (root / ui.CHECKSUMS).write_text(json.dumps(manifest), encoding="utf-8")
    commands = [
        ["init", "-q"],
        ["remote", "add", "origin", f"https://github.com/{REPO}.git"],
        ["add", ui.CHECKSUMS],
        ["-c", "user.name=Test", "-c", "user.email=test@example.com", "-c", "commit.gpgSign=false",
         "-c", "core.hooksPath=/dev/null", "commit", "-qm", "Release candidate"],
    ]
    if tag is not None:
        commands.append(["-c", "tag.gpgSign=false", "tag", tag])
    for command in commands:
        subprocess.run(["git", "-C", str(root), *command], check=True)


@pytest.fixture
def checkout(tmp_path, monkeypatch) -> Path:
    monkeypatch.delenv("PAPERFLOW_GITHUB_REPO", raising=False)
    root = tmp_path / "checkout"
    root.mkdir()
    return root


def test_checksum_pass_and_fail(tmp_path):
    archive = tmp_path / ui.ASSET
    archive.write_bytes(b"hello")
    expected = "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"
    ui.verify_checksum(archive, expected)
    archive.write_bytes(b"changed")
    with pytest.raises(ui.BootstrapError, match="SHA-256 mismatch"):
        ui.verify_checksum(archive, expected)


@pytest.mark.parametrize("name", ["../evil", "/evil", "assets/../evil"])
def test_rejects_archive_traversal(tmp_path, name):
    archive = make_archive(tmp_path / ui.ASSET, (tarfile.TarInfo(name), b"unexpected"))
    target = tmp_path / "staged"
    with pytest.raises(ui.BootstrapError, match="unsafe archive path"):
        ui.extract_dist(archive, target)
    assert not list(target.iterdir())
    assert not (tmp_path / "evil").exists()


@pytest.mark.parametrize("link_type", [tarfile.SYMTYPE, tarfile.LNKTYPE])
def test_rejects_archive_links(tmp_path, link_type):
    link = tarfile.TarInfo("assets/linked.html")
    link.type = link_type
    link.linkname = "index.html"
    archive = make_archive(tmp_path / ui.ASSET, (tarfile.TarInfo("index.html"), INDEX), (link, b""))
    target = tmp_path / "staged"
    with pytest.raises(ui.BootstrapError, match="unsafe archive entry"):
        ui.extract_dist(archive, target)
    assert not list(target.iterdir())


def test_rejects_archive_without_index(tmp_path):
    archive = make_archive(tmp_path / ui.ASSET, (tarfile.TarInfo("assets/style.css"), b""))
    with pytest.raises(ui.BootstrapError, match="missing index.html"):
        ui.extract_dist(archive, tmp_path / "staged")


def test_untagged_checkout_falls_back_without_network(checkout, monkeypatch, capsys):
    tagged_checkout(checkout, {}, tag=None)
    monkeypatch.setattr(ui, "download", lambda *_: pytest.fail("untagged checkout requested a download"))
    assert ui.bootstrap(checkout) == ui.DEVELOPMENT
    assert "no exact release tag" in capsys.readouterr().out
    assert not (checkout / "frontend/dist").exists()


def test_offline_release_falls_back(checkout, monkeypatch, capsys):
    tagged_checkout(checkout, {TAG: "0" * 64})

    def offline(*_):
        raise OSError("offline")

    monkeypatch.setattr(ui, "download", offline)
    assert ui.bootstrap(checkout) == ui.FALLBACK
    assert "offline" in capsys.readouterr().out
    assert not list((checkout / "frontend").iterdir())


def test_checksum_mismatch_preserves_existing_dist(checkout, monkeypatch, capsys):
    tagged_checkout(checkout, {TAG: "0" * 64})
    dist = checkout / "frontend/dist"
    dist.mkdir()
    (dist / "index.html").write_bytes(b"existing build")
    monkeypatch.setattr(ui, "download", lambda _, path: path.write_bytes(b"bad archive"))
    monkeypatch.setattr(ui, "extract_dist", lambda *_: pytest.fail("unverified archive was extracted"))
    assert ui.bootstrap(checkout) == ui.FALLBACK
    assert "SHA-256 mismatch" in capsys.readouterr().out
    assert (dist / "index.html").read_bytes() == b"existing build"
    assert list(dist.parent.iterdir()) == [dist]


def test_publish_dist_exchanges_existing_directory(tmp_path):
    staged = tmp_path / "staged"
    dist = tmp_path / "dist"
    staged.mkdir()
    dist.mkdir()
    (staged / "index.html").write_bytes(INDEX)
    (dist / "index.html").write_bytes(b"previous build")
    staged_inode = staged.stat().st_ino
    dist_inode = dist.stat().st_ino

    ui.publish_dist(staged, dist)

    assert dist.stat().st_ino == staged_inode
    assert staged.stat().st_ino == dist_inode
    assert (dist / "index.html").read_bytes() == INDEX
    assert (staged / "index.html").read_bytes() == b"previous build"


def test_tagged_release_installs_and_reuses_verified_bundle(checkout, tmp_path, monkeypatch):
    archive = make_archive(tmp_path / ui.ASSET, (tarfile.TarInfo("index.html"), INDEX))
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    tagged_checkout(checkout, {TAG: digest})
    (checkout / ui.CHECKSUMS).write_text("{}", encoding="utf-8")

    def fetch(url, destination):
        assert url == f"https://github.com/{REPO}/releases/download/{TAG}/{ui.ASSET}"
        shutil.copyfile(archive, destination)

    monkeypatch.setattr(ui, "download", fetch)
    assert ui.bootstrap(checkout) == 0
    dist = checkout / "frontend/dist"
    assert (dist / "index.html").read_bytes() == INDEX
    assert list(dist.parent.iterdir()) == [dist]

    monkeypatch.setattr(ui, "download", lambda *_: pytest.fail("verified bundle was downloaded again"))
    assert ui.bootstrap(checkout) == 0


def test_attestation_is_bound_to_release_workflow_tag_and_commit(checkout, tmp_path, monkeypatch):
    archive = make_archive(tmp_path / ui.ASSET, (tarfile.TarInfo("index.html"), INDEX))
    tagged_checkout(checkout, {})
    commit = ui.git(checkout, "rev-parse", "HEAD")
    run = subprocess.run

    def run_command(args, **kwargs):
        if args[0] != "gh":
            return run(args, **kwargs)
        assert args[1:3] == ["attestation", "verify"]
        assert args[args.index("--repo") + 1] == REPO
        assert args[args.index("--source-ref") + 1] == f"refs/tags/{TAG}"
        assert args[args.index("--source-digest") + 1] == commit
        assert args[args.index("--signer-workflow") + 1] == f"{REPO}/.github/workflows/release.yml"
        assert kwargs["env"]["GH_PROMPT_DISABLED"] == "1"
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(ui, "download", lambda _, path: shutil.copyfile(archive, path))
    monkeypatch.setattr(ui.shutil, "which", lambda cmd: cmd if cmd == "gh" else None)
    monkeypatch.setattr(ui.subprocess, "run", run_command)
    assert ui.bootstrap(checkout) == 0
