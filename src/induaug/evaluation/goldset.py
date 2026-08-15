"""Cryptographic manifest and leakage checks for a sealed real gold set."""

from __future__ import annotations

import json
import stat
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence

from ..utils import canonical_json, sha256_file


class GoldSetViolation(RuntimeError):
    pass


@dataclass(frozen=True)
class GoldSetEntry:
    path: str
    sha256: str
    size: int


class GoldSetManifest:
    """A manifest that proves identity and training-set disjointness.

    The manifest is a guardrail, not a full access-control system.  Production
    deployments should also enforce separate accounts/buckets and audit logs.
    """

    def __init__(
        self,
        root: Path,
        entries: Sequence[GoldSetEntry],
        created_utc: str,
        manifest_sha256: str,
        metadata: Optional[Mapping[str, object]] = None,
    ):
        self.root = Path(root).resolve()
        self.entries = tuple(entries)
        self.created_utc = created_utc
        self.manifest_sha256 = manifest_sha256
        self.metadata = dict(metadata or {})

    @classmethod
    def create(
        cls,
        root: Path,
        files: Iterable[Path],
        metadata: Optional[Mapping[str, object]] = None,
    ) -> "GoldSetManifest":
        root = Path(root).resolve()
        entries: List[GoldSetEntry] = []
        for file_path in sorted({Path(item).resolve() for item in files}):
            try:
                relative = file_path.relative_to(root)
            except ValueError as exc:
                raise GoldSetViolation("gold-set file is outside root: %s" % file_path) from exc
            if not file_path.is_file():
                raise GoldSetViolation("gold-set file does not exist: %s" % file_path)
            entries.append(
                GoldSetEntry(
                    path=relative.as_posix(),
                    sha256=sha256_file(file_path),
                    size=file_path.stat().st_size,
                )
            )
        if not entries:
            raise GoldSetViolation("cannot create an empty gold-set manifest")
        created = datetime.now(timezone.utc).isoformat()
        payload = {
            "root_name": root.name,
            "created_utc": created,
            "entries": [entry.__dict__ for entry in entries],
            "metadata": dict(metadata or {}),
        }
        digest = __import__("hashlib").sha256(canonical_json(payload).encode("utf-8")).hexdigest()
        return cls(root, entries, created, digest, metadata)

    def to_dict(self) -> Dict[str, object]:
        return {
            "schema": "induaug.goldset.v1",
            "root_name": self.root.name,
            "created_utc": self.created_utc,
            "entries": [entry.__dict__ for entry in self.entries],
            "metadata": self.metadata,
            "manifest_sha256": self.manifest_sha256,
        }

    def save(self, path: Path) -> None:
        Path(path).write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: Path, root: Path) -> "GoldSetManifest":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("schema") != "induaug.goldset.v1":
            raise GoldSetViolation("unsupported gold-set manifest schema")
        entries = [GoldSetEntry(**item) for item in data["entries"]]
        manifest = cls(
            root=Path(root),
            entries=entries,
            created_utc=str(data["created_utc"]),
            manifest_sha256=str(data["manifest_sha256"]),
            metadata=data.get("metadata", {}),
        )
        manifest._verify_manifest_digest()
        return manifest

    def _verify_manifest_digest(self) -> None:
        payload = {
            "root_name": self.root.name,
            "created_utc": self.created_utc,
            "entries": [entry.__dict__ for entry in self.entries],
            "metadata": self.metadata,
        }
        digest = __import__("hashlib").sha256(canonical_json(payload).encode("utf-8")).hexdigest()
        if digest != self.manifest_sha256:
            raise GoldSetViolation("manifest metadata or entries were modified")

    def verify_files(self, require_read_only: bool = False) -> None:
        self._verify_manifest_digest()
        for entry in self.entries:
            file_path = (self.root / entry.path).resolve()
            try:
                file_path.relative_to(self.root)
            except ValueError as exc:
                raise GoldSetViolation("manifest path escapes root: %s" % entry.path) from exc
            if not file_path.is_file():
                raise GoldSetViolation("gold-set file missing: %s" % entry.path)
            if file_path.stat().st_size != entry.size or sha256_file(file_path) != entry.sha256:
                raise GoldSetViolation("gold-set file changed: %s" % entry.path)
            if require_read_only and file_path.stat().st_mode & (
                stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH
            ):
                raise GoldSetViolation("gold-set file is writable: %s" % entry.path)

    def assert_disjoint(self, training_files: Iterable[Path]) -> None:
        """Reject path aliases and byte-identical copies in the training split."""

        training_paths = tuple(Path(item).resolve() for item in training_files)
        gold_paths = {(self.root / entry.path).resolve() for entry in self.entries}
        overlap = sorted(gold_paths.intersection(training_paths))
        if overlap:
            raise GoldSetViolation(
                "training/gold overlap: " + ", ".join(str(item) for item in overlap[:10])
            )
        gold_hashes = {entry.sha256 for entry in self.entries}
        duplicate_content = []
        for file_path in training_paths:
            if not file_path.is_file():
                raise GoldSetViolation("training file does not exist: %s" % file_path)
            if sha256_file(file_path) in gold_hashes:
                duplicate_content.append(file_path)
        if duplicate_content:
            raise GoldSetViolation(
                "training/gold content overlap: "
                + ", ".join(str(item) for item in duplicate_content[:10])
            )

    def paths(self) -> Sequence[Path]:
        return tuple((self.root / entry.path).resolve() for entry in self.entries)
