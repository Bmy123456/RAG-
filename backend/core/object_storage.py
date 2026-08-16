"""Tenant-safe object storage adapters for uploaded files and snapshots."""

from __future__ import annotations

import mimetypes
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from typing import Iterator, Protocol
from urllib.parse import urlparse


class ObjectStorage(Protocol):
    def put_file(self, source: str | Path, object_key: str, content_type: str | None = None) -> str: ...
    def delete(self, uri: str) -> None: ...
    def exists(self, uri: str) -> bool: ...
    @contextmanager
    def materialize(self, uri: str) -> Iterator[Path]: ...


def safe_object_key(*parts: object) -> str:
    """Build an object key without allowing absolute paths or traversal."""
    clean: list[str] = []
    for raw_part in parts:
        for part in str(raw_part).replace("\\", "/").split("/"):
            if not part or part == ".":
                continue
            if part == ".." or "\x00" in part:
                raise ValueError("invalid object key")
            clean.append(part)
    if not clean:
        raise ValueError("object key cannot be empty")
    return str(PurePosixPath(*clean))


class FilesystemObjectStorage:
    """Managed local object storage; useful in development and single-node installs."""

    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, object_key: str) -> Path:
        target = (self.root / safe_object_key(object_key)).resolve()
        if target != self.root and self.root not in target.parents:
            raise ValueError("object key escapes storage root")
        return target

    def put_file(self, source: str | Path, object_key: str, content_type: str | None = None) -> str:
        del content_type
        target = self._path(object_key)
        target.parent.mkdir(parents=True, exist_ok=True)
        source_path = Path(source).resolve()
        if source_path != target:
            shutil.copy2(source_path, target)
        return str(target)

    def delete(self, uri: str) -> None:
        path = Path(uri).resolve()
        if path == self.root or self.root not in path.parents:
            return
        path.unlink(missing_ok=True)

    def exists(self, uri: str) -> bool:
        path = Path(uri).resolve()
        return self.root in path.parents and path.is_file()

    @contextmanager
    def materialize(self, uri: str) -> Iterator[Path]:
        path = Path(uri)
        if not path.is_file():
            raise FileNotFoundError(uri)
        yield path


class S3ObjectStorage:
    """S3-compatible object storage supporting AWS S3, MinIO, and similar APIs."""

    def __init__(
        self,
        bucket: str,
        prefix: str = "",
        endpoint_url: str | None = None,
        region_name: str | None = None,
        access_key: str = "",
        secret_key: str = "",
        secure: bool = True,
        client=None,
    ):
        if not bucket:
            raise ValueError("OBJECT_STORAGE_BUCKET is required for S3 storage")
        self.bucket = bucket
        self.prefix = safe_object_key(prefix) if prefix else ""
        if client is None:
            try:
                import boto3
            except ImportError as exc:
                raise RuntimeError("boto3 is required for S3 object storage") from exc
            if endpoint_url and not endpoint_url.startswith(("http://", "https://")):
                endpoint_url = ("https://" if secure else "http://") + endpoint_url
            client = boto3.client(
                "s3",
                endpoint_url=endpoint_url or None,
                region_name=region_name or None,
                aws_access_key_id=access_key or None,
                aws_secret_access_key=secret_key or None,
            )
        self._client = client

    def _key(self, object_key: str) -> str:
        key = safe_object_key(object_key)
        return f"{self.prefix}/{key}" if self.prefix else key

    def _parse(self, uri: str) -> str:
        parsed = urlparse(uri)
        if parsed.scheme != "s3" or parsed.netloc != self.bucket:
            raise ValueError("object URI does not belong to configured bucket")
        return safe_object_key(parsed.path.lstrip("/"))

    def put_file(self, source: str | Path, object_key: str, content_type: str | None = None) -> str:
        key = self._key(object_key)
        extra = {"ContentType": content_type or mimetypes.guess_type(str(source))[0] or "application/octet-stream"}
        self._client.upload_file(str(source), self.bucket, key, ExtraArgs=extra)
        return f"s3://{self.bucket}/{key}"

    def delete(self, uri: str) -> None:
        self._client.delete_object(Bucket=self.bucket, Key=self._parse(uri))

    def exists(self, uri: str) -> bool:
        try:
            self._client.head_object(Bucket=self.bucket, Key=self._parse(uri))
            return True
        except Exception:
            return False

    @contextmanager
    def materialize(self, uri: str) -> Iterator[Path]:
        key = self._parse(uri)
        suffix = Path(key).suffix
        with tempfile.TemporaryDirectory(prefix="rag-object-") as directory:
            target = Path(directory) / f"source{suffix}"
            self._client.download_file(self.bucket, key, str(target))
            yield target


def create_object_storage(config: dict | None = None) -> ObjectStorage:
    config = config or {}
    provider = str(config.get("provider", "filesystem")).lower()
    if provider in {"filesystem", "local"}:
        return FilesystemObjectStorage(config.get("root", "data/objects"))
    if provider in {"s3", "minio"}:
        return S3ObjectStorage(
            bucket=config.get("bucket", ""),
            prefix=config.get("prefix", ""),
            endpoint_url=config.get("endpoint_url") or None,
            region_name=config.get("region") or None,
            access_key=config.get("access_key", ""),
            secret_key=config.get("secret_key", ""),
            secure=bool(config.get("secure", True)),
        )
    raise ValueError(f"unsupported object storage provider: {provider}")


_SHARED_STORAGE: ObjectStorage | None = None


def get_object_storage(config: dict | None = None) -> ObjectStorage:
    global _SHARED_STORAGE
    if _SHARED_STORAGE is None:
        _SHARED_STORAGE = create_object_storage(config)
    return _SHARED_STORAGE
