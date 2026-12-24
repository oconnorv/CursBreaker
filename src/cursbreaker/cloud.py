"""Scans that are in cloud storage, and finished files that go there.

Wherever a folder of this computer can be named, the address of one in the cloud will do:

    s3://bucket/folder                                      Amazon S3, and what works like it
    gs://bucket/folder                                      Google Cloud Storage
    https://account.blob.core.windows.net/container/folder  Azure Blob Storage
    https://example.org/letter.jpg                          a file on the web, only to read

Who one is, is tried in this order: whoever is signed in to that cloud on this computer,
then the keys that a person has pasted, then nobody, which is enough to read what is
public. The next is tried when one is refused.

The libraries of the clouds are big, so each is loaded only when it is needed. Whatever
goes wrong comes out as a ``CloudTrouble`` that a person can read.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Iterator
from urllib.parse import unquote, urlsplit

from .config import CLOUD_KEYS, Settings
from .images import SUPPORTED_EXT

log = logging.getLogger(__name__)

LABELS = {
    "s3": "Amazon S3", "gs": "Google Cloud Storage", "azure": "Azure Blob Storage",
    "web": "The website",
}
_CONNECT, _READ = 15, 60  # seconds without an answer
_CHUNK = 1024 * 1024
_TYPES = {
    ".pdf": "application/pdf", ".txt": "text/plain; charset=utf-8",
    ".html": "text/html; charset=utf-8", ".hocr": "text/html; charset=utf-8",
    ".xml": "application/xml",
}


class CloudTrouble(Exception):
    """Why something in the cloud didn't work. ``kind`` is "address", "denied",
    "missing", "offline" or "other"."""

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind


@dataclass(frozen=True)
class Address:
    kind: str       # s3 | gs | azure | web
    bucket: str     # for Azure "account/container", for the web the whole address
    path: str = ""  # without a slash at either end

    def __str__(self) -> str:
        if self.kind == "web":
            return self.bucket
        account, _, container = self.bucket.partition("/")
        start = (
            f"https://{account}.blob.core.windows.net/{container}"
            if self.kind == "azure" else f"{self.kind}://{self.bucket}"
        )
        return f"{start}/{self.path}" if self.path else start

    def __truediv__(self, name: str) -> Address:
        return replace(self, path=f"{self.path}/{name}" if self.path else name)


@dataclass(frozen=True)
class Entry:
    """A file in the cloud."""

    name: str
    path: str
    size: int  # 0 if it isn't known


def parse(text: str) -> Address | None:
    """The address in the cloud that ``text`` is, or ``None`` if it is a folder of this
    computer. Raises ``CloudTrouble`` for an address that can't be one."""
    text = text.strip().strip('"').strip()
    scheme, separator, rest = text.partition("://")
    if not separator:
        return None
    scheme = scheme.lower()
    host, _, path = rest.partition("/")
    if scheme in ("s3", "gs"):
        return _in_bucket(scheme, host, path)
    if scheme not in ("http", "https") or not host:
        raise CloudTrouble(
            "address",
            f"CursBreaker doesn't know addresses like {text}. They begin with s3://, gs:// or "
            "https://.",
        )
    host = host.lower()
    if azure := re.fullmatch(r"([a-z0-9]+)\.blob\.core\.windows\.net", host):
        if "?" in path:
            raise CloudTrouble(
                "address",
                "Leave out the question mark and what follows it: that is a key. Paste it under "
                "“Keys for cloud storage” instead.",
            )
        container, _, folder = path.partition("/")
        if not container:
            raise CloudTrouble("address", "The name of the container is missing in this address.")
        return Address("azure", f"{azure[1]}/{unquote(container)}", unquote(folder).strip("/"))
    if "?" not in path:  # the same buckets, the way a browser shows them
        if amazon := re.fullmatch(r"(.+)\.s3[.-](?:[a-z0-9-]+\.)?amazonaws\.com", host):
            return _in_bucket("s3", amazon[1], unquote(path))
        if host in ("storage.googleapis.com", "storage.cloud.google.com"):
            bucket, _, path = unquote(path).partition("/")
            return _in_bucket("gs", bucket, path)
    return Address("web", text)


def _in_bucket(kind: str, bucket: str, path: str) -> Address:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]+", bucket):
        raise CloudTrouble("address", f"The name of the bucket is missing, or isn't right: {bucket}")
    return Address(kind, bucket, path.strip("/"))


# --------------------------------------------------------------------------- #
# What one can do there
# --------------------------------------------------------------------------- #
class Store:
    """One bucket. The clouds differ in what is below ``_logins``."""

    kind = ""

    def __init__(self, bucket: str, settings: Settings):
        self.bucket, self.settings = bucket, settings
        self._made: dict[int, Any] = {}
        self._works = 0  # which login did, the last time
        self.label = LABELS[self.kind]

    def files(self, folder: str) -> list[Entry]:
        """The files directly in a folder, by name; or the one file of that name."""
        if folder:
            entry = self._run(lambda client: self._stat(client, folder))
            if entry and entry[1]:  # some keep folders as files without anything in them
                return [Entry(folder.rsplit("/", 1)[-1], folder, entry[1])]
        prefix = f"{folder}/" if folder else ""
        found = self._run(lambda client: list(self._list(client, prefix)))
        return sorted(
            (Entry(path[len(prefix):], path, size) for path, size in found
             if path != prefix and not path.endswith("/")),
            key=lambda entry: entry.name.lower(),
        )

    def has_folder(self, folder: str) -> bool:
        return self._run(lambda client: any(True for _ in self._list(client, f"{folder}/")))

    def stamp(self, path: str) -> tuple[int, int] | None:
        """When a file was last changed, and its size. ``None`` if there is none."""
        return self._run(lambda client: self._stat(client, path))

    def download(self, entry: Entry, target: Path, going_on: Callable[[int], None]) -> None:
        """``going_on`` gets the bytes so far, and can raise something to stop it."""
        partial = target.with_name(target.name + ".part")

        # Someone who may look into a bucket may still not be the one who may read it.
        def fetch(client) -> None:
            done = 0
            with partial.open("wb") as out:
                for part in self._read(client, entry.path):
                    out.write(part)
                    done += len(part)
                    going_on(done)
        try:
            self._run(fetch)
            os.replace(partial, target)
        finally:
            partial.unlink(missing_ok=True)

    def upload(self, source: Path, path: str) -> None:
        kind = _TYPES.get(source.suffix.lower(), "application/octet-stream")
        self._run(lambda client: self._write(client, source, path, kind), writing=True)

    # ---- who one is ----------------------------------------------------------- #
    def _logins(self) -> list[Callable[[], Any]]:
        """For each way to be let in, what makes its client, or returns ``None`` if
        there is no such login. The last is nobody's."""
        raise NotImplementedError

    def _run(self, do: Callable[[Any], Any], writing: bool = False) -> Any:
        logins = self._logins()
        order = list(range(len(logins) - writing))  # nobody can't write
        if self._works in order:
            order.insert(0, order.pop(self._works))
        refused = None
        for i in order:
            try:
                if i not in self._made:
                    self._made[i] = logins[i]()
                if self._made[i] is None:
                    continue
                answer = do(self._made[i])
            except CloudTrouble:
                raise
            except Exception as exc:
                ours = type(exc).__module__ == "builtins"  # the libraries have their own
                if ours and isinstance(exc, OSError) and not isinstance(
                    exc, (ConnectionError, TimeoutError)
                ):
                    raise  # the disk of this computer: that is for whoever asked
                trouble = self._explained(exc)
                if trouble.kind != "denied":
                    raise trouble from exc
                log.info("Refused by %s: %s", self.kind, exc)
                refused = refused or exc
                continue
            self._works = i
            return answer
        _STORES.clear()  # so that signing in, or another key, counts at once
        raise CloudTrouble("denied", (
            f"{self.label} doesn't let CursBreaker {'save files in' if writing else 'into'} "
            f"{self.bucket.rpartition('/')[2]}. Sign in to it on this computer, or paste a key for "
            "it in Advanced settings, under “Keys for cloud storage”."
        )) from refused

    def _explained(self, exc: Exception) -> CloudTrouble:
        label = self.label
        status = 0 if isinstance(exc, (ConnectionError, TimeoutError)) else self._status(exc)
        if status in (401, 403):
            return CloudTrouble("denied", str(exc))
        if status == 404:
            what = self.bucket if self.kind == "web" else self.bucket.rpartition("/")[2]
            return CloudTrouble("missing", f"{label} has nothing by the name of {what}. Is it spelled right?")
        if status == 0:
            return CloudTrouble(
                "offline", f"{label} can't be reached. Is this computer connected to the internet, "
                "and is the address right?"
            )
        log.warning("Trouble with %s", label, exc_info=exc)
        why = next(iter(str(exc).splitlines()), "") or type(exc).__name__
        return CloudTrouble("other", f"{label} says: {why[:300]}")

    def _status(self, exc: Exception) -> int | None:
        """The HTTP status that ``exc`` stands for: 401 also for a login that is no good
        any more, 0 if there was no answer, ``None`` if it is something else."""
        raise NotImplementedError

    # ---- what is done with a client -------------------------------------------- #
    def _list(self, client, prefix: str) -> Iterator[tuple[str, int]]:
        raise NotImplementedError

    def _stat(self, client, path: str) -> tuple[int, int] | None:
        raise NotImplementedError

    def _read(self, client, path: str) -> Iterator[bytes]:
        raise NotImplementedError

    def _write(self, client, source: Path, path: str, content_type: str) -> None:
        raise NotImplementedError


def _nanoseconds(when) -> int:
    return round(when.timestamp()) * 1_000_000_000


class _S3(Store):
    kind = "s3"

    def __init__(self, bucket, settings):
        super().__init__(bucket, settings)
        if settings.s3_endpoint.strip():
            self.label = settings.s3_endpoint.strip().rpartition("://")[2]

    def _logins(self):
        s = self.settings
        return [
            lambda: self._client(),
            lambda: self._client(
                aws_access_key_id=s.s3_key_id, aws_secret_access_key=s.s3_secret
            ) if s.s3_key_id and s.s3_secret else None,
            lambda: self._client(nobody=True),
        ]

    def _client(self, nobody: bool = False, **keys):
        import boto3
        from botocore import UNSIGNED
        from botocore.config import Config

        session = boto3.session.Session(**keys)
        if not nobody and session.get_credentials() is None:
            return None
        endpoint = self.settings.s3_endpoint.strip()
        if endpoint and "://" not in endpoint:
            endpoint = f"https://{endpoint}"
        # The others have the region in their address, if it matters to them.
        region = re.search(r"//(?:.+\.)?s3[.-]([a-z]+-[a-z0-9-]+)\.", endpoint)
        options = {"signature_version": UNSIGNED} if nobody else {}
        return session.client(
            "s3", endpoint_url=endpoint or None,
            region_name=region[1] if region else session.region_name or "us-east-1",
            config=Config(
                connect_timeout=_CONNECT, read_timeout=_READ,
                retries={"max_attempts": 3, "mode": "standard"},
                # What Amazon has added lately, others don't always understand.
                request_checksum_calculation="when_required",
                response_checksum_validation="when_required",
                s3={"addressing_style": "path" if endpoint else "auto"}, **options,
            ),
        )

    def _status(self, exc):
        from botocore import exceptions as e

        if isinstance(exc, e.ClientError):
            return exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
        if isinstance(exc, (
            e.NoCredentialsError, e.PartialCredentialsError, e.CredentialRetrievalError,
            e.SSOError, e.TokenRetrievalError, e.ProfileNotFound,
        )):
            return 401
        return 0 if isinstance(exc, (e.HTTPClientError, e.ConnectionError)) else None

    def _list(self, client, prefix):
        pages = client.get_paginator("list_objects_v2").paginate(
            Bucket=self.bucket, Prefix=prefix, Delimiter="/"
        )
        for page in pages:
            for item in page.get("Contents", ()):
                yield item["Key"], item["Size"]
            for folder in page.get("CommonPrefixes", ()):
                yield folder["Prefix"], 0

    def _stat(self, client, path):
        # Listing it, because asking for it says "refused" where it means "not there" to
        # whoever may only read files.
        found = client.list_objects_v2(Bucket=self.bucket, Prefix=path, MaxKeys=1)
        for item in found.get("Contents", ()):
            if item["Key"] == path:
                return _nanoseconds(item["LastModified"]), item["Size"]
        return None

    def _read(self, client, path):
        yield from client.get_object(Bucket=self.bucket, Key=path)["Body"].iter_chunks(_CHUNK)

    def _write(self, client, source, path, content_type):
        from boto3.exceptions import S3UploadFailedError

        try:
            client.upload_file(
                str(source), self.bucket, path, ExtraArgs={"ContentType": content_type}
            )
        except S3UploadFailedError as exc:
            raise exc.__context__ or exc  # it only has the words of the error it is about


class _GoogleCloud(Store):
    kind = "gs"

    def _logins(self):
        return [self._signed_in, self._with_key, self._nobody]

    def _signed_in(self):
        import google.auth
        from google.auth.exceptions import DefaultCredentialsError

        try:
            found, project = google.auth.default(
                scopes=["https://www.googleapis.com/auth/devstorage.read_write"]
            )
        except DefaultCredentialsError:
            return None
        return self._client(found, project)

    def _with_key(self):
        from google.oauth2 import service_account

        if not self.settings.gcs_key:
            return None
        info = json.loads(self.settings.gcs_key)
        return self._client(service_account.Credentials.from_service_account_info(
            info, scopes=["https://www.googleapis.com/auth/devstorage.read_write"]
        ), info.get("project_id"))

    def _client(self, credentials, project):
        from google.cloud import storage

        # The project only matters for making buckets, but there has to be one.
        return storage.Client(project=project or "none", credentials=credentials)

    def _nobody(self):
        from google.cloud import storage

        return storage.Client.create_anonymous_client()

    @staticmethod
    def _patience() -> dict:
        from google.cloud.storage.retry import DEFAULT_RETRY

        return {"timeout": (_CONNECT, _READ), "retry": DEFAULT_RETRY.with_timeout(45)}

    def _status(self, exc):
        import requests
        from google.api_core import exceptions as api
        from google.auth import exceptions as auth

        if isinstance(exc, api.RetryError):
            exc = exc.cause or exc
        if isinstance(exc, api.GoogleAPICallError):
            return exc.code
        if isinstance(exc, (auth.TransportError, requests.ConnectionError, requests.Timeout,
                            api.RetryError)):
            return 0
        # ValueError: a key that can't be one.
        return 401 if isinstance(exc, (auth.GoogleAuthError, ValueError)) else None

    def _list(self, client, prefix):
        found = client.list_blobs(self.bucket, prefix=prefix, delimiter="/", **self._patience())
        for blob in found:
            yield blob.name, blob.size or 0
        for folder in found.prefixes:
            yield folder, 0

    def _stat(self, client, path):
        for blob in client.list_blobs(self.bucket, prefix=path, max_results=1, **self._patience()):
            if blob.name == path:
                return _nanoseconds(blob.updated), blob.size or 0
        return None

    def _read(self, client, path):
        blob = client.bucket(self.bucket).blob(path, chunk_size=4 * _CHUNK)
        with blob.open("rb", **self._patience()) as file:
            while part := file.read(_CHUNK):
                yield part

    def _write(self, client, source, path, content_type):
        client.bucket(self.bucket).blob(path).upload_from_filename(
            str(source), content_type=content_type, **self._patience()
        )


class _Azure(Store):
    kind = "azure"

    def _logins(self):
        return [self._signed_in, self._with_key, lambda: self._client(None)]

    def _signed_in(self):
        from azure.core.exceptions import ClientAuthenticationError
        from azure.identity import DefaultAzureCredential

        # That nobody is signed in is nothing to fill the log with.
        logging.getLogger("azure.identity").setLevel(logging.ERROR)
        # Without the one that only a computer in Azure's own halls has: asking for it
        # takes long everywhere else.
        login = DefaultAzureCredential(exclude_managed_identity_credential=True)
        # Ask now: in the middle of a request, not being signed in passes for a bad line,
        # and is tried again and again.
        try:
            login.get_token("https://storage.azure.com/.default")
        except ClientAuthenticationError:
            return None
        return self._client(login)

    def _with_key(self):
        from azure.core.credentials import AzureNamedKeyCredential, AzureSasCredential

        key = self.settings.azure_key.strip()
        if not key:
            return None
        if "sig=" in key:
            return self._client(AzureSasCredential(key.partition("?")[2] or key))
        if whole := re.search(r"AccountKey=([^;]+)", key):  # a "connection string"
            key = whole[1]
        return self._client(AzureNamedKeyCredential(self.bucket.partition("/")[0], key))

    @staticmethod
    def _url(account: str) -> str:
        return f"https://{account}.blob.core.windows.net"

    def _client(self, credential):
        from azure.storage.blob import ContainerClient, ExponentialRetry

        account, _, container = self.bucket.partition("/")
        return ContainerClient(
            self._url(account), container, credential=credential,
            # By itself, it would wait a quarter of a minute before it tries again.
            retry_policy=ExponentialRetry(initial_backoff=1, increment_base=2, random_jitter_range=1),
            connection_timeout=_CONNECT, read_timeout=_READ,
        )

    def _status(self, exc):
        from azure.core import exceptions as e

        if isinstance(exc, e.ClientAuthenticationError):
            return 401
        if isinstance(exc, e.HttpResponseError):
            # "Public access is not permitted on this storage account."
            return 403 if exc.status_code == 409 else exc.status_code
        if isinstance(exc, (e.ServiceRequestError, e.ServiceResponseError)):
            return 0
        return 401 if isinstance(exc, ValueError) else None  # a key that can't be one

    def _list(self, client, prefix):
        for item in client.walk_blobs(name_starts_with=prefix, delimiter="/"):
            yield item.name, getattr(item, "size", 0) or 0

    def _stat(self, client, path):
        for item in client.list_blobs(name_starts_with=path, results_per_page=1):
            if item.name == path:
                return _nanoseconds(item.last_modified), item.size
            break
        return None

    def _read(self, client, path):
        yield from client.download_blob(path).chunks()

    def _write(self, client, source, path, content_type):
        from azure.storage.blob import ContentSettings

        with source.open("rb") as data:
            client.upload_blob(
                path, data, overwrite=True,
                content_settings=ContentSettings(content_type=content_type),
            )


class _Web(Store):
    """A file that anyone who has its address can open."""

    kind = "web"

    def _logins(self):
        def client():
            import httpx

            return httpx.Client(
                timeout=httpx.Timeout(_READ, connect=_CONNECT), follow_redirects=True
            )
        return [client]

    def files(self, folder):
        def look(client):
            with client.stream("GET", self.bucket) as answer:
                answer.raise_for_status()
                size = int(answer.headers.get("content-length") or 0)
                return answer.headers.get("content-type", "").partition(";")[0].strip(), size
        kind, size = self._run(look)
        name = unquote(urlsplit(self.bucket).path).rsplit("/", 1)[-1] or "scan"
        if Path(name).suffix.lower() not in SUPPORTED_EXT:
            ending = {
                "image/jpeg": ".jpg", "image/png": ".png", "image/tiff": ".tif",
                "image/gif": ".gif", "application/pdf": ".pdf",
            }.get(kind)
            if not ending:
                raise CloudTrouble("address", (
                    "This link doesn't lead to a scan. An ordinary web link has to lead to one "
                    "picture or PDF file, not to a page or a folder with some."
                ))
            name += ending
        return [Entry(name, "", size)]

    def _status(self, exc):
        import httpx

        if isinstance(exc, httpx.HTTPStatusError):
            return exc.response.status_code
        return 0 if isinstance(exc, httpx.TransportError) else None

    def _read(self, client, path):
        with client.stream("GET", self.bucket) as answer:
            answer.raise_for_status()
            yield from answer.iter_bytes(_CHUNK)


_KINDS = {store.kind: store for store in (_S3, _GoogleCloud, _Azure, _Web)}
# Finding out who is signed in takes a while, so a store is kept for the next time.
_STORES: dict[tuple, Store] = {}
_lock = threading.Lock()


def store(address: Address, settings: Settings) -> Store:
    key = (address.kind, address.bucket, *(getattr(settings, name) for name in CLOUD_KEYS))
    with _lock:
        if key not in _STORES:
            _STORES[key] = _KINDS[address.kind](address.bucket, settings)
        return _STORES[key]
