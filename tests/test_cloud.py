"""Scans from the cloud, and finished files to it. Amazon's is a stand-in on this computer
(moto). Its library is the real one."""

import json
import time

import boto3
import pytest
from fastapi.testclient import TestClient
from moto.server import ThreadedMotoServer
from test_pipeline import MockProvider

from cursbreaker import cloud, jobs, results, server
from cursbreaker.cloud import CloudTrouble, parse
from cursbreaker.config import Settings, config_path

client = TestClient(server.app)


@pytest.fixture(scope="module")
def amazon():
    there = ThreadedMotoServer(ip_address="127.0.0.1", port=0, verbose=False)
    there.start()
    host, port = there.get_host_and_port()
    yield f"http://{host}:{port}"
    there.stop()


@pytest.fixture
def bucket(amazon):
    s3 = boto3.client("s3", endpoint_url=amazon, region_name="us-east-1",
                      aws_access_key_id="k", aws_secret_access_key="hush-hush")
    s3.create_bucket(Bucket="letters")
    yield s3
    for item in s3.list_objects_v2(Bucket="letters").get("Contents", ()):
        s3.delete_object(Bucket="letters", Key=item["Key"])
    s3.delete_bucket(Bucket="letters")


@pytest.fixture
def settings(amazon):
    keys = {"s3_endpoint": amazon, "s3_key_id": "k", "s3_secret": "hush-hush"}
    client.post("/api/settings", json=keys)
    return Settings(**keys)


def _content(s3, key):
    return s3.get_object(Bucket="letters", Key=key)["Body"].read()


def _names(s3):
    return [item["Key"] for item in s3.list_objects_v2(Bucket="letters").get("Contents", ())]


# --- addresses ------------------------------------------------------------- #
@pytest.mark.parametrize("text, kind, bucket, path", [
    ("s3://letters", "s3", "letters", ""),
    (' "s3://letters/Box 1/" ', "s3", "letters", "Box 1"),
    ("gs://my_letters/a/b", "gs", "my_letters", "a/b"),
    ("https://acme.blob.core.windows.net/scans/Box%201", "azure", "acme/scans", "Box 1"),
    ("https://letters.s3.us-west-2.amazonaws.com/Box%201/p.tif", "s3", "letters", "Box 1/p.tif"),
    ("https://storage.cloud.google.com/letters/p.tif", "gs", "letters", "p.tif"),
    ("https://example.org/p.jpg?size=full", "web", "https://example.org/p.jpg?size=full", ""),
])
def test_addresses(text, kind, bucket, path):
    address = parse(text)
    assert (address.kind, address.bucket, address.path) == (kind, bucket, path)
    assert parse(str(address)) == address


@pytest.mark.parametrize("text", ["", "/home/ada/Scans", r"C:\\Scans", r"\\\\server\\scans", "~/Scans"])
def test_folders_of_this_computer_are_not_addresses(text):
    assert parse(text) is None


@pytest.mark.parametrize("text", [
    "ftp://example.org/x", "s3://", "s3:///x", "https://acme.blob.core.windows.net",
    "https://acme.blob.core.windows.net/scans?sv=1&sig=secret",
])
def test_addresses_that_cannot_work_are_refused_when_they_are_entered(text):
    answer = client.post("/api/settings", json={"scans_from": text})
    assert answer.status_code == 400
    assert client.get("/api/settings").json()["scans_from"] == ""


def test_nothing_can_be_saved_to_a_web_link():
    answer = client.post("/api/settings", json={"results_folder": "https://example.org/x"})
    assert answer.status_code == 400 and "only read" in answer.json()["detail"]


# --- keys -------------------------------------------------------------------- #
def test_keys_stay_in_the_settings_file(settings):
    shown = client.get("/api/settings")
    assert "hush-hush" not in shown.text and shown.json()["cloud_keys"]["s3_secret"] is True
    client.post("/api/settings", json={"s3_secret": ""})  # nothing typed isn't "remove it"
    client.post("/api/settings/recommended")
    assert "hush-hush" in config_path().read_text()
    client.post("/api/settings", json={"s3_secret": None})
    assert "hush-hush" not in config_path().read_text()


def test_only_the_whole_file_from_google_is_a_key():
    assert client.post("/api/settings", json={"gcs_key": "AIza"}).status_code == 400
    key = json.dumps({"client_email": "a@b", "private_key": "x"})
    assert client.post("/api/settings", json={"gcs_key": key}).json()["cloud_keys"]["gcs_key"]


class _Refused(Exception):
    pass


class _Doors(cloud.Store):
    """A cloud where one can choose who is let in."""

    kind = "s3"
    open_to: set = set()
    may_write: set = set()

    def _logins(self):
        return [lambda: "computer", lambda: "key" if self.settings.s3_secret else None, lambda: "nobody"]

    def _status(self, exc):
        return 403 if isinstance(exc, _Refused) else None

    def _list(self, client, prefix):
        if client not in self.open_to:
            raise _Refused
        yield client, 1

    def _write(self, client, source, path, content_type):
        if client not in self.may_write:
            raise _Refused
        self.wrote = client


def test_the_sign_in_of_the_computer_comes_first_then_the_key_then_nobody(tmp_path):
    def who(open_to, **settings):
        doors = _Doors("letters", Settings(**settings))
        doors.open_to = open_to
        return doors.files("")[0].name

    everyone = {"computer", "key", "nobody"}
    assert who(everyone, s3_secret="x") == "computer"
    assert who({"key", "nobody"}, s3_secret="x") == "key"
    assert who({"key", "nobody"}) == "nobody"
    with pytest.raises(CloudTrouble, match="Keys for cloud storage"):
        who(set())


def test_whoever_may_only_look_does_not_keep_the_key_from_saving(tmp_path):
    doors = _Doors("letters", Settings(s3_secret="x"))
    doors.open_to, doors.may_write = {"computer", "key"}, {"key", "nobody"}
    doors.files("")
    doors.upload(tmp_path / "a.txt", "a.txt")
    assert doors.wrote == "key"
    doors.may_write = {"nobody"}
    with pytest.raises(CloudTrouble) as refused:  # nobody is never asked to write
        doors.upload(tmp_path / "a.txt", "a.txt")
    assert refused.value.kind == "denied"


# --- scans ---------------------------------------------------------------------- #
def _wait(until):
    for _ in range(400):
        if until():
            return
        time.sleep(0.05)
    raise AssertionError("It took too long.")


def _fetched():
    _wait(lambda: not client.get("/api/fetching").json()["active"])
    return client.get("/api/fetching").json()


def test_scans_come_from_the_cloud(settings, bucket, png_path):
    for name in ("Box 1/b.png", "Box 1/a: 1.png", "Box 1/notes.docx", "Box 1/deeper/c.png", "Box 10/d.png"):
        bucket.put_object(Bucket="letters", Key=name, Body=png_path.read_bytes())
    bucket.put_object(Bucket="letters", Key="Box 1/", Body=b"")  # how the console makes a folder
    client.post("/api/settings", json={"scans_from": "s3://letters/Box 1/"})
    assert client.post("/api/cloud/check", json={"address": "s3://letters/Box 1"}).json() == {"scans": 2}
    assert client.post("/api/stage-from").json()["fetching"]["files"] == 2
    state = _fetched()
    assert (state["done"], state["skipped"], state["problem"]) == (2, 1, "")
    staged = client.get("/api/staged").json()["files"]
    assert [f["name"] for f in staged] == ["a_ 1.png", "b.png"]  # Windows allows no colon
    assert all(path.read_bytes() == png_path.read_bytes() for path in server.STAGED.values())

    # Again: only what isn't here yet.
    client.delete(f"/api/staged/{staged[0]['id']}")
    client.post("/api/stage-from")
    assert _fetched()["files"] == 1 and len(server.STAGED) == 2


def test_a_place_on_this_computer_works_like_a_folder_that_is_chosen(png_path):
    client.post("/api/settings", json={"scans_from": f'"{png_path.parent}"'})
    answer = client.post("/api/stage-from").json()
    assert answer["fetching"] is None and [f["name"] for f in answer["files"]] == ["sample.png"]


def test_trouble_with_the_cloud_is_put_into_words(settings, bucket):
    def why(address):
        return client.post("/api/cloud/check", json={"address": address}).json()["detail"]

    assert "nothing by the name of not-there" in why("s3://not-there/x")
    client.post("/api/settings", json={"scans_from": "s3://letters/empty"})
    assert "no scans" in client.post("/api/stage-from").json()["detail"]
    assert client.get("/api/fetching").json()["active"] is False
    client.post("/api/settings", json={"s3_endpoint": "http://127.0.0.1:9"})
    assert "can't be reached" in why("s3://letters/x")


def test_getting_scans_can_be_stopped(settings, bucket, png_path, monkeypatch):
    for n in range(5):
        bucket.put_object(Bucket="letters", Key=f"{n}.png", Body=png_path.read_bytes())
    download = cloud.Store.download

    def slowly(self, *args):
        time.sleep(0.2)
        download(self, *args)

    monkeypatch.setattr(cloud.Store, "download", slowly)
    client.post("/api/settings", json={"scans_from": "s3://letters"})
    client.post("/api/stage-from")
    assert client.post("/api/stage-from").status_code == 409  # once is enough
    _wait(lambda: server.STAGED)
    client.delete("/api/fetching")
    n = len(server.STAGED)
    time.sleep(0.5)
    assert 0 < len(server.STAGED) == n < 5


# --- finished files -------------------------------------------------------------------- #
def test_a_changed_file_in_the_cloud_is_never_overwritten(settings, bucket, tmp_path):
    settings.results_folder = "s3://letters/done"
    made = tmp_path / "letter.alto.xml"
    made.write_text("first")
    folder = results.new_folder(settings, "2026-12-23 50% of a letter")
    assert str(folder) == "s3://letters/done/2026-12-23 50  of a letter"
    known = results.put(made, folder, made.name, None, settings)
    assert str(results.new_folder(settings, "2026-12-23 50% of a letter")).endswith("(2)")
    made.write_text("second")
    known = results.put(made, folder, made.name, known, settings)
    bucket.put_object(Bucket="letters", Key=f"{folder.path}/letter.alto.xml", Body=b"with a note of mine")
    made.write_text("third")
    results.put(made, folder, made.name, known, settings)
    assert _content(bucket, f"{folder.path}/letter.alto.xml") == b"with a note of mine"
    assert _content(bucket, f"{folder.path}/letter (2).alto.xml") == b"third"


def test_a_batch_is_saved_to_the_cloud_or_kept_until_it_can_be(settings, bucket, amazon, png_path, monkeypatch):
    monkeypatch.setattr(jobs, "make_provider", lambda settings: MockProvider())
    client.post("/api/settings", json={
        "api_key": "AIza-test", "results_folder": "s3://letters/done", "s3_endpoint": "http://127.0.0.1:9",
    })
    staged = client.post("/api/stage-path", json={"path": str(png_path)}).json()["files"]
    job = client.post("/api/process", json={"file_ids": [staged[0]["id"]]}).json()["job_id"]
    state = lambda: client.get(f"/api/jobs/{job}").json()  # noqa: E731
    _wait(lambda: state()["status"] == "done")
    assert "can't be reached" in state()["folder_problem"] and state()["results"][0]["unsaved"]
    began = time.time()
    jobs.tidy_up()  # doesn't wait for the cloud, and loses nothing
    assert time.time() - began < 1 and job in jobs.JOBS

    client.post("/api/settings", json={"s3_endpoint": amazon})
    now = client.post(f"/api/jobs/{job}/save").json()
    assert now["folder"].startswith("s3://letters/done/") and now["folder_in_cloud"]
    assert not now["folder_problem"] and not now["results"][0]["unsaved"]
    assert {name.rpartition(".")[2] for name in _names(bucket)} == {"txt", "html", "pdf", "hocr", "xml"}
    assert client.post(f"/api/jobs/{job}/open-folder").status_code == 400
    assert "hush-hush" not in (jobs.JOBS[job].folder / "job.json").read_text()
