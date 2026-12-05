import io
import zipfile

from utils.git_miner import FIX_PATTERN, is_valid_github_url
from tests.conftest import SAMPLE_CODE


def test_health(client):
    assert client.get("/api/health").json["status"] == "ok"


def test_index_page(client):
    assert client.get("/").status_code == 200


def test_predict_code(client):
    r = client.post("/api/predict", json={"code": SAMPLE_CODE})
    assert r.status_code == 200 and r.json["summary"]["analyzed"] == 1


def test_predict_invalid_code_returns_400(client):
    assert client.post("/api/predict", json={"code": "def x(:"}).status_code == 400


def test_predict_requires_payload(client):
    assert client.post("/api/predict", json={}).status_code == 400


def test_predict_from_metrics(client):
    m = client.post("/api/predict", json={"code": SAMPLE_CODE}).json["results"][0]["metrics"]
    r = client.post("/api/predict", json={"metrics": m})
    assert r.status_code == 200 and "probability" in r.json


def test_upload_python_files_sorted_by_risk(client):
    big = "\n".join(f"def f{i}(x):\n" + "".join(f"    if x=={j}:\n        x+=1\n" for j in range(20)) + "    return x\n"
                    for i in range(30))
    data = {"files": [(io.BytesIO(SAMPLE_CODE.encode()), "small.py"), (io.BytesIO(big.encode()), "big.py")]}
    r = client.post("/api/upload", data=data, content_type="multipart/form-data")
    probs = [x["probability"] for x in r.json["results"]]
    assert r.status_code == 200 and probs == sorted(probs, reverse=True)


def test_upload_zip_ignores_path_traversal(client):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("pkg/ok.py", SAMPLE_CODE)
        z.writestr("../evil.py", SAMPLE_CODE)
    buf.seek(0)
    r = client.post("/api/upload", data={"files": (buf, "p.zip")}, content_type="multipart/form-data")
    assert [x["file"] for x in r.json["results"]] == ["pkg/ok.py"]


def test_upload_rejects_unsupported_files(client):
    r = client.post("/api/upload", data={"files": (io.BytesIO(b"hi"), "a.txt")}, content_type="multipart/form-data")
    assert r.status_code == 400


def test_analyze_repo_rejects_non_git_path(client, tmp_path):
    assert client.post("/api/analyze-repo", json={"path": str(tmp_path)}).status_code == 400


def test_github_url_validation_and_fix_pattern():
    assert is_valid_github_url("https://github.com/pallets/flask")
    assert not is_valid_github_url("https://evil.com/x/y") and not is_valid_github_url("file:///etc")
    assert FIX_PATTERN.search("Fix crash on empty input") and not FIX_PATTERN.search("Add feature")
