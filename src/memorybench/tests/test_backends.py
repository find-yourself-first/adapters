import hashlib
import json
from copy import deepcopy

import pytest

from memorybench import backends
from memorybench.replay import Replay, validate_backends

DIALOG = [
    {"role": "user", "content": "oranges"},
    {"role": "assistant", "content": "lemons"},
]
CORPUS = {
    "session_1": [{"speaker": "A", "text": "pears", "dia_id": "D1:2"}],
    "session_1_date_time": "June",
}


@pytest.fixture
def config(tmp_path):
    path = tmp_path / "backends.json"
    path.write_text(
        json.dumps(
            {
                "embedding": {
                    "base_url": "http://localhost:12377/v1",
                    "model": "local-embedding",
                },
                "mem0": {"base_url": "http://localhost:8888", "model": "local-llm"},
            }
        )
    )
    return path


def test_dialog_retrieval():
    row = {"test_idx": 2, "dialog_bm25_dialog": DIALOG}
    replay = Replay([row], CORPUS)
    prompt, meta = replay.prompt("oranges", "en", "bm25-dialog", None)
    assert meta["retrieved"] == ["conv_2"]
    assert "user: oranges\nassistant: lemons" in prompt
    assert replay.prompt("lemons", "en", "bm25-dialog", None)[1]["retrieved"] == []
    session, meta = replay.prompt("pears", "en", "bm25-dialog", None)
    assert meta["retrieved"] == ["June"]
    assert "Coversation [June]:\nSpeaker Asays : pears\n" in session


@pytest.mark.parametrize("arm", ["embedder-message", "embedder-dialog", "mem0"])
def test_config_required(arm):
    with pytest.raises(ValueError, match="backend-config"):
        validate_backends([arm])


def test_backend_config_requires_json_object(config):
    config.write_text("[]")
    with pytest.raises(TypeError, match="JSON object"):
        validate_backends(["mem0"], config)


def test_mem0_ingestion_requires_list(monkeypatch, config):
    monkeypatch.setattr(backends, "_post", lambda *_: {"results": "pending"})
    replay = Replay([{"test_idx": 1, "dialog": DIALOG}], {}, backend_config=config)
    with pytest.raises(TypeError, match="Mem0 ingestion"):
        replay.prompt("fruit", "en", "mem0", None)


@pytest.mark.parametrize(
    "arm,key,top",
    [
        ("embedder-message", "dialog_embedder", "conv_2_1"),
        ("embedder-dialog", "dialog_embedder_dialog", "conv_2"),
    ],
)
def test_exact_search(monkeypatch, config, arm, key, top):
    inputs = []

    def post(url, path, data):
        assert url == "http://localhost:12377/v1" and path == "/embeddings"
        assert data["model"] == "local-embedding"
        (text,) = data["input"]
        inputs.append(text)
        x = 0 if text == "fruit" or "lemons" in text else 1 if "oranges" in text else 2
        return {"data": [{"embedding": [x, 1]}]}

    monkeypatch.setattr(backends, "_post", post)
    replay = Replay([{"test_idx": 2, key: DIALOG}], CORPUS, backend_config=config)
    prompt, meta = replay.prompt("fruit", "en", arm, None)
    assert meta["retrieved"][0] == top
    assert meta["backend_model"] == "local-embedding"
    assert "lemons" in prompt
    if arm.endswith("-dialog"):
        assert inputs[0] == "oranges"
    count = len(inputs)
    assert replay.prompt("fruit", "en", arm, None) == (prompt, meta)
    assert len(inputs) == count + 1


def test_bad_embedding(monkeypatch, config):
    monkeypatch.setattr(
        backends, "_post", lambda *_: {"data": [{"embedding": [float("nan")]}]}
    )
    with pytest.raises(ValueError, match="Invalid embedding"):
        Replay([{"test_idx": 1, "dialog": DIALOG}], {}, backend_config=config).prompt(
            "fruit", "en", "embedder-message", None
        )


def test_mem0_namespace_and_read_only_queries(monkeypatch, config):
    requests = []

    def post(url, path, payload):
        requests.append((path, payload))
        if path == "/memories":
            return {"results": []}
        assert path == "/search" and payload["top_k"] == 5
        return {"results": [{"id": str(i), "memory": f"apple {i}"} for i in range(8)]}

    monkeypatch.setattr(backends, "_post", post)
    row = {"test_idx": 2, "dialog_mem0": DIALOG}
    corpus = {**CORPUS, "speaker_a": "B"}
    replay = Replay([row], corpus, backend_config=config)
    prompt, meta = replay.prompt("fruit", "en", "mem0", None)
    assert meta["retrieved"] == ["0", "1", "2", "3", "4"]
    assert prompt.startswith("User Memories:\n- apple 0")
    assert "apple 5" not in prompt
    assert replay.prompt("水果", "zh", "mem0", None)[0].startswith("用户记忆：")
    assert [p for p, _ in requests] == ["/memories", "/memories", "/search", "/search"]
    assert requests[0][1]["messages"] == DIALOG
    assert requests[1][1]["metadata"]["turn_date"] == "June Turn 2"
    assert requests[1][1]["messages"][0]["role"] == "assistant"
    assert all(r["user_id"] == meta["namespace"] for _, r in requests)
    fresh = Replay([row], corpus, backend_config=config)
    assert (
        fresh.prompt("fruit", "en", "mem0", None)[1]["namespace"] != meta["namespace"]
    )
    with pytest.raises(ValueError, match="DialSim"):
        Replay([], CORPUS, backend_config=config).prompt("fruit", "en", "mem0", None)


def test_frozen_custom_backend():
    snapshots = []

    class Custom:
        model = "test"

        def __init__(self, rows, corpus):
            snapshots.append([r["test_idx"] for r in rows])

        def retrieve(self, question, k):
            return [("id", "result")]

    train = [{"test_idx": i} for i in range(10)]
    for limit in (0, 3, 5):
        replay = Replay(train, {}, train_limit=limit, factories={"custom": Custom})
        _, meta = replay.prompt("q", "en", "custom", None)
        assert meta["snapshot_id"] == hashlib.sha256(b"result").hexdigest()
        replay.prompt("another", "en", "custom", None)
    assert snapshots == [[], [7, 3, 2], [7, 3, 2, 8, 5]]
    with pytest.raises(ValueError, match="cannot replace"):
        validate_backends(["bm25"], factories={"bm25": Custom})


@pytest.mark.parametrize("custom_first", [True, False])
def test_custom_mutation_isolated_across_arms_and_checkpoints(custom_first):
    class MutatingBackend:
        model = "mutator"

        def __init__(self, rows, corpus):
            rows[0]["dialog_bm25"][0]["content"] = "changed"
            corpus["session_1"][0]["text"] = "changed"
            rows.clear()

        def retrieve(self, question, k):
            return []

    original = [{"test_idx": i, "dialog_bm25": deepcopy(DIALOG)} for i in range(2)]
    train = deepcopy(original)
    corpus = deepcopy(CORPUS)
    arms = ["custom", "bm25", "none"] if custom_first else ["none", "bm25", "custom"]
    for limit in (1, 2):
        replay = Replay(
            train, corpus, train_limit=limit, factories={"custom": MutatingBackend}
        )
        clean = Replay(original, CORPUS, train_limit=limit)
        for arm in arms:
            result = replay.prompt("oranges", "en", arm, None)
            if arm != "custom":
                assert result == clean.prompt("oranges", "en", arm, None)
        assert len(replay.train) == limit
    assert train == original
    assert corpus == CORPUS


def test_separate_endpoint_credentials(tmp_path, monkeypatch):
    from io import BytesIO

    requests = []

    class FakeEndpoint:
        def open(self, request, timeout):
            requests.append((request.full_url, request.headers))
            return BytesIO(b'{"results": []}')

    monkeypatch.setattr(backends, "build_opener", lambda handler: FakeEndpoint())
    monkeypatch.setenv("MEMORYBENCH_MEM0_API_KEY", "mem-key")
    monkeypatch.setenv("MEMORYBENCH_EMBEDDING_API_KEY", "embed-key")
    for path in ("/embeddings", "/search"):
        backends._post("https://example.com", path, {})
    assert requests[0][1]["Authorization"] == "Bearer embed-key"
    assert "X-api-key" not in requests[0][1]
    assert requests[1][1]["X-api-key"] == "mem-key"
    assert "Authorization" not in requests[1][1]
    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps({"mem0": {"model": "v1", "base_url": "https://user@example.com"}})
    )
    with pytest.raises(ValueError, match="credentials"):
        validate_backends(["mem0"], settings)


def test_concurrent_writers_have_isolated_scratch_directories():
    from concurrent.futures import ThreadPoolExecutor

    def build(i):
        backend = backends.BM25([[backends.Document(str(i), "fruit", "fruit")]], False)
        return backend.index.indexname, backend.retrieve("fruit", 5)

    with ThreadPoolExecutor(4) as pool:
        outputs = list(pool.map(build, range(8)))
    assert len({name for name, _ in outputs}) == 8
    assert all(hits == [(str(i), "fruit")] for i, (_, hits) in enumerate(outputs))
