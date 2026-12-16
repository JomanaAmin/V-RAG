"""Fast tests for rag_orchestrator.py and medical_retriever.py.

Everything is stubbed: no LLM calls, and BGE-M3 is never loaded.
Run: pytest -q test_rag_orchestrator.py
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

import rag_orchestrator
from medical_retriever import MedicalRetriever
from personal_retriever import RetrievalPlan
from rag_orchestrator import ABSTENTION_AR, DualSourceRAG, build_messages

ASK = "2026-12-13T12:00:00"
CHUNKS = [{"chunk_id": "c1", "source_id": "s1", "title": "Donepezil", "url": "https://x/1",
           "text": "plain 1", "contextualized_text": "ctx 1"},
          {"chunk_id": "c2", "source_id": "s2", "title": "Aspirin", "url": "https://x/2", "text": "plain 2"},
          {"chunk_id": "c3", "source_id": "s3", "title": "Sleep", "url": "https://x/3", "text": "plain 3"}]


def make_plan(**kw) -> RetrievalPlan:
    base = dict(route="personal_only", personal_blocks=[], static_fields=[], person_query=None,
                date_filter=None, category_filter=None, status_filter=None, medical_search_query=None)
    return RetrievalPlan(**{**base, **kw})


class FakeRouter:
    def __init__(self, plan):
        self._plan, self.calls = plan, []

    def plan(self, query_ar, ask_time):
        self.calls.append((query_ar, ask_time))
        return self._plan


class FakeMedical:
    def __init__(self):
        self.calls = []

    def retrieve(self, query, top_k=5):
        self.calls.append((query, top_k))
        return [{"chunk_id": "c1", "source_id": "s1", "title": "Donepezil", "url": "https://x/1",
                 "score": 0.9, "text": "Donepezil may cause nausea."}]


class FakeClient:
    """Mimics client.chat.completions.create and records the request."""

    def __init__(self, reply="تمام يا حاج"):
        self.reply, self.requests = reply, []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.requests.append(kw)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=self.reply))])


def write_patient(directory, pid, allergy):
    patient = {"patient_id": pid,
               "medical_profile": {"allergies": [allergy], "medications": [{"name": "Donepezil (Aricept)"}]},
               "people": [], "daily_logs_and_events": []}
    (directory / f"{pid}.json").write_text(json.dumps(patient), encoding="utf-8")


@pytest.fixture
def patients_dir(tmp_path):
    write_patient(tmp_path, "P001", "Penicillin")
    write_patient(tmp_path, "P002", "Aspirin")
    return tmp_path


def build(plan, patients_dir, client=None):
    router, medical = FakeRouter(plan), FakeMedical()
    return DualSourceRAG(router, medical, patients_dir, client=client), router, medical


# ------------------------------------------------------------------ the 4 routes
def test_personal_only_uses_personal_and_skips_medical(patients_dir):
    plan = make_plan(route="personal_only", personal_blocks=["medical_profile"], static_fields=["allergies"])
    rag, router, medical = build(plan, patients_dir)
    out = rag.retrieve("P001", "عندي حساسية من إيه؟", ASK)
    assert router.calls == [("عندي حساسية من إيه؟", ASK)]
    assert out["personal_record_ids"] == ["medical_profile|allergies"]
    assert out["personal_records"][0]["value"] == ["Penicillin"]
    assert out["medical_chunks"] == [] and medical.calls == []
    assert out["plan"] is plan


def test_medical_only_uses_search_query_and_skips_personal(patients_dir):
    plan = make_plan(route="medical_only", personal_blocks=["medical_profile"],
                     medical_search_query="donepezil side effects")
    rag, _, medical = build(plan, patients_dir)
    out = rag.retrieve("P001", "أعراض الدوا إيه؟", ASK, top_k=3)
    assert medical.calls == [("donepezil side effects", 3)]
    assert out["personal_records"] == [] and out["personal_record_ids"] == []
    assert out["medical_chunks"][0]["chunk_id"] == "c1"


def test_medical_only_falls_back_to_arabic_query(patients_dir):
    rag, _, medical = build(make_plan(route="medical_only", medical_search_query=None), patients_dir)
    rag.retrieve("P001", "إيه أعراض الزهايمر؟", ASK)
    assert medical.calls == [("إيه أعراض الزهايمر؟", 5)]


def test_medical_only_never_reads_a_patient_file(tmp_path):
    rag, _, _ = build(make_plan(route="medical_only", medical_search_query="x"), tmp_path)  # empty dir
    assert rag.retrieve("P001", "q", ASK)["medical_chunks"]


def test_hybrid_calls_both_and_combines(patients_dir):
    plan = make_plan(route="hybrid", personal_blocks=["medical_profile"], static_fields=["medications"],
                     medical_search_query="aspirin with donepezil")
    rag, _, medical = build(plan, patients_dir)
    out = rag.retrieve("P001", "ينفع آخد أسبرين؟", ASK, top_k=2)
    assert out["personal_record_ids"] == ["medical_profile|medications"]
    assert medical.calls == [("aspirin with donepezil", 2)]
    assert out["medical_chunks"][0]["chunk_id"] == "c1"


def test_unanswerable_calls_neither_retriever(tmp_path):
    rag, router, medical = build(make_plan(route="unanswerable"), tmp_path)  # no patient files either
    out = rag.retrieve("P001", "رصيدي كام؟", ASK)
    assert out["personal_records"] == [] and out["personal_record_ids"] == [] and out["medical_chunks"] == []
    assert medical.calls == [] and len(router.calls) == 1


def test_result_has_the_four_documented_keys(patients_dir):
    out = build(make_plan(route="unanswerable"), patients_dir)[0].retrieve("P001", "q", ASK)
    assert set(out) == {"plan", "personal_records", "personal_record_ids", "medical_chunks"}


def test_patient_isolation(patients_dir):
    plan = make_plan(route="personal_only", personal_blocks=["medical_profile"], static_fields=["allergies"])
    assert build(plan, patients_dir)[0].retrieve("P002", "q", ASK)["personal_records"][0]["value"] == ["Aspirin"]
    with pytest.raises(ValueError):
        build(plan, patients_dir)[0].retrieve("../P001", "q", ASK)


# ------------------------------------------------------------------ answer generation
def test_unanswerable_answer_abstains_without_calling_the_llm(tmp_path):
    client = FakeClient()
    rag, _, _ = build(make_plan(route="unanswerable"), tmp_path, client)
    out = rag.answer("P001", "رصيدي كام؟", ASK)
    assert out["answer"] == ABSTENTION_AR and out["abstained"] is True and client.requests == []


def test_empty_retrieval_abstains_instead_of_letting_the_llm_guess(patients_dir):
    plan = make_plan(route="personal_only", personal_blocks=["people"], person_query="مصطفى")
    client = FakeClient()
    out = build(plan, patients_dir, client)[0].answer("P001", "مصطفى فين؟", ASK)
    assert out["abstained"] is True and client.requests == []


def test_hybrid_answer_sends_both_contexts_and_grounding_rules(patients_dir):
    plan = make_plan(route="hybrid", personal_blocks=["medical_profile"], static_fields=["medications"],
                     medical_search_query="donepezil")
    client = FakeClient("الدوا ده ممكن يعمل غثيان [c1]")
    rag, _, _ = build(plan, patients_dir, client)
    out = rag.answer("P001", "الدوا بتاعي بيعمل إيه؟", ASK)
    assert out["answer"] == "الدوا ده ممكن يعمل غثيان [c1]" and out["abstained"] is False
    assert out["personal_record_ids"] == ["medical_profile|medications"]
    request = client.requests[0]
    system, user = request["messages"][0]["content"], request["messages"][1]["content"]
    assert "Egyptian Arabic" in system and "ONLY" in system and "[chunk_id]" in system and "Never invent" in system
    assert "[medical_profile|medications]" in user and "Donepezil (Aricept)" in user
    assert "[c1]" in user and "Donepezil may cause nausea." in user and "الدوا بتاعي بيعمل إيه؟" in user
    assert request["temperature"] == 0.0


def test_personal_only_prompt_has_no_medical_section():
    records = [{"record_id": "people|X", "block": "people", "field": None, "value": {"name": "X"}}]
    user = build_messages("فين X؟", ASK, records, [])[1]["content"]
    assert "Patient records:" in user and "Medical excerpts:" not in user


def test_answer_without_client_is_a_clear_error(patients_dir):
    plan = make_plan(route="personal_only", personal_blocks=["medical_profile"])
    with pytest.raises(RuntimeError, match="client"):
        build(plan, patients_dir)[0].answer("P001", "q", ASK)


def test_empty_llm_reply_is_an_error(patients_dir):
    plan = make_plan(route="personal_only", personal_blocks=["medical_profile"])
    with pytest.raises(RuntimeError, match="empty"):
        build(plan, patients_dir, FakeClient("  "))[0].answer("P001", "q", ASK)


# ------------------------------------------------------------------ CLI
def test_cli_retrieve_only_prints_json_and_skips_generation(patients_dir, monkeypatch, capsys):
    plan = make_plan(route="hybrid", personal_blocks=["medical_profile"], static_fields=["allergies"],
                     medical_search_query="x")
    monkeypatch.setattr(rag_orchestrator, "make_client", lambda base_url: FakeClient())
    monkeypatch.setattr(rag_orchestrator, "QueryRouter", lambda *a, **k: FakeRouter(plan))
    monkeypatch.setattr(rag_orchestrator, "MedicalRetriever", lambda *a, **k: FakeMedical())
    assert rag_orchestrator.main(["--patient", "P001", "--query", "سؤال", "--ask-time", ASK, "--retrieve-only",
                                  "--patients-dir", str(patients_dir)]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["plan"]["route"] == "hybrid" and "answer" not in printed
    assert printed["personal_record_ids"] == ["medical_profile|allergies"]


# ------------------------------------------------------------------ MedicalRetriever (stub embedder)
class StubEmbedder:
    def __init__(self, vector, dim=3):
        self.vector, self.dim, self.seen = np.asarray(vector, dtype="float32"), dim, []

    def get_sentence_embedding_dimension(self):
        return self.dim

    def encode(self, texts, normalize_embeddings, convert_to_numpy):
        assert normalize_embeddings and convert_to_numpy
        self.seen.append(texts)
        return np.stack([self.vector for _ in texts])


@pytest.fixture
def assets(tmp_path):
    (tmp_path / "chunks.jsonl").write_text("\n".join(json.dumps(c) for c in CHUNKS) + "\n\n", encoding="utf-8")
    (tmp_path / "chunk_ids.json").write_text(json.dumps(["c1", "c2", "c3"]), encoding="utf-8")
    np.save(tmp_path / "embeddings.npy", np.array([[1, 0, 0], [0, 1, 0], [0.8, 0.6, 0]], dtype="float32"))
    return tmp_path


def retriever(assets, embedder=None, **kw):
    return MedicalRetriever(assets / "chunks.jsonl", assets / "embeddings.npy", assets / "chunk_ids.json",
                            embedder=embedder, **kw)


def test_retrieve_ranks_by_cosine_and_returns_the_documented_fields(assets):
    embedder = StubEmbedder([1, 0, 0])
    results = retriever(assets, embedder).retrieve("  donepezil  ", top_k=2)
    assert [r["chunk_id"] for r in results] == ["c1", "c3"]
    assert results[0]["score"] == pytest.approx(1.0) and isinstance(results[0]["score"], float)
    assert results[1]["score"] == pytest.approx(0.8)
    assert set(results[0]) == {"chunk_id", "source_id", "title", "url", "score", "text"}
    assert results[0]["text"] == "ctx 1"  # contextualized_text wins
    assert retriever(assets, embedder).retrieve("q", 3)[2]["text"] == "plain 2"  # falls back to text
    assert embedder.seen[0] == ["donepezil"]


def test_top_k_larger_than_index_and_bad_arguments(assets):
    r = retriever(assets, StubEmbedder([0, 1, 0]))
    assert [x["chunk_id"] for x in r.retrieve("q", top_k=50)] == ["c2", "c3", "c1"]
    with pytest.raises(ValueError):
        r.retrieve("   ")
    with pytest.raises(ValueError):
        r.retrieve("q", top_k=0)


def test_embeddings_are_memory_mapped(assets):
    assert isinstance(retriever(assets).vectors, np.memmap)


def test_validation_errors(assets):
    with pytest.raises(ValueError, match="dimension"):
        retriever(assets, StubEmbedder([1, 0], dim=2))
    (assets / "chunk_ids.json").write_text(json.dumps(["c1", "c2"]), encoding="utf-8")
    with pytest.raises(ValueError, match="rows"):
        retriever(assets)
    (assets / "chunk_ids.json").write_text(json.dumps(["c1", "c2", "nope"]), encoding="utf-8")
    with pytest.raises(ValueError, match="missing from chunks.jsonl"):
        retriever(assets)
    np.save(assets / "embeddings.npy", np.zeros(3, dtype="float32"))
    with pytest.raises(ValueError, match="two-dimensional"):
        retriever(assets)
    (assets / "chunks.jsonl").unlink()
    with pytest.raises(FileNotFoundError):
        retriever(assets)
