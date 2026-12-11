import time
import pytest
from fastapi.testclient import TestClient
import backend.main as m

CV = "Développeur Python FastAPI Docker, projet ETK Portal en React et PostgreSQL. " * 2
JOB = "Stage PFE full stack : API REST FastAPI, React, PostgreSQL, Docker, Git et CI/CD. " * 2
LONG = "J'ai conçu une API REST avec FastAPI et PostgreSQL pour ETK Portal, en équipe de quatre. " * 2


def fake_run(system, human, schema, temp, **vars):
    """Remplace l'appel au LLM par des réponses fixes (tests rapides et gratuits)."""
    if schema is m.Profile:
        return m.Profile(title="Dev", technical_skills=["Python", "FastAPI"], soft_skills=["Équipe"])
    if schema is m.Gap:
        return m.Gap(matched=["Python"], missing=["Docker"], strengths=["API"], summary="Bonne adéquation.")
    if schema is m.QuestionSet:
        return m.QuestionSet(questions=[m.Question(text=f"Question {i}", type="technique", skill="Python")
                                        for i in range(1, 4)])
    if schema is m.Evaluation:
        c = m.Criterion(score=4, justification="Correct.", suggestion="Ajoutez un chiffre.")
        return m.Evaluation(relevance=c, accuracy=c, structure=c, examples=c, communication=c,
                            better_answer="Réponse modèle.")
    if schema is m.ReportText:
        return m.ReportText(summary="Bon entretien.", strengths=["a"], improvements=["b"], action_plan=["c"])
    raise AssertionError(f"schéma inattendu : {schema}")


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(m, "run", fake_run)
    m.SESSIONS.clear()
    return TestClient(m.app)


def start(client):
    r = client.post("/api/session", data={"cv_text": CV, "job_text": JOB, "n_questions": 3})
    assert r.status_code == 200, r.text
    return r.json()


def wait_eval(client, sid, n):
    for _ in range(50):
        d = client.get(f"/api/eval/{sid}/{n}").json()
        if d["ready"]:
            return d
        time.sleep(0.1)
    pytest.fail("évaluation non terminée")


def test_health_and_index(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert "Cap Entretien" in client.get("/").text


def test_rejects_short_inputs(client):
    assert client.post("/api/session", data={"cv_text": "court", "job_text": JOB}).status_code == 400
    assert client.post("/api/session", data={"cv_text": CV, "job_text": "court"}).status_code == 400


def test_session_creation(client):
    d = start(client)
    assert d["question"]["index"] == 1 and d["question"]["total"] == 3
    assert d["gap"]["missing"] == ["Docker"]


def test_unknown_session_and_empty_answer(client):
    assert client.post("/api/answer", json={"session_id": "x", "answer": "abc def"}).status_code == 404
    sid = start(client)["session_id"]
    assert client.post("/api/answer", json={"session_id": sid, "answer": " "}).status_code == 400


def test_short_answer_triggers_follow_up(client):
    sid = start(client)["session_id"]
    d = client.post("/api/answer", json={"session_id": sid, "answer": "oui bien sûr"}).json()
    assert d["done"] is False and d["question"]["follow_up"] is True and d["question"]["index"] == 1


def test_full_interview_and_report(client):
    sid = start(client)["session_id"]
    for i in range(3):
        d = client.post("/api/answer", json={"session_id": sid, "answer": LONG}).json()
        assert d["done"] is (i == 2)
        assert wait_eval(client, sid, d["index"])["evaluation"]["relevance"]["score"] == 4
    rep = client.get(f"/api/report/{sid}").json()
    assert rep["overall"] == 80 and len(rep["log"]) == 3
