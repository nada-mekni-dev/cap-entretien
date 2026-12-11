"""Cap Entretien - coach d'entretien virtuel (FastAPI + LangChain)."""
import os
import tempfile
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Optional, Literal

import pymupdf as fitz  # PyMuPDF
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()
ROOT = Path(__file__).resolve().parent.parent
app = FastAPI(title="Cap Entretien")
EXECUTOR = ThreadPoolExecutor(max_workers=1)  # évaluations en arrière-plan
SESSIONS: dict = {}  # en mémoire ; remplacer par SQLite pour la persistance

CRITERIA = {
    "relevance": "Pertinence",
    "accuracy": "Exactitude technique",
    "structure": "Structure",
    "examples": "Exemples concrets",
    "communication": "Communication",
}

# ----------------------------------------------------------------- Schémas
class Profile(BaseModel):
    title: str = ""
    level: str = ""
    technical_skills: List[str] = []
    soft_skills: List[str] = []
    experiences: List[str] = []
    education: List[str] = []

class Gap(BaseModel):
    matched: List[str] = []
    missing: List[str] = []
    strengths: List[str] = []
    summary: str = ""

class Question(BaseModel):
    text: str
    type: Literal["technique", "comportementale", "lacune", "motivation"]
    skill: str = ""
    difficulty: int = Field(default=2, ge=1, le=3)

class QuestionSet(BaseModel):
    questions: List[Question]

class Criterion(BaseModel):
    score: int = Field(ge=1, le=5)
    justification: str
    suggestion: str

class Evaluation(BaseModel):
    relevance: Criterion
    accuracy: Criterion
    structure: Criterion
    examples: Criterion
    communication: Criterion
    strengths: List[str] = []
    better_answer: str
    follow_up: Optional[str] = None

class ReportText(BaseModel):
    summary: str
    strengths: List[str]
    improvements: List[str]
    action_plan: List[str]

class AnswerIn(BaseModel):
    session_id: str
    answer: str

# --------------------------------------------------------------------- LLM
def get_llm(temperature: float = 0.2):
    model = os.getenv("LLM_MODEL", "llama3.1:8b")
    if os.getenv("LLM_PROVIDER", "ollama") == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=model, temperature=temperature,
                          base_url=os.getenv("OPENAI_BASE_URL") or None)
    from langchain_ollama import ChatOllama
    return ChatOllama(model=model, temperature=temperature,
                      base_url=os.getenv("OLLAMA_URL", "http://localhost:11434"),
                      keep_alive="30m")

def run(system: str, human: str, schema, temp: float, **vars):
    prompt = ChatPromptTemplate.from_messages([("system", system), ("human", human)])
    try:
        return (prompt | get_llm(temp).with_structured_output(schema)).invoke(vars)
    except Exception as e:
        raise HTTPException(502, f"Erreur du modèle de langage : {e}")

LANG = {"fr": "français", "en": "English", "ar": "arabe standard moderne (العربية الفصحى)"}

# ------------------------------------------------------------------ Prompts
P_EXTRACT = ("Tu es un expert en recrutement. Extrais de façon fidèle les informations du "
             "document ({kind}). N'invente rien. Réponds en {lang}.")
P_GAP = ("Compare le profil du candidat et celui du poste. Liste les compétences communes (matched), "
         "les compétences exigées mais absentes du CV (missing), les points forts réels du candidat "
         "et résume l'adéquation en 2 phrases. Réponds en {lang}.")
P_QUESTIONS = ("Tu es un recruteur {persona} menant un entretien de type « {mode} ». Génère exactement "
               "{n} questions en {lang}, ordonnées de l'accueil vers le plus difficile : mélange de "
               "questions techniques sur les compétences communes, comportementales (méthode STAR), "
               "au moins une question sur une compétence manquante (type lacune) et une sur la "
               "motivation. Les questions doivent citer le contexte du CV ou de l'offre. "
               "Une seule question à la fois, sans réponse.")
P_EVAL = ("""Tu es un évaluateur d'entretien rigoureux et bienveillant. Évalue la réponse du candidat
avec cette grille, score de 1 à 5 par critère :
- relevance (Pertinence) : répond-elle vraiment à la question ?
- accuracy (Exactitude technique) : faits corrects et précis ?
- structure : organisation claire, méthode STAR pour les questions comportementales.
- examples (Exemples concrets) : expérience vécue, chiffres, résultats.
- communication : concision, vocabulaire, assurance.
Barème : 1 = absent/faux, 2 = faible, 3 = acceptable, 4 = bon, 5 = excellent (rare).
Sois exigeant : une réponse vague ou courte ne dépasse pas 2-3. Pour chaque critère donne une
justification qui cite des éléments de la réponse et une suggestion concrète et actionnable.
Sois concis : justification et suggestion en 1 à 2 phrases chacune. Rédige aussi une meilleure
réponse modèle de 3 à 4 phrases adaptée au CV du candidat. Laisse follow_up à null. Réponds en {lang}.""")
P_REPORT = ("Tu es un coach de carrière. À partir des évaluations de l'entretien, rédige un bilan "
            "personnalisé : un résumé (3-4 phrases), 3 points forts, 3 axes d'amélioration prioritaires "
            "et un plan d'action de 4 étapes concrètes pour progresser. Réponds en {lang}.")

# ---------------------------------------------------------------- Utilitaires
def read_cv(file: Optional[UploadFile], text: str) -> str:
    if file and file.filename:
        data = file.file.read()
        if file.filename.lower().endswith(".pdf"):
            with fitz.open(stream=data, filetype="pdf") as doc:
                return "\n".join(p.get_text() for p in doc)
        return data.decode("utf-8", errors="ignore")
    return text

def public_q(s: dict) -> dict:
    return {**s["current"], "index": s["idx"] + 1, "total": len(s["questions"])}

# ----------------------------------------------------------------------- API
@app.post("/api/session")
def create_session(
    cv_file: Optional[UploadFile] = File(None),
    cv_text: str = Form(""),
    job_text: str = Form(...),
    language: str = Form("fr"),
    mode: str = Form("technique"),
    persona: str = Form("bienveillant"),
    n_questions: int = Form(6),
):
    cv = read_cv(cv_file, cv_text).strip()
    if len(cv) < 50 or len(job_text.strip()) < 50:
        raise HTTPException(400, "Le CV et l'offre doivent contenir au moins quelques lignes.")
    lang = LANG.get(language, "français")
    cv_p = run(P_EXTRACT, "{doc}", Profile, 0, kind="CV", lang=lang, doc=cv[:8000])
    job_p = run(P_EXTRACT, "{doc}", Profile, 0, kind="offre d'emploi", lang=lang, doc=job_text[:8000])
    gap = run(P_GAP, "CANDIDAT : {c}\n\nPOSTE : {j}", Gap, 0.1, lang=lang,
              c=cv_p.model_dump_json(), j=job_p.model_dump_json())
    qs = run(P_QUESTIONS, "CANDIDAT : {c}\nPOSTE : {j}\nÉCARTS : {g}", QuestionSet, 0.6,
             persona=persona, mode=mode, n=max(3, min(n_questions, 10)), lang=lang,
             c=cv_p.model_dump_json(), j=job_p.model_dump_json(), g=gap.model_dump_json())
    questions = [q.model_dump() for q in qs.questions]
    if not questions:
        raise HTTPException(502, "Aucune question générée, réessayez.")
    sid = uuid.uuid4().hex
    SESSIONS[sid] = dict(lang=lang, code=language, cv=cv_p, job=job_p, gap=gap, questions=questions, idx=0,
                         current=questions[0], followed=False, log=[])
    return {"session_id": sid, "cv": cv_p, "job": job_p, "gap": gap,
            "question": public_q(SESSIONS[sid])}

FOLLOW = {"fr": "Pouvez-vous développer avec un exemple concret tiré de votre expérience ?",
          "en": "Could you elaborate with a concrete example from your experience?",
          "ar": "هل يمكنك التوسّع في إجابتك بمثال ملموس من تجربتك؟"}

def evaluate(s: dict, q: dict, answer: str) -> Evaluation:
    return run(P_EVAL, "PROFIL CANDIDAT : {c}\nPOSTE : {j}\nQUESTION ({t}) : {q}\nRÉPONSE : {a}",
               Evaluation, 0.1, lang=s["lang"], c=s["cv"].model_dump_json(),
               j=s["job"].model_dump_json(), t=q["type"], q=q["text"], a=answer)

@app.post("/api/answer")
def answer(body: AnswerIn):
    s = SESSIONS.get(body.session_id)
    if not s:
        raise HTTPException(404, "Session introuvable.")
    if len(body.answer.strip()) < 3:
        raise HTTPException(400, "Réponse vide.")
    q = s["current"]
    n = len(s["log"])
    # L'évaluation part en arrière-plan : la question suivante s'affiche tout de suite.
    fut = EXECUTOR.submit(evaluate, s, q, body.answer)
    s["log"].append({"question": q, "answer": body.answer, "future": fut})
    if len(body.answer.split()) < 25 and not s["followed"]:  # relance rapide, sans appel LLM
        s["followed"] = True
        s["current"] = {"text": FOLLOW.get(s["code"], FOLLOW["fr"]), "type": q["type"],
                        "skill": q["skill"], "difficulty": q["difficulty"], "follow_up": True}
    else:
        s["followed"] = False
        s["idx"] += 1
        if s["idx"] >= len(s["questions"]):
            return {"index": n, "done": True, "question": None}
        s["current"] = s["questions"][s["idx"]]
    return {"index": n, "done": False, "question": public_q(s)}

@app.get("/api/eval/{sid}/{n}")
def get_eval(sid: str, n: int):
    s = SESSIONS.get(sid)
    if not s or n >= len(s["log"]):
        raise HTTPException(404, "Évaluation introuvable.")
    fut = s["log"][n]["future"]
    if not fut.done():
        return {"ready": False}
    return {"ready": True, "evaluation": fut.result()}

@app.get("/api/report/{sid}")
def report(sid: str):
    s = SESSIONS.get(sid)
    if not s or not s["log"]:
        raise HTTPException(404, "Aucune donnée pour cette session.")
    log = [{"question": e["question"], "answer": e["answer"],
            "evaluation": e["future"].result().model_dump()} for e in s["log"]]  # attend les évaluations en cours
    n = len(log)
    avg = {k: round(sum(e["evaluation"][k]["score"] for e in log) / n, 2) for k in CRITERIA}
    overall = round(sum(avg.values()) / len(avg) * 20)
    digest = "\n".join(
        f"Q: {e['question']['text']}\nScores: " + ", ".join(f"{k}={e['evaluation'][k]['score']}" for k in CRITERIA)
        + f"\nRéponse: {e['answer'][:400]}" for e in log)
    txt = run(P_REPORT, "MOYENNES : {a}\nÉCARTS CV/POSTE : {g}\nENTRETIEN :\n{d}", ReportText, 0.3,
              lang=s["lang"], a=avg, g=s["gap"].model_dump_json(), d=digest)
    return {"overall": overall, "averages": avg, "labels": CRITERIA, "text": txt,
            "gap": s["gap"], "log": log}

_whisper = None
@app.post("/api/transcribe")
async def transcribe(audio: UploadFile = File(...), language: str = Form("fr")):
    global _whisper
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        raise HTTPException(501, "faster-whisper n'est pas installé.")
    if _whisper is None:
        _whisper = WhisperModel(os.getenv("WHISPER_MODEL", "small"), compute_type="int8")
    with tempfile.NamedTemporaryFile(suffix=".webm", delete=False) as f:
        f.write(await audio.read())
        path = f.name
    try:
        segs, _ = _whisper.transcribe(path, language=language)
        return {"text": " ".join(x.text.strip() for x in segs)}
    finally:
        os.remove(path)

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/")
def index():
    return FileResponse(ROOT / "frontend" / "index.html")
