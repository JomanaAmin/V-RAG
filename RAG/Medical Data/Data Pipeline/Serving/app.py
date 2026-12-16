"""V-RAG dual-source FastAPI app: patient file + medical index → Egyptian Arabic answer.

Serves a simple Arabic web UI at ``/`` and a JSON API at ``/query``.
Uses the DualSourceRAG orchestrator so every question is routed, retrieved from
the right source(s), and answered with strict grounding rules.
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse
from openai import APIConnectionError, NotFoundError

from medical_retriever import MedicalRetriever
from personal_retriever import QueryRouter, make_client
from rag_orchestrator import DualSourceRAG

SERVING_DIR = Path(__file__).resolve().parent
PATIENTS_DIR = SERVING_DIR / "data" / "patients"
LLM_BASE_URL = os.getenv("RAG_LLM_BASE_URL", "http://127.0.0.1:1234/v1").rstrip("/")
LLM_MODEL = os.getenv("RAG_LLM_MODEL", "v-rag-qwen")

# ---------------------------------------------------------------------------
# Embedded Arabic web UI
# ---------------------------------------------------------------------------
HTML_PAGE = r"""<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>V-RAG | مساعد الذاكرة</title>
<style>
  *{box-sizing:border-box;margin:0;padding:0}
  body{font-family:'Segoe UI',Tahoma,sans-serif;background:#f0f2f5;color:#1a1a2e;line-height:1.6}
  .container{max-width:860px;margin:30px auto;padding:0 16px}
  h1{text-align:center;color:#16213e;margin-bottom:8px;font-size:28px}
  .subtitle{text-align:center;color:#7f8c8d;margin-bottom:24px;font-size:14px}
  .card{background:#fff;border-radius:14px;padding:24px;box-shadow:0 2px 12px rgba(0,0,0,0.06);margin-bottom:18px}
  label{display:block;font-weight:600;margin-bottom:6px;color:#444}
  select,textarea{width:100%;padding:12px 14px;border:1.5px solid #e0e0e0;border-radius:10px;font-size:16px;font-family:inherit;margin-bottom:14px;transition:border .2s}
  select:focus,textarea:focus{outline:none;border-color:#16213e}
  textarea{min-height:110px;resize:vertical}
  button{background:#16213e;color:#fff;border:none;padding:13px 0;border-radius:10px;font-size:17px;font-weight:600;cursor:pointer;width:100%;transition:background .2s}
  button:hover{background:#0f3460}
  button:disabled{background:#b0bec5;cursor:not-allowed}
  #loading{text-align:center;padding:28px;color:#78909c;display:none}
  .spinner{border:3px solid #eceff1;border-top:3px solid #16213e;border-radius:50%;width:32px;height:32px;animation:spin .8s linear infinite;margin:0 auto 12px}
  @keyframes spin{to{transform:rotate(360deg)}}
  #result{display:none}
  #error{display:none;background:#ffebee;border-right:4px solid #e53935;padding:16px;border-radius:10px;color:#b71c1c;margin-bottom:18px}
  .answer-box{background:#e8f5e9;border-right:4px solid #43a047;padding:18px;border-radius:10px;margin-bottom:16px;font-size:18px;line-height:1.9}
  .answer-box.abstained{background:#fff8e1;border-right-color:#ff8f00}
  .route-badge{display:inline-block;padding:3px 10px;border-radius:5px;font-size:12px;font-weight:600;margin-left:8px;vertical-align:middle}
  .route-badge.personal_only{background:#e3f2fd;color:#0d47a1}
  .route-badge.medical_only{background:#fce4ec;color:#b71c1c}
  .route-badge.hybrid{background:#ede7f6;color:#4527a0}
  .route-badge.unanswerable{background:#fff3e0;color:#e65100}
  .section-title{font-weight:700;color:#555;margin:14px 0 8px;font-size:15px}
  .source-item{background:#fafafa;padding:10px 14px;border-radius:8px;margin-bottom:6px;font-size:14px;border:1px solid #eee}
  .source-item .score{color:#999;font-size:12px}
  .source-item a{color:#1565c0;word-break:break-all}
  .record-tag{display:inline-block;background:#e8eaf6;color:#3949ab;padding:2px 8px;border-radius:4px;font-size:12px;margin:2px 4px 2px 0}
  footer{text-align:center;color:#b0bec5;font-size:12px;margin-top:30px;padding-bottom:20px}
</style>
</head>
<body>
<div class="container">
  <h1>&#x1F9E0; V-RAG | &#x645;&#x633;&#x627;&#x639;&#x62F; &#x627;&#x644;&#x630;&#x627;&#x643;&#x631;&#x629;</h1>
  <p class="subtitle">&#x627;&#x633;&#x623;&#x644; &#x628;&#x627;&#x644;&#x639;&#x627;&#x645;&#x64A;&#x629; &#x627;&#x644;&#x645;&#x635;&#x631;&#x64A;&#x629; &#x639;&#x646; &#x627;&#x644;&#x645;&#x631;&#x64A;&#x636; &#x648;&#x627;&#x644;&#x645;&#x635;&#x627;&#x62F;&#x631; &#x627;&#x644;&#x637;&#x628;&#x64A;&#x629;</p>

  <div class="card">
    <label for="patient-id">&#x627;&#x644;&#x645;&#x631;&#x64A;&#x636;</label>
    <select id="patient-id">{{PATIENT_OPTIONS}}</select>

    <label for="query">&#x633;&#x624;&#x627;&#x644;&#x643;</label>
    <textarea id="query" placeholder="&#x627;&#x633;&#x623;&#x644; &#x633;&#x624;&#x627;&#x644;&#x643; &#x647;&#x646;&#x627; &#x628;&#x627;&#x644;&#x639;&#x627;&#x645;&#x64A;&#x629; &#x627;&#x644;&#x645;&#x635;&#x631;&#x64A;&#x629;..."></textarea>

    <button id="submit-btn" onclick="askQuestion()">&#x627;&#x633;&#x623;&#x644;</button>
  </div>

  <div id="loading">
    <div class="spinner"></div>
    <div>&#x628;&#x64A;&#x62A;&#x645; &#x627;&#x644;&#x628;&#x62D;&#x62B; &#x641;&#x64A; &#x627;&#x644;&#x645;&#x644;&#x641; &#x627;&#x644;&#x634;&#x62E;&#x635;&#x64A; &#x648;&#x627;&#x644;&#x645;&#x635;&#x627;&#x62F;&#x631; &#x627;&#x644;&#x637;&#x628;&#x64A;&#x629;...</div>
  </div>

  <div id="error"></div>

  <div id="result" class="card">
    <div id="answer"></div>
    <div id="sources"></div>
  </div>

  <footer>V-RAG &mdash; &#x645;&#x639;&#x644;&#x648;&#x645;&#x627;&#x62A; &#x635;&#x62D;&#x64A;&#x629;&#x60C; &#x645;&#x634; &#x62A;&#x634;&#x62E;&#x64A;&#x635; &#x637;&#x628;&#x64A;</footer>
</div>

<script>
async function askQuestion(){
  var p=document.getElementById('patient-id').value;
  var q=document.getElementById('query').value.trim();
  if(!q)return;
  var btn=document.getElementById('submit-btn');
  var load=document.getElementById('loading');
  var res=document.getElementById('result');
  var err=document.getElementById('error');
  btn.disabled=true;load.style.display='block';res.style.display='none';err.style.display='none';
  try{
    var fd=new FormData();fd.append('patient_id',p);fd.append('query',q);
    var r=await fetch('/query',{method:'POST',body:fd});
    var d=await r.json();
    if(!r.ok){err.textContent='\u062e\u0637\u0623: '+(d.detail||'\u062d\u0635\u0644 \u0645\u0634\u0643\u0644\u0629');err.style.display='block';return}
    var labels={personal_only:'\u0634\u062e\u0635\u064a',medical_only:'\u0637\u0628\u064a',hybrid:'\u0634\u062e\u0635\u064a + \u0637\u0628\u064a',unanswerable:'\u0628\u0631\u0647 \u0627\u0644\u0646\u0637\u0627\u0642'};
    var badge='<span class="route-badge '+d.plan.route+'">'+(labels[d.plan.route]||d.plan.route)+'</span>';
    document.getElementById('answer').innerHTML='<div class="answer-box'+(d.abstained?' abstained':'')+'">'+badge+d.answer+'</div>';
    var src='';
    if(d.personal_record_ids&&d.personal_record_ids.length){
      src+='<div class="section-title">\ud83d\udccb \u0627\u0644\u0633\u062c\u0644\u0627\u062a \u0627\u0644\u0634\u062e\u0635\u064a\u0629:</div>';
      for(var i=0;i<d.personal_record_ids.length;i++)src+='<span class="record-tag">'+d.personal_record_ids[i]+'</span> ';
    }
    if(d.medical_chunks&&d.medical_chunks.length){
      src+='<div class="section-title">\ud83d\udcda \u0627\u0644\u0645\u0635\u0627\u062f\u0631 \u0627\u0644\u0637\u0628\u064a\u0629:</div>';
      for(var j=0;j<d.medical_chunks.length;j++){
        var c=d.medical_chunks[j];
        src+='<div class="source-item"><strong>'+(c.title||c.chunk_id)+'</strong> <span class="score">('+(c.score!=null?c.score.toFixed(3):'')+')</span>'+(c.url?'<br><a href="'+c.url+'" target="_blank">'+c.url+'</a>':'')+'</div>';
      }
    }
    document.getElementById('sources').innerHTML=src;
    res.style.display='block';
  }catch(ex){err.textContent='\u062e\u0637\u0623 \u0641\u064a \u0627\u0644\u0627\u062a\u0635\u0627\u0644: '+ex.message;err.style.display='block'}
  finally{btn.disabled=false;load.style.display='none'}
}
document.getElementById('query').addEventListener('keydown',function(e){if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();askQuestion()}});
</script>
</body>
</html>"""

# ---------------------------------------------------------------------------
# App initialisation
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI):
    client = make_client(LLM_BASE_URL)
    router = QueryRouter(LLM_MODEL, LLM_BASE_URL, client=client)
    medical = MedicalRetriever()
    app.state.rag = DualSourceRAG(router, medical, PATIENTS_DIR, client=client, model=LLM_MODEL)
    app.state.llm_client = client
    yield


app = FastAPI(title="V-RAG", version="2.0.0", lifespan=lifespan)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    patients = sorted(p.stem for p in PATIENTS_DIR.glob("P*.json"))
    options = "\n".join(f'<option value="{p}">{p}</option>' for p in patients)
    return HTMLResponse(HTML_PAGE.replace("{{PATIENT_OPTIONS}}", options))


@app.post("/query")
async def query(request: Request,
                patient_id: str = Form(...),
                query: str = Form(...)) -> dict[str, Any]:
    query = query.strip()
    if not query:
        raise HTTPException(status_code=422, detail="Query must not be blank")

    rag: DualSourceRAG = request.app.state.rag
    ask_time = datetime.now().isoformat(timespec="seconds")

    try:
        result = rag.answer(patient_id, query, ask_time)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except NotFoundError as exc:
        raise HTTPException(status_code=503,
                            detail=f"Model not found on the LLM server: {exc.message}") from exc
    except APIConnectionError as exc:
        raise HTTPException(status_code=503,
                            detail=f"Cannot reach the LLM server at {LLM_BASE_URL}") from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return {
        "answer": result["answer"],
        "abstained": result["abstained"],
        "model": result.get("model"),
        "plan": result["plan"].model_dump(),
        "personal_record_ids": result["personal_record_ids"],
        "medical_chunks": [
            {
                "chunk_id": c["chunk_id"],
                "title": c.get("title"),
                "url": c.get("url"),
                "score": c.get("score"),
            }
            for c in result["medical_chunks"]
        ],
    }


@app.get("/health")
async def health(request: Request) -> dict[str, Any]:
    rag_ready = hasattr(request.app.state, "rag")
    try:
        models = request.app.state.llm_client.models.list()
        llm_ready = True
        model_id = models.data[0].id if models.data else "unknown"
    except Exception:
        llm_ready = False
        model_id = None
    return {
        "status": "ready" if (rag_ready and llm_ready) else "degraded",
        "rag_ready": rag_ready,
        "llm_ready": llm_ready,
        "model": model_id,
    }


@app.get("/patients")
async def list_patients() -> dict[str, Any]:
    patients = sorted(p.stem for p in PATIENTS_DIR.glob("P*.json"))
    return {"patients": patients}
