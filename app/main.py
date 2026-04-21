from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from app.nlp_engine import analyze_text

app = FastAPI(title="NLP Processing App", version="1.0.0")
templates = Jinja2Templates(directory="app/templates")

class TextRequest(BaseModel):
    text: str

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request, "result": None, "text": ""})

@app.post("/analyze", response_class=HTMLResponse)
async def analyze_web(request: Request, text: str = Form(...)):
    result = analyze_text(text)
    return templates.TemplateResponse("index.html", {"request": request, "result": result, "text": text})

@app.post("/api/analyze")
def analyze_api(payload: TextRequest):
    return analyze_text(payload.text)
