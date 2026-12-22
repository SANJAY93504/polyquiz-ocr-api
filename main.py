import json
import os
import re
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from google import genai
from google.genai import types

app = FastAPI(title="PolyQuiz Battle OCR Quiz API", version="1.0.0")

# Allow your Netlify frontend (set ALLOWED_ORIGIN in production if desired)
allowed_origin = os.getenv("ALLOWED_ORIGIN", "*")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[allowed_origin] if allowed_origin != "*" else ["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
MAX_FILE_BYTES = 12 * 1024 * 1024  # 12 MB


@app.get("/health")
def health():
    return {"ok": True, "gemini_configured": bool(API_KEY)}


def extract_json_array(text: str):
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    data = json.loads(cleaned)
    if not isinstance(data, list):
        raise ValueError("Model output is not a JSON array")
    return data


@app.post("/api/generate-quiz")
async def generate_quiz(
    file: UploadFile = File(...),
    num_questions: int = Form(10),
    branch: str = Form("NOTES"),
    year: int = Form(1),
    sem: int = Form(1),
):
    if not API_KEY:
        raise HTTPException(
            status_code=500,
            detail="GEMINI_API_KEY environment variable is not set on the server.",
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(raw_bytes) > MAX_FILE_BYTES:
        raise HTTPException(status_code=413, detail="File too large (max 12 MB).")

    mime_type = file.content_type or "application/octet-stream"
    if not (
        mime_type.startswith("image/")
        or mime_type == "application/pdf"
        or mime_type.startswith("text/")
    ):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {mime_type}. Upload image, PDF, or text.",
        )

    count = max(1, min(50, int(num_questions)))
    prompt = f"""Read the attached study notes carefully and generate EXACTLY {count} unique, exam-ready multiple-choice questions (MCQs) in BOTH Hindi (Devanagari) and English.

Return ONLY a valid JSON array (no markdown fences, no extra prose) where every object follows this exact structure:
{{
  "b": "{branch}",
  "y": {year},
  "s": {sem},
  "q": {{"hi": "Hindi question", "en": "English question"}},
  "o": {{"hi": ["Opt A", "Opt B", "Opt C", "Opt D"], "en": ["Opt A", "Opt B", "Opt C", "Opt D"]}},
  "a": 0,
  "h": {{"hi": "Short Hindi hint", "en": "Short English hint"}},
  "e": {{"hi": "Short Hindi explanation", "en": "Short English explanation"}}
}}
Rules:
- "a" must be an integer 0, 1, 2, or 3 pointing to the single correct option.
- Options must be distinct and factually accurate based strictly on the notes.
"""

    try:
        client = genai.Client(api_key=API_KEY)
        part = types.Part.from_bytes(data=raw_bytes, mime_type=mime_type)
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=[part, prompt],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.3,
            ),
        )
        questions = extract_json_array(response.text or "[]")
        return {"ok": True, "count": len(questions), "questions": questions}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Quiz generation failed: {exc}")
