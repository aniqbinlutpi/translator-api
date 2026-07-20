from fastapi import FastAPI
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

from schemas import *
from translator import translate

app = FastAPI(
    title="Malaysia Dialect Translator API",
    version="1.0.0"
)


@app.get("/")
def root():

    return {
        "message":"Translator API Running"
    }


@app.post("/translate",response_model=TranslateResponse)
def translate_text(request: TranslateRequest):

    result = translate(
        request.source_language,
        request.target_language,
        request.text
    )

    return TranslateResponse(
        source_language=request.source_language,
        target_language=request.target_language,
        original_text=request.text,
        translated_text=result
    )