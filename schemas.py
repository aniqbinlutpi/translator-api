from pydantic import BaseModel

class TranslateRequest(BaseModel):
    source_language: str
    target_language: str
    text: str


class TranslateResponse(BaseModel):
    source_language: str
    target_language: str
    original_text: str
    translated_text: str