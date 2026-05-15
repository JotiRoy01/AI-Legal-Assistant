from pydantic import BaseModel
from typing import Optional
from datetime import datetime

class Document(BaseModel):
    doc_id: str
    filename: str
    raw_text: str
    cleaned_text: Optional[str] = None
    metadata: dict = {}
    created_at: datetime = datetime.now()