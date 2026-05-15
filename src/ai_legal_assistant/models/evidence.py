from pydantic import BaseModel


class Evidence(BaseModel):
    chunk_id: str
    text: str
    score: float