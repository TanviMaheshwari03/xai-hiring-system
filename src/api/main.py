from fastapi import FastAPI
from src.api.model import get_ranked_candidates

app = FastAPI()

@app.get("/")
def home():
    return {"message": "AI HR Dashboard Running 🚀"}


@app.get("/candidates")
def candidates():
    return get_ranked_candidates()