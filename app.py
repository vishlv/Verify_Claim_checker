from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel

from agent import (
    AbstainingReviewer,
    EmptySearch,
    FactAgent,
    SimpleSplitter,
)

app = FastAPI(title="Fact-checking Agent API")
UI_FILE = Path(__file__).parent / "static" / "index.html"

agent = FactAgent(
    splitter=SimpleSplitter(),
    search=EmptySearch(),
    reviewer=AbstainingReviewer(),
)


class CheckRequest(BaseModel):
    text: str


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(UI_FILE)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/check")
def check_claim(request: CheckRequest):
    report = agent.run(request.text)
    return report.to_dict()
