"""HTTP layer. Nothing here calls the model at startup, so /health never depends on it."""

import logging

from fastapi import FastAPI

from app.agent import Agent
from app.catalog import Catalog
from app.llm import Model
from app.schemas import ChatRequest, ChatResponse

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

app = FastAPI(title="SHL Assessment Recommender")
agent = Agent(Catalog(), Model())


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    return await agent.respond(request.messages)
