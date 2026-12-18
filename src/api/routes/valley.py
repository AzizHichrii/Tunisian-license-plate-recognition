"""Valley: RAG chatbot about cars and Tunisian road law (logged-in users only)."""
import time

from fastapi import APIRouter, Depends, HTTPException

from src.api.deps import get_current_user
from src.api.models import User
from src.api.monitoring import VALLEY_QUESTIONS, VALLEY_SECONDS, record_valley
from src.api.schemas import ValleyRequest, ValleyResponse
from src.rag.chain import ask

router = APIRouter(prefix="/valley", tags=["valley"])


@router.post("/ask", response_model=ValleyResponse)
def valley_ask(body: ValleyRequest, user: User = Depends(get_current_user)):
    t0 = time.perf_counter()
    try:
        result = ask(body.question.strip())
    except RuntimeError as e:   # every Gemini model unavailable / quota reached
        VALLEY_QUESTIONS.labels(outcome="unavailable").inc()
        raise HTTPException(503, "Valley is busy right now, please try again in a minute.") from e
    VALLEY_QUESTIONS.labels(outcome="answered").inc()
    VALLEY_SECONDS.observe(time.perf_counter() - t0)
    record_valley(result["timings_ms"])
    return ValleyResponse(**{k: result[k] for k in ("answer", "language", "model", "sources", "timings_ms")})
