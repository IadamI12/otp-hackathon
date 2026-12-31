import os

import httpx
from fastapi import FastAPI, HTTPException

LITELLM_BASE_URL = os.environ.get("LITELLM_BASE_URL", "http://litellm:4000")
LITELLM_MASTER_KEY = os.environ.get("LITELLM_MASTER_KEY", "")
DEFAULT_MODEL = os.environ.get("DEFAULT_MODEL", "coding-low")

app = FastAPI(title="Routing Orchestrator")

#health check
@app.get("/health")
def health():
    return {"status": "ok"}

#bejövő üzenet, egyenlőre csak egy gombnyomásra küld fix üzenetet
@app.post("/chat")
async def chat():
    """Minimal passthrough: forward a fixed request to the LiteLLM gateway."""
    payload = {
        "model": DEFAULT_MODEL,
        "messages": [{"role": "user", "content": "Reply with exactly: OK"}],
    }
    headers = {"Authorization": f"Bearer {LITELLM_MASTER_KEY}"}

    try:
        async with httpx.AsyncClient(timeout=30) as client:  #A litellm async/await kapcsolatokat szeretne
            resp = await client.post(
                f"{LITELLM_BASE_URL}/v1/chat/completions", #Litellm cím
                json=payload, #Fent definiált payload és headers mezők
                headers=headers,
            )
    except httpx.RequestError as exc:
        raise HTTPException(status_code=502, detail=f"Gateway unreachable: {exc}")

    if resp.status_code != 200: #200 az OK status
        raise HTTPException(status_code=resp.status_code, detail=resp.text)

    #Ha ok a status akkor kiolvassuk az adatokat
    data = resp.json()
    content = data["choices"][0]["message"]["content"]
    return {"model": data.get("model"), "content": content, "usage": data.get("usage")}  #visszaadja a frontendnek az eredményt
