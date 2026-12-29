# --- STEP 1: BRING IN OUR TOOLS ---

# Next line: Imports the FastAPI class so we can create a web server.
# Bigger picture: This is the "front door" that receives HTTP requests from users or other apps.
from fastapi import FastAPI

# Next line: Imports BaseModel from Pydantic so we can define strict data shapes.
# Bigger picture: In AI apps, strict schemas stop messy user input or messy LLM output from crashing your backend.
from pydantic import BaseModel, Field

import uuid
import time
from fastapi import Request


# --- STEP 2: CREATE THE SERVER ---

# Next line: Creates the actual FastAPI app object and gives it a title for its auto-docs.
# Bigger picture: Every endpoint, middleware, and AI workflow we build attaches to this single `app`.
app = FastAPI(title="Clinic AI Assistant - Day 1")


# --- STEP 3: DEFINE THE "FORMS" (DATA SHAPES) ---

# Next line: Defines the exact JSON shape a caller must send to POST /ask.
# Bigger picture: Acts like a clinic intake form—if `question` is missing or not text, FastAPI blocks it before any AI runs.
class AskRequest(BaseModel):
    # Next line: Requires a field named `question` that must be a string.
    # Bigger picture: Holds the user's raw prompt text (later, we'll clean and safety-check this before calling Ollama).
    question: str = Field(min_length=3, max_length=500)


# Next line: Defines the exact JSON shape our server promises to send back.
# Bigger picture: Locks down our API contract so frontends (web, mobile, or other agents) always know what fields to expect.
class AskResponse(BaseModel):
    # Next line: Guarantees the reply contains an `answer` string.
    # Bigger picture: Today this is fake text; on Day 2 it will come from llama3.2:3b.
    answer: str

    # Next line: Guarantees the reply contains a `source` string.
    # Bigger picture: Sets us up for Day 4 (RAG), where we'll tell users which document or model answered them.
    source: str


# --- STEP 4: HEALTH CHECK ENDPOINT (FOR CLOUD & DOCKER) ---

# Next line: Registers a GET URL at "/health" linked to the function right below it.
# Bigger picture: Load balancers, Kubernetes, and cloud platforms ping this to confirm your container is alive.
@app.get("/health")
# Next line: Defines an async function returning a small string-to-string dictionary.
# Bigger picture: `async def` lets the server handle other users while waiting on slow I/O like network or LLM calls.
async def health_check() -> dict[str, str]:
    # Next line: Sends back {"status": "ok"} with an automatic HTTP 200 status.
    # Bigger picture: Keep health checks instant and free—never call an LLM inside /health or you'll trigger false restarts and slow probes.
    return {"status": "ok"}


# --- STEP 5: FAKE AI ENDPOINT (OUR RECEPTION DESK) ---

# Next line: Registers POST "/ask" and enforces `AskResponse` as the output shape.
# Bigger picture: We use POST when sending a JSON payload (like a prompt), and `response_model` prevents accidentally leaking extra internal fields.
@app.post("/ask", response_model=AskResponse)
# Next line: Reads the incoming JSON body, validates it with `AskRequest`, and stores it in `payload`.
# Bigger picture: Bad input gets rejected automatically right here with HTTP 422—zero manual `if` checks needed.
async def ask_clinic(payload: AskRequest) -> AskResponse:
    # Next line: Pulls the validated question string out of `payload` and trims outer whitespace.
    # Bigger picture: First step of every AI pipeline—read and lightly normalize the user's message.
    user_question = payload.question.strip()

    # Next line: Builds a fake reply echoing the user's question back.
    # Bigger picture: On Day 2, this single line gets replaced with a real call to your local Ollama model.
    fake_answer = f"Got your message: '{user_question}'. (Fake reply for Day 1!)"

    # Next line: Wraps our values in `AskResponse` and sends them back as JSON.
    # Bigger picture: FastAPI double-checks that our outgoing data matches the promised schema before it leaves the server.
    return AskResponse(answer=fake_answer, source="hardcoded-day-1")

# This is the bonus stretch question answer
# App middleware is called upon itself and you will see the responses in the response headers.
# Example: I attached process time, and request id, and they were visible in the response headers
@app.middleware("http")
async def app_trace(request: Request, call_next):
    request_id = str(uuid.uuid4())
    
    start_time = time.perf_counter()
    
    # this is important as the 'await' function awaits on the next request (get/post) before executing and 
    # filling in resppnse
    response = await call_next(request)
    
    process_time = time.perf_counter() - start_time
    
    response.headers["X-Process-Time"] = f"{process_time:.4f}s"
    response.headers["X-Request-ID"] = f"{request_id}s"
    
    return response
    
    
    
    