# --- STEP 1: BRING IN TESTING TOOLS ---

# Next line: Imports TestClient, a fake HTTP client built on top of httpx.
# Bigger picture: Lets us test our API inside Python instantly—no manual clicking in a browser required.
from fastapi.testclient import TestClient

# Next line: Imports our `app` object from main.py sitting in this same folder.
# Bigger picture: Connects our tests directly to the real routes and schemas we just wrote.
from main import app


# --- STEP 2: CREATE THE FAKE CLIENT ---

# Next line: Wraps `app` in a TestClient so we can call .get() and .post() on it.
# Bigger picture: Acts like Postman, curl, or a frontend during automated CI/CD runs (like GitHub Actions).
client = TestClient(app)


# --- STEP 3: TEST #1 — IS THE SERVER ALIVE? ---

# Next line: Defines a test function (pytest auto-discovers any function starting with `test_`).
# Bigger picture: Confirms our container health check works before any code ships.
def test_health_check():
    # Next line: Fires a fake GET request to /health and saves the reply.
    # Bigger picture: Mimics a cloud load balancer pinging our service.
    response = client.get("/health")

    # Next line: Fails the test unless the HTTP status code is 200 (OK).
    # Bigger picture: Immediately catches typos in routes or startup crashes.
    assert response.status_code == 200

    # Next line: Fails the test unless the JSON matches exactly.
    # Bigger picture: Ensures we didn't accidentally rename a response key.
    assert response.json() == {"status": "ok"}


# --- STEP 4: TEST #2 — HAPPY PATH FOR /ask ---

# Next line: Defines a test sending valid input to POST /ask.
# Bigger picture: Verifies intake validation, trimming logic, and output schema work together end-to-end.
def test_ask_valid_question():
    # Next line: Sends a POST request with extra spaces around the question.
    # Bigger picture: Simulates a real messy user message entering our AI backend.
    response = client.post("/ask", json={"question": "  What are clinic hours?  "})

    # Next line: Confirms HTTP 200 (OK).
    # Bigger picture: Proves valid input makes it through our intake form.
    assert response.status_code == 200

    # Next line: Converts the JSON response body into a Python dict.
    # Bigger picture: Lets us inspect individual fields of our output contract.
    data = response.json()

    # Next line: Checks that the question appears in the answer without leading/trailing crashes.
    # Bigger picture: Confirms our preprocessing logic behaved as expected.
    assert "What are clinic hours?" in data["answer"]

    # Next line: Checks that `source` matches our Day 1 tag.
    # Bigger picture: On Day 4, a test like this confirms RAG replies include a real citation.
    assert data["source"] == "hardcoded-day-1"


# --- STEP 5: TEST #3 — SAD PATH (BAD INPUT) ---

# Next line: Defines a test where the caller forgets the `question` field.
# Bigger picture: Real APIs get malformed payloads all the time—we verify it fails cleanly instead of throwing a 500 crash.
def test_ask_missing_question():
    # Next line: Sends an empty JSON object {}.
    # Bigger picture: Intentionally breaks the AskRequest contract to test Pydantic validation.
    response = client.post("/ask", json={})

    # Next line: Confirms FastAPI responds with HTTP 422 (Validation Error).
    # Bigger picture: Proves bad requests get stopped before they waste GPU or LLM tokens.
    assert response.status_code == 422

# This test case is manually written and checks that the "field" output validation that we have set 
# in the main.py file around AskRequest class is working correctly or not
def test_ask_request_length():
    response = client.post("/ask", json= {"question" : "hi"})
    
    assert response.status_code == 422