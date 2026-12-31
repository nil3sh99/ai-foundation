# This is an extension of stretch challenge 5 and writing test-cases
from fastapi.testclient import TestClient

from app import app

# creat the fake client

client = TestClient(app)

# Next line: Imports `patch`, Python's built-in tool for swapping real calls with fake ones during tests.
# Bigger picture: Keeps unit tests fast, repeatable, and runnable anywhere (like GitHub Actions) with no LLM installed.
from unittest.mock import patch

# Next line: Imports SimpleNamespace so we can build a quick fake object with dot attributes (.message.content).
# Bigger picture: Avoids writing fake boilerplate classes just to mimic an SDK response object.
from types import SimpleNamespace


# check if the server is alive by hitting /health endpoint
def test_health_check():
    
    response = client.get("/health")
    
    assert response.status_code == 200
    
    assert response.json() == {"status" : "ok"}

# test functions for actual /extract endpoint
def test_extract_text():
    
    
    # ------------------------------------------------------------------------
    # This block of code below is when you are calling an actual ollama agent, 
    # which in production for unit test you should not be doing
    # ------------------------------------------------------------------------
    # response = client.post("/extract", json={"note": " Take one aspirin after breakfast "})
    
    # assert response.status_code == 200
    
    # data = response.json()
    
    # assert data["medication"] == "aspirin"
    # assert data["duration_days"] == None
    # ------------------------------------------------------------------------
    # End of the above block -- try running with and without above code to see the pytest speed difference
    # ------------------------------------------------------------------------
    
    # In a real-world scenario where this test will be running on a CI/CD pipeline, 
    # you can't have linux runner calling an ollama agent, and one bad loop can cause
    # your runner to be stuck indefinitely. So you use mock testing in python
    
    fake_json = (
        '{"medication": "aspirin", "dosage": "1", '
        '"timing": "after breakfast", "duration_days": null, "confidence": "high"}'
    )
    
    # fake_response.message.content literally returns fake_json!
    # Next line: Wraps that string inside a fake object matching `response.message.content`.
    # Bigger picture: Mirrors the real shape returned by Ollama's Python client so app.py runs untouched.
    fake_response = SimpleNamespace(message=SimpleNamespace(content=fake_json))
    
    # Next line: Temporarily swaps out Ollama inside app.py with our fake stand-in.
    # Bigger picture: Adjust "app.chat" to "app.ollama.chat" if your app.py uses `import ollama` instead.
    with patch("app.ollama.chat", return_value=fake_response) as mock_chat:
        response = client.post("/extract", json={"note": " Take one aspirin after breakfast "})

    assert response.status_code == 200
    
    data = response.json()
    
    assert data["medication"] == "aspirin"
    assert data["duration_days"] == None
    
def test_extract_invalid_model_output():
    # In a real-world scenario where this test will be running on a CI/CD pipeline, you can't have linux runner
    # calling ollama agent, and one bad loop can cause your runner to be stuck indefinitely
    # So you use mock testing in python
    fake_json = (
        '{"medication": "aspirin", "dosage": "1", '
        '"timing": "after breakfast", "duration_days": -2, "confidence": "high"}'
    )
    
    # fake_response.message.content literally returns fake_json!
    # Next line: Wraps that string inside a fake object matching `response.message.content`.
    # Bigger picture: Mirrors the real shape returned by Ollama's Python client so app.py runs untouched.
    fake_response = SimpleNamespace(message=SimpleNamespace(content=fake_json))
    
    # Next line: Temporarily swaps out Ollama inside app.py with our fake stand-in.
    # Bigger picture: Adjust "app.chat" to "app.ollama.chat" if your app.py uses `import ollama` instead.
    with patch("app.ollama.chat", return_value=fake_response) as mock_chat:
        response = client.post("/extract", json={"note": " Take one aspirin after breakfast "})

    assert response.status_code == 502
    
    mock_chat.assert_called_once()
    
def test_extract_bad_user_input():
    # Next line: Temporarily swaps out Ollama inside app.py with our fake stand-in.
    # Bigger picture: Adjust "app.chat" to "app.ollama.chat" if your app.py uses `import ollama` instead.
    with patch("app.ollama.chat") as mock_chat:
        response = client.post("/extract", json={"note": "Hi"})

    assert response.status_code == 422
    
    #Assert `mock_chat.assert_not_called()` (proves bad input is blocked BEFORE wasting LLM tokens or GPU!).
    mock_chat.assert_not_called()
    