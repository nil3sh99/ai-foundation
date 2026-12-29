# --- STEP 1: BRING IN OUR TOOLS ---

# Next line: Imports Python's built-in json module so we can pretty-print dictionaries cleanly.
# Bigger picture: Being able to visually inspect the JSON Schema sent to an LLM catches half of all extraction bugs early.
import json
import ollama

# Next line: Imports `chat` from the official Ollama Python client.
# Bigger picture: This is your local LLM doorway—in cloud production apps, this is the one layer you swap for OpenAI, Anthropic, or Gemini.
from ollama import chat

# Next line: Imports BaseModel and Field from Pydantic.
# Bigger picture: Day 1 used Pydantic to validate incoming HTTP requests; today it defines AND validates outgoing LLM responses.
from pydantic import BaseModel, Field, ValidationError

from typing import Literal

import logging
import os 
MODEL_NAME = os.getenv("MODEL_NAME", "llama3.1:latest")



# --- STEP 2: DEFINE THE STRICT "INTAKE FORM" (OUTPUT SCHEMA) ---

# Next class: Defines the exact shape we want the LLM to fill out from messy human text.
# Bigger picture: Every reliable AI backend turns fuzzy text into typed, predictable data before saving to a database or triggering an action.
# Try this first: Without peeking below, create a class `MedicationPlan(BaseModel)` with:
#   - `medication` (str)
#   - `dosage` (str)
#   - `timing` (str)
#   - `duration_days` (int, forced to be >= 1 using Field)
#   - `confidence` (str)
# Bonus habit: Add `description="..."` inside each Field() — the LLM actually reads it!
class MedicationPlan(BaseModel):
    # Next line: Drug name only, as a required string.
    # Bigger picture: Field descriptions aren't just comments for developers—they travel inside the JSON Schema and act like mini-prompts.
    medication: str = Field(description="Name of the medication only, e.g. ibuprofen")

    # Next line: Dose amount and strength per dose.
    # Bigger picture: Splitting dose away from drug name prevents fragile regex/string slicing later in your backend.
    dosage: str = Field(description="Amount and strength per dose, e.g. 1 pill (200 mg)")

    # Next line: Schedule or meal relation for taking the dose.
    # Bigger picture: Clean timing fields can feed downstream reminder schedulers or agents (Day 5!).
    timing: str = Field(description="When to take the medication, e.g. after dinner")

    # Next line: Whole-number duration enforced to be at least 1 by Pydantic.
    # Bigger picture: Notice the split of responsibility—Ollama enforces the JSON *shape*, while Pydantic enforces business rules like >= 1.
    # For cases where duration can not be always greater than 1, like "after breakfast", "after lunch"
    # in those cases make the fields nullable, so LLM doesn't hallucinate
    duration_days: int | None = Field(default=None, ge=1, description="Total length of treatment in whole days, or null if the note does not state a duration")

    # Next line: Self-reported confidence label as plain text (we'll tighten this in Stretch #1!).
    # Bigger picture: Gives your app a signal for when to route ambiguous notes to a human reviewer.
    confidence: Literal["low", "medium", "high"] = Field(description="Extraction confidence")


# Doing this lets other files like app.py borrow MedicationPlan class without running the whole ollama chat again
if __name__ == "__main__":
    # --- STEP 3: PREPARE INPUT & INSPECT THE SCHEMA ---

    # Next line: Sets up a fake, messy patient note (never use real patient info!).
    # Bigger picture: Simulates real-world input—voice transcripts, chat messages, or hurried clinic notes.
    messy_note = "Take one aspirin after breakfast"

    # Next line: Generates a standard JSON Schema dict from our Pydantic class.
    # Bigger picture: JSON Schema is the universal contract shared across FastAPI, OpenAI, Anthropic, Gemini, and Ollama.
    # Try this first: Call the Pydantic v2 class method on `MedicationPlan` that converts it into a JSON Schema dict.
    schema_dict = MedicationPlan.model_json_schema()

    # Next line: Prints the generated schema nicely indented.
    # Bigger picture: Always inspect what you actually send to an LLM—vague schemas produce vague answers.
    print("=== 1. JSON SCHEMA GENERATED FROM PYDANTIC ===")
    print(json.dumps(schema_dict, indent=2))


    # --- STEP 4: FEEL THE PAIN FIRST (FREE-FORM CHAT) ---

    # Next line: Calls `llama3.2:3b` with NO format constraint—just a regular chat prompt.
    # Bigger picture: Seeing the messy reply first makes it obvious why production code can't rely on plain text generation.
    # Try this first: Call `chat(...)` passing `model="llama3.2:3b"` and a `messages` list containing one dict with `"role": "user"` and `"content"`.
    raw_response = chat(
        model="llama3.2:3b",
        messages=[
            {
                "role": "user",
                "content": f"Extract the medication, dosage, timing, and duration in days from: {messy_note}",
            }
        ],
    )

    # Next line: Prints the raw conversational reply.
    # Bigger picture: Notice the filler phrases, bullet points, or unpredictable formatting—one tiny wording change breaks string parsing.
    print("\n=== 2. WITHOUT STRUCTURED OUTPUT (GREAT FOR HUMANS, BAD FOR CODE) ===")
    print(raw_response.message.content)


    # --- STEP 5: SEPARATE SYSTEM RULES FROM USER DATA ---

    # Next line: Builds a two-role message list isolating instructions (`system`) from raw text (`user`).
    # Bigger picture: Putting rules in `system` and untrusted text in `user` is a core prompt-engineering AND security habit (Day 3 builds on this!).
    # Try this first: Create `messages` with one `system` dict (defining the extractor role) and one `user` dict (passing `messy_note`).
    messages = [
        {
            "role": "system",
            "content": (
                "You are a text-to-JSON formatter. "
                "Extract medication name, dosage, timing and duration in days"
                "strictly from the text provided into the JSON fields. "
                "If a detail is not explicitly stated in the note, set that field to null."
            ),
        },
        {
            "role": "user",
            "content": f"Note: {messy_note}",
        },
    ]


    # --- STEP 6: CALL OLLAMA WITH CONSTRAINED JSON + TEMPERATURE 0 ---

    # Next line: Calls the exact same model, this time passing `format=schema_dict` and `options={"temperature": 0}`.
    # Bigger picture: `format=` locks tokens to your JSON Schema, while `temperature: 0` suppresses creative randomness so extraction stays repeatable.
    # Try this first: Add `format=` and `options={"temperature": 0}` to your `chat(...)` call.
    # structured_response = chat(
    #     model="llama3.2:3b",
    #     messages=messages,
    #     format=schema_dict,
    #     options={"temperature": 0},
    # )

    # Next line: Extracts the model's reply string.
    # Bigger picture: Careful—even though it *looks* like JSON, Python still treats `raw_json_text` as a plain `str`, not verified data.
    # raw_json_text = structured_response.message.content

    # Next line: Prints the locked JSON string.
    # Bigger picture: Compare this with Step 4—no greetings, no markdown backticks, exact keys every time.
    
    print("\n=== 3. CALLING OLLAMA WITH STRUCTURED OUTPUT (STREAMING) ===", flush=True)

    chunks = []

    for chunk in chat(
        model="llama3.2:3b",
        messages=messages,
        format=schema_dict,
        options={"temperature": 0, "num_predict": 200},
        stream=True,
    ):
        piece = chunk.message.content
        print(piece, end="", flush=True)
        chunks.append(piece)

    raw_json_text = "".join(chunks)
    print("----- Structured Response Model Dump -----", )

    structured_response =chunk.model_dump(exclude={"message"})
    print(f"raw_structured_dump", structured_response)

    model_name = structured_response.get("model", MODEL_NAME)
    input_tokens = structured_response.get("prompt_eval_count", 0)
    output_tokens = structured_response.get("eval_count", 0)
    latency = structured_response.get("total_duration", 0) / 1000000

    logging.info(
        f"Model: {model_name} | Input Tokens: {input_tokens} | Output Tokens: {output_tokens} | Latency: {latency:.2f} ms"
    )

    print(
        f"Model: {model_name} | Input tokens: {input_tokens} | Output tokens: {output_tokens} | Latency: {latency:.2f} ms"
    )

    print()


    # --- STEP 7: VALIDATE INTO A REAL PYTHON OBJECT ---

    # Next line: Parses the JSON string AND runs every Pydantic type check and rule (like `ge=1`).
    # Bigger picture: Never blindly trust an LLM—constrained decoding prevents broken syntax, but Pydantic catches broken *logic*.
    # Try this first: Call the Pydantic v2 method on `MedicationPlan` that validates directly from a JSON string (not a dict).

    bad_json = '{"medication": "ibuprofen", "dosage": "200 mg", "timing": "after dinner", "duration_days": -2, "confidence": "high"}'

    plan = None

    for attempt in range(2):
        
        print(f"---- Attempt {attempt + 1} ----")
        
        if attempt == 0:
            raw_reply = bad_json
        else:
            response = ollama.chat(
                model="llama3.2:3b",
                messages=messages,
                format=schema_dict,
                options={"temperature": 0, "num_predict": 200},
                # stream=True,
            )
            raw_reply = response.message.content
            
        try:
            print("raw_reply: ", raw_reply)
            plan = MedicationPlan.model_validate_json(raw_reply)
            print("Validation Succeeded!")
            break
        except ValidationError as err:
                print(f"Validation failed:\n{err}\n")
            
                # Append the assistant's failed output and the exact error message as user feedback
                messages.append({"role": "assistant", "content": raw_reply})
                messages.append({
                    "role": "user",
                    "content": (
                        f"Your previous JSON failed schema validation with these errors:\n{err}\n\n"
                        "Fix the errors and return ONLY the corrected JSON."
                    ),
                })

    if plan is None:
        raise RuntimeError("Failed to get valid MedicationPlan after 2 attempts.")


    # Next line: Prints the final validated object and proves Python knows each field's real type.
    # Bigger picture: Now downstream code (`plan.duration_days + 1`, DB inserts, FastAPI replies) is safe from type crashes.
    print("\n=== 4. VALIDATED PYDANTIC OBJECT ===")
    print(plan)
    print(f"medication    -> {plan.medication!r} ({type(plan.medication).__name__})")
    print(f"duration_days -> {plan.duration_days!r} ({type(plan.duration_days).__name__})")