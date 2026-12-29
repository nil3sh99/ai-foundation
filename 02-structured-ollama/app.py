# Stretch challenge 5
# Creating a small FastAPI to hookup agent calls

from fastapi import FastAPI, HTTPException
from extract import MedicationPlan
from pydantic import BaseModel, Field, ValidationError
import ollama

app = FastAPI(title="Clinic AI Assistant")

class AskRequest(BaseModel):
    note: str = Field(min_length=3, max_length=300, description="This is the note that application inputs and AI processes.")

@app.get("/health")
async def health_check() -> dict[str, str]:
    return {"status": "ok"}

@app.post("/extract", response_model=MedicationPlan)
def ask_clinic(payload: AskRequest) -> MedicationPlan:
    
    user_note = payload.note.strip()
    
    messages = [
        {
            "role": "system",
            "content": (               
                "You are a text-to-JSON formatter. "
                "Extract medication name, dosage, timing and duration in days"
                "strictly from the text provided into the JSON fields. "
                "If a detail is not explicitly stated in the note, set that field to null."
                # "You are an intelligent agent "
                # "Extract medication name, dosage, timing and duration in days"
                # "strictly from the text provided"
                # "If a detail is not explicitly stated in the note, set that field to null."
            ),
        },
        {
            "role": "user",
            "content": f"Note: {user_note}"
        }
    ]
    
    ollama_response = ollama.chat(
        model="llama3.2:3b",
        messages=messages,
        format=MedicationPlan.model_json_schema(),
        options={"temperature": 0, "num_predict": 200}
    )
    
    # plan = MedicationPlan.model_validate_json(ollama_response.message.content)
    # plan = ollama_response.message.content
    plan = None
    
    try:
        plan = MedicationPlan.model_validate_json(ollama_response.message.content)
        print("Validation Succeeded!")
        
    except ValidationError as err:
        # print(f"Could not proceed because of validation error {err}")
        
        raise HTTPException(
            status_code=502,
            detail="Model returned invalid structured output."
        )
    
    return plan
    
    