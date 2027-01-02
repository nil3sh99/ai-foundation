import json

from ollama import chat

# importing time to measure the latency
import time, os

# importing BaseModel, Field, ValidationError classes for Stretch 4
from pydantic import BaseModel, Field, ValidationError

from typing import Literal

import questionary

# Bigger picture: Smaller models handle simple chat/extraction; larger models shine at picking the right tool + arguments.
# MODEL_NAME = "llama3.1:latest"

# Making the model name swappable from terminal
MODEL_NAME = os.getenv("MODEL_NAME", "llama3.1:latest")

model_options = ["llama3.1:latest", "llama3.2:3b"]

# --- Use the following code when you have to ask for a choice number ---


# for i, option in enumerate(model_options, start=1):
#     print(f"{i}.{option}")

# while True:
#     choice = input(f"Please enter the number of your choice for model:").strip().lower()
    
#     if choice.isdigit() and 1 <= int(choice) <= len(model_options):
#         MODEL_NAME = model_options[int(choice)-1]
#         break
    
#     print("Invalid selection. Please try again")

# --- Using Questionary to select from a list ---

MODEL_NAME = questionary.select(
    "Select a model:",
    choices=model_options
).ask()

print(f"Your selected model is:{MODEL_NAME}")

# defining variables to measure the latency and tokens
total_prompt_tokens = 0
total_completion_tokens = 0


# --- STEP 2: Define the "tool" functions ---

# Next function: Fake database lookup returning opening hours for a given day of the week.
# Bigger picture: Your docstring + type hints are literally the prompt telling the LLM WHEN and HOW to call this tool!
def get_clinic_hours(day: str) -> str:
    """Get Maple Clinic opening hours for a specific day of the week.

    Args:
        day: Day name such as Monday, Saturday, or Sunday.

    Returns:
        Opening hours text for that day.
    """
    schedule = {
        "monday": "8:00 AM to 5:00 PM",
        "tuesday": "8:00 AM to 5:00 PM",
        "wednesday": "8:00 AM to 5:00 PM",
        "thursday": "8:00 AM to 5:00 PM",
        "friday": "8:00 AM to 5:00 PM",
        "saturday": "9:00 AM to 1:00 PM",
        "sunday": "Closed",
    }
    # .get() is dictionary's method and get's the value for the given key, which will be passed as "day" in the function call
    return schedule.get(day.strip().lower(), f"No hours found for {day}.")

def check_refill_status(medication: str) -> str:
    """Check whether a patient's prescription refill is ready for pickup.

    Args:
        medication (str): Name of the medication only, e.g. ibuprofin.

    Returns:
        str: Current refill status for that medication
    """
    statuses = {
        "ibuprofin": "Medicine is ready for the pickup at front desk",
        "amoxicillin": "Pending doctor's approval (allow 48 hours)",
    }
    
    return statuses.get(medication.strip().lower(), f"No refill record found for '{medication}'.")

# Functions like below should involve HITL, as read-only actions are good to be done without HITL
def cancel_appointment(appointment_id: str) -> str:
    """Cancel a patient appointment by ID.

    Args:
        appointment_id (str): Appointment ID such as APT-104.

    Returns:
        str: Confirming a message that appointment has been cancelled.
    """
    return f"Appointment {appointment_id} has been cancelled."

# --- STEP 3: Build an allowlist map + tools list ---
# Next line: List passed to Ollama so it auto-generates tool JSON schemas from our two functions.
# Bigger picture: Equivalent to Step 1 of the diagram (Tool Definitions sent to Model).
tools_list = [get_clinic_hours, check_refill_status, cancel_appointment]

# (e.g., "get_clinic_hours": get_clinic_hours). Why? When the LLM replies with "get_clinic_hours", we look it up safely—NEVER use eval()!
available_tools = {
    "get_clinic_hours": get_clinic_hours,
    "check_refill_status": check_refill_status,
    "cancel_appointment": cancel_appointment,
}

# --- STEP 4: Setup the question, conversation and loop safety cap ---

# Ask a 2-part question to see if model pick both tools in one-run
# question = "Are you open on Saturday, and is my ibuprofin refill ready?"
# question = "Say hello in one friendly sentence."

# notice how I put the wrong spelling on purpose for day
# question = "Is the clinic open on Sundary, and what about amoxicillin?"

# --- Stretch 2 question and testing for HITL ---
question = "Are you open on Sundays, and Please cancel appointment APT-104."

messages = [
    {
        "role": "system",
        "content": (
            "You are a helpful clinic assistant."
            "Use the provided tools to look up clinic hours and refill statuses instead of guessing."
            "Once you have tool results, give a brief, clear answer."
            # "If a question is outside of tools call, try to answer that as well."
        ),
    },
    {
        "role": "user",
        "content": question
    },
]

# Hard limit on number of times the LLM can loop asking for tools -- this is important so a bad loop doesn't drain out costs
max_steps = 4
finished = False

print(f"=== USER QUESTION ===\n{question}\n")

# --- STEP 5: Run the 5-step agent loop ---

# --- Stretch 3: Telemetry -> Start tracking the time of request when it gets into loop for tool calls
loop_start = time.perf_counter()

# --- Stretch 4: Multi-agent coordinator-dispatcher(Pure python) --- 
# --- When you use ADK 2.0, then it's coordinator-dispatcher pattern works the same way ---

class RouteDecision(BaseModel):
    team: Literal["scheduling", "medications"]
    
route_resp = chat(
    model="llama3.2:3b",
    messages=[
        {
            "role": "system",
            "content": "Route clinic requests to 'scheduling' (hours/appointments) or 'medications' (refills)."
        },
        {
            "role": "user",
            "content": question
        }
    ],
    format=RouteDecision.model_json_schema(),
    options={
        "temperature": 0,
        "num_predict": 40
        }
)

# the following line checks if the message content coming out of above ^ LLM chat, follows the JSON format defined for 
# RouteDecision class
route = RouteDecision.model_validate_json(route_resp.message.content)

selected_team = json.loads(route.model_dump_json())

# pre-selecting the tools based on the pre-LLM call which is using a smaller model
# this helps in reducing the processing for the main LLM and gives the main LLM a shortlisted list of tools

if selected_team["team"] == "scheduling":
    
    # if you remove `cancel_appointment` from the list below, it will cut-off the tool existence from the main LLM
    # this pre-LLM tool judge is really critical and should not miss any tools from your code
    tools_list = [get_clinic_hours, cancel_appointment]
else:
    tools_list = [check_refill_status]
    
print(f"Selected tools_list: {tools_list}")

for step in range(1, max_steps + 1):
    print(f"--- Agent Loop Step {step} ---")
    
    response = chat(
        model=MODEL_NAME,
        messages=messages,
        tools=tools_list,
        options={"temperature": 0, "num_predict": 200},
    )
    total_prompt_tokens += response.prompt_eval_count or 0
    total_completion_tokens += response.eval_count or 0

    messages.append(response.message)

    if not response.message.tool_calls:
        print("\n=== FINAL ANSWER ===")
        print(response.message.content.strip())
        finished = True
        break

    for tc in response.message.tool_calls:
        tool_name = tc.function.name
        tool_args = tc.function.arguments
        print(f" Model requested: {tool_name}({json.dumps(tool_args)})")
        
        func = available_tools.get(tool_name)
        
        if func is None:
            result = f"Error: tool `{tool_name}` is not allowed."
        else:
            try:
                SENSITIVITY_TOOLS = {"cancel_appointment"}
                if tool_name in SENSITIVITY_TOOLS:
                    
                    # this is how you take HITL approval from human and execute the tool based on y/n
                    approval = input(f"[APPRVOAL NEEDED] Run {tool_name}({tool_args})? (y/n):").strip().lower()
                    
                    # if user replies "n", then cancel this sensitive tool call and proceed with the remaining calls
                    if approval != "y":
                        result = f"Action cancelled by human reviewer; {tool_name} was NOT executed."
                        
                # handles all the tool calls which are not sensitive
                else:
                    result = func(**tool_args)
                
            except TypeError as err:
                result = f"Error calling `{tool_name}` with those arguments: {err}"
                
        print(f"Python ran tool -> {result}")
        
        messages.append({
            "role": "tool",
            "tool_name": tool_name,
            "content": str(result),
        })
        
latency_ms = round((time.perf_counter()-loop_start)*1000, 1)
print(f"\n [telemetry] model={MODEL_NAME} prompt_tokens={total_prompt_tokens} completion_tokens={total_completion_tokens} latency={latency_ms}")

if not finished:
    print("\n Stopped: reached max_steps without a final answer.")