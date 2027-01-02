import os 
import json
import questionary
from ollama import chat

MODEL_NAME = os.getenv("MODEL_NAME", "llama3.1:latest")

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

available_tools = {
    "get_clinic_hours": get_clinic_hours,
    "check_refill_status": check_refill_status,
    "cancel_appointment": cancel_appointment,
}


def run_agent(question:str) -> str:
# --- STEP 4: Setup the question, conversation and loop safety cap ---

# Ask a 2-part question to see if model pick both tools in one-run
# question = "Are you open on Saturday, and is my ibuprofin refill ready?"
# question = "Say hello in one friendly sentence."

# notice how I put the wrong spelling on purpose for day
# question = "Is the clinic open on Sundary, and what about amoxicillin?"

# --- Stretch 2 question and testing for HITL ---
    # question = "Are you open on Sundays, and Please cancel appointment APT-104."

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

    print(f"=== USER QUESTION ===\n{question}\n")

    # --- STEP 5: Run the 5-step agent loop ---
    for step in range(1, max_steps + 1):
        print(f"--- Agent Loop Step {step} ---")
        
        response = chat(
            model=MODEL_NAME,
            messages=messages,
            tools=tools_list,
            options={"temperature": 0, "num_predict": 200},
        )

        messages.append(response.message)

        if not response.message.tool_calls:
            print("\n=== FINAL ANSWER ===")
            print(response.message.content.strip())
            return response.message.content.strip()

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
                        else:
                            result = func(**tool_args)
                            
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
            
    return "Stopped: reached max_steps without a final answer."
         
        
if __name__=="__main__":
    question = "Are you open on Sundays, and Please cancel appointment APT-104."