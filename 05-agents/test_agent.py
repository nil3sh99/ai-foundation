# run: pip install pytest && pytest -v to install the required pytest modules

from types import SimpleNamespace
from unittest.mock import patch
from agent_testable import run_agent

def test_agent_calls_hours_tool():
    # Fake call #1: model asks for get_clinic_hours("Saturday")
    
    # Think of each nested SimpleNamespace(...) as matching one dot in your loop:
    fake_tc = SimpleNamespace(
        function=SimpleNamespace(
            name="get_clinic_hours", arguments={"day": "Saturday"}
            )
        )
    
    turn_1 = SimpleNamespace(
        message=SimpleNamespace(tool_calls=[fake_tc], content="")
        )
    
    # Fale call#2: model sees the real tool result and writes the final reply
    turn_2 = SimpleNamespace(
        message=SimpleNamespace(tool_calls=None, content="We are open Saturday 9 AM to 1 PM.")
        )
    
    # side_effect=[turn_1, turn_2] simply turns your mocked chat() into a 2-card dispenser
    # Passing side_effect=[turn_1, turn_2] tells the fake chat() 
    # to hand back turn_1 on the 1st call 
    # and turn_2 on the 2nd call—just like a real 2-turn conversation with Ollama.
    with patch("agent_testable.chat", side_effect=[turn_1, turn_2]) as mock_chat:
        
        # this is how you simply call the function from other file that you want to test
        answer = run_agent("Are you open on Saturday?")
        
        # check 1: Final returned string matches turn_2 content above
        assert answer == "We are open Saturday 9 AM to 1 PM."
        
        # check 2: Agent looped exactly twice (tool request -> final answer)
        assert mock_chat.call_count == 2
        
        # check 3: Your real get_clinic_hours() ran and appended its output as a tool message
        sent_messages = mock_chat.call_args.kwargs["messages"]
        tool_messages = [
            m for m in sent_messages
            if isinstance(m, dict) and m.get("role") == "tool"
        ]
        
        assert len(tool_messages) == 1
        assert tool_messages[0]["tool_name"] == "get_clinic_hours"
        assert "9:00 AM to 1:00 PM" in tool_messages[0]["content"]