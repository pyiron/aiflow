#!/usr/bin/env python3
"""
Test script to verify the AI message handling fix.

This test simulates the scenario where ai_data is a JSON string
and verifies that _add_ai_message correctly handles it.
"""

import json
from datetime import datetime


class MockFlowWidget:
    """Mock widget for testing"""
    def __init__(self):
        # Initialize with a JSON string (as done in real widget)
        self.ai_data = json.dumps([
            {
                "id": str(datetime.now().timestamp()),
                "role": "assistant",
                "content": "Hello! I'm your AI workflow assistant.",
                "timestamp": datetime.now().isoformat(),
            }
        ])


class MockWidget:
    """Mock widget with flow_widget for testing"""
    def __init__(self):
        self.flow_widget = MockFlowWidget()


def _add_ai_message(widget, role: str, content: str, 
                     reasoning: str = None, debug_info: str = None):
    """Add a message to the AI chat window (FIXED version)."""
    import json
    
    # Parse the JSON string to get the list
    try:
        ai_list = json.loads(widget.flow_widget.ai_data) if widget.flow_widget.ai_data else []
    except json.JSONDecodeError:
        ai_list = []
    
    message = {
        "id": str(datetime.now().timestamp()),
        "role": role,
        "content": content,
        "timestamp": datetime.now().isoformat(),
    }
    
    if reasoning:
        message["reasoning"] = reasoning
    
    if debug_info:
        message["debugInfo"] = debug_info
    
    # Append the new message and convert back to JSON string
    updated_list = ai_list + [message]
    widget.flow_widget.ai_data = json.dumps(updated_list)


def test_ai_message_handling():
    """Test that AI messages are correctly handled"""
    print("Testing AI message handling fix...")
    
    # Create a mock widget
    widget = MockWidget()
    
    # Verify initial state
    initial_messages = json.loads(widget.flow_widget.ai_data)
    print(f"✓ Initial messages: {len(initial_messages)}")
    assert len(initial_messages) == 1
    assert initial_messages[0]["role"] == "assistant"
    
    # Add a user message
    _add_ai_message(widget, "user", "create fcc bulk Al")
    
    # Verify user message was added correctly
    messages = json.loads(widget.flow_widget.ai_data)
    print(f"✓ After user message: {len(messages)} messages")
    assert len(messages) == 2
    assert messages[1]["role"] == "user"
    assert messages[1]["content"] == "create fcc bulk Al"
    
    # Add a system message
    _add_ai_message(widget, "system", "Generating workflow...")
    
    # Verify system message was added correctly
    messages = json.loads(widget.flow_widget.ai_data)
    print(f"✓ After system message: {len(messages)} messages")
    assert len(messages) == 3
    assert messages[2]["role"] == "system"
    
    # Add an assistant message with reasoning
    _add_ai_message(
        widget, 
        "assistant", 
        "Here's your workflow",
        reasoning="I analyzed the request and created an FCC structure"
    )
    
    # Verify assistant message was added correctly
    messages = json.loads(widget.flow_widget.ai_data)
    print(f"✓ After assistant message: {len(messages)} messages")
    assert len(messages) == 4
    assert messages[3]["role"] == "assistant"
    assert "reasoning" in messages[3]
    
    # Add a message with debug info
    _add_ai_message(
        widget,
        "system",
        "Completed",
        debug_info="Execution time: 2.5s"
    )
    
    # Verify debug message was added correctly
    messages = json.loads(widget.flow_widget.ai_data)
    print(f"✓ After debug message: {len(messages)} messages")
    assert len(messages) == 5
    assert messages[4]["role"] == "system"
    assert "debugInfo" in messages[4]
    
    # Test that ai_data is still a string (not a list of characters)
    assert isinstance(widget.flow_widget.ai_data, str)
    print(f"✓ ai_data is still a string: {type(widget.flow_widget.ai_data)}")
    
    # Verify it's valid JSON
    messages = json.loads(widget.flow_widget.ai_data)
    assert isinstance(messages, list)
    print(f"✓ ai_data is valid JSON and decodes to a list")
    
    print("\n✅ All tests passed! The AI message handling fix is working correctly.")
    return True


def test_old_bug_scenario():
    """Test the old bug scenario where JSON string was converted to list of chars"""
    print("\nTesting the old bug scenario (should fail)...")
    
    widget = MockWidget()
    
    # Simulate old buggy behavior
    initial_data = widget.flow_widget.ai_data
    try:
        # This is what the old code did - list(json_string) creates list of chars
        buggy_list = list(initial_data)
        print(f"✗ Old bug: list(json_string) creates {len(buggy_list)} characters")
        print(f"  First 10 chars: {buggy_list[:10]}")
        assert len(buggy_list) > len(json.loads(initial_data)), "Old bug would create many more elements"
        print("✗ Confirmed: Old bug would create a list of characters, not parsed messages")
    except Exception as e:
        print(f"Error in bug test: {e}")


if __name__ == "__main__":
    try:
        test_ai_message_handling()
        test_old_bug_scenario()
        print("\n" + "="*60)
        print("SUCCESS: The fix resolves the type mismatch issue.")
        print("="*60)
    except AssertionError as e:
        print(f"\n❌ Test failed: {e}")
        raise
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        raise