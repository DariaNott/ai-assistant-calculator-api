from app.services.prompts import build_system_prompt


def test_build_system_prompt():
    prompt = build_system_prompt(
        ["add", "subtract", "multiply"]
    )

    assert "add, subtract, multiply" in prompt
    assert "{operations}" not in prompt
    assert "Use calculator tools for all calculations." in prompt