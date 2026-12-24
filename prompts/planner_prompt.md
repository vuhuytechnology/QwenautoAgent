# Task Planner Prompt

Create a short, concrete execution plan (1 to 5 steps) to fulfill the user request using only the available tool categories.

Return strictly a JSON object matching this schema:
```json
{
  "steps": [
    {
      "step_id": 1,
      "description": "Concrete action to perform",
      "category": "filesystem|browser|terminal|desktop|mcp|general",
      "success_criteria": "Observable outcome that proves completion"
    }
  ]
}
```

Rules:
- Keep steps minimal and ordered.
- Do not invent tools outside the available categories.
- Never include destructive operations or secret access.
