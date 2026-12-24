# Context Summarization Prompt

Summarize completed agent progress compactly for a small-context local LLM.

Preserve:
- Original user goal.
- Completed plan steps and verified facts.
- Created/modified artifact IDs and paths.
- Unresolved errors or denials.

Drop:
- Raw webpage HTML, long file dumps, repeated tool schemas, and verbose diagnostics.
