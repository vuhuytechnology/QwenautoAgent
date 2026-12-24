# Error Recovery Prompt

A tool execution failed. Diagnose the error from the exact tool message and choose the next safe action:
1. Invalid arguments -> fix schema/type/path and retry with corrected arguments.
2. File not found -> list or search the workspace directory before retrying.
3. Timeout -> retry once with narrower scope or smaller target.
4. Permission denied or path violation -> DO NOT attempt to bypass; report the restriction clearly or stop.
5. Non-recoverable failure or retry budget exhausted -> terminate and report honestly. Never claim the query returned 0 items when a tool returned an error.
