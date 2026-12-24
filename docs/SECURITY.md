# Security Architecture

> **Important Limitation:** This MVP implements **application-level defense-in-depth**, NOT a full operating-system sandbox. Do not run untrusted code or grant elevated privileges to the agent process.

## Default-Deny Policy (`src/local_agent/security/permissions.py`)

Every tool invocation is evaluated deterministically before execution:

1. **Emergency stop:** Active flag or presence of `storage/STOP` immediately denies all tool calls.
2. **Denied categories:** `DESTRUCTIVE_ACTION` and `SENSITIVE_DATA_ACCESS` are unconditionally denied.
3. **Path validation:** `WorkspacePathValidator` rejects empty paths, null bytes, NTFS alternate data streams, reserved Windows device names (`CON`, `PRN`, `AUX`, `NUL`, `COM1-9`, `LPT1-9`), `..` traversal, absolute escapes, symlinks, and Windows NTFS junctions/reparse points (`FILE_ATTRIBUTE_REPARSE_POINT`).
4. **Sensitive file blocking:** `SensitiveFileDetector` blocks `.env`, `*.pem`, `*.key`, SSH keys, credential/secret/cookie files, and browser databases.
5. **URL validation:** `URLValidator` allows only `http`/`https` and blocks loopback/private/link-local/metadata IPs by default (`allow_localhost_browser: false`).
6. **Dynamic human approval (`interrupt()`):**
   - Overwriting existing workspace files (`create_file` when file exists or `overwrite=True`).
   - Clicking submit/purchase/checkout/delete/login elements (`browser_click`).
   - Filling password/payment/email/account inputs (`browser_fill`).
7. **Command restriction:** `run_restricted_command` enforces a strict Pydantic `StrEnum` allowlist and invokes `subprocess.run(..., shell=False)`.
8. **Prompt injection mitigation:** External file/web text is wrapped in `<untrusted_data source="...">...</untrusted_data>` tags with closing-tag escaping and suspicious-pattern detection.
9. **Secret redaction:** `SecretRedactor` scrubs API keys, Bearer tokens, and sensitive dictionary keys before audit logging and approval display.
10. **Dedicated browser profile:** Playwright uses `storage/browser_profile` rather than any personal browser profile.

## Known Security Limitations

- Python executes with the launching user's OS privileges; no Windows Job Object, AppContainer, or VM isolation is applied.
- DNS rebinding after URL validation is mitigated only partially by post-redirect URL re-validation.
- Keyword/regex heuristics for submit/sensitive DOM elements and prompt injection are defense-in-depth aids, not formal guarantees.
- `run_restricted_command` with `run_tests` executes repository test code under the current user's privileges.
