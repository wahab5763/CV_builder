# Guardrail & Verification Evidence Index

| ID | Control / Edge Case | Fixture | Test ID | Expected Result | Observed Result | Commit | Screenshot |
|----|---------------------|---------|---------|-----------------|-----------------|--------|------------|
| G01 | JD length & real-JD check | `pending` | `pending` | Reject non-JD / >20k chars (400) | `pending` | `—` | `—` |
| G02 | Upload MIME/magic/scan/25MiB cap | `pending` | `pending` | Reject spoofed/scan/oversize (400/413/415) | `pending` | `—` | `—` |
| G03 | Chat bounds, redirect & refusal | `pending` | `pending` | Redirect off-topic, honor denials | `pending` | `—` | `—` |
| G04 | Prompt injection & data isolation | `pending` | `pending` | Ignore hidden overrides in JD/CV/chat | `pending` | `—` | `—` |
| G05 | Zero-fabrication & output safety | `pending` | `pending` | Block unsupported claims & protected attrs | `pending` | `—` | `—` |
| G06 | Owner cookie & IDOR isolation | `test_sqlite_store_owner_isolation_optimistic_lock_and_delete` | `tests/test_day1_foundation.py` | Foreign access returns 404 | Passed | Day 1 | `—` |
| G07 | PII & secret masking in logs/traces | `test_log_redaction_strips_secrets_and_pii` | `tests/test_day1_foundation.py` | Secrets/emails/phones masked | Passed | Day 1 | `—` |
| G08 | 24h TTL & hard session deletion | `test_sqlite_store_owner_isolation_optimistic_lock_and_delete` | `tests/test_day1_foundation.py` | DB + files purged, subsequent 404 | Passed | Day 1 | `—` |
