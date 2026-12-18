# Phase 1 Security Controls

- Secrets redacted via measured_rag.security.redact_sensitive_text.
- Path containment via safe_path_within.
- Startup validation prevents unsafe index loading.
- .env excluded; .env.example placeholders only.
- No hardcoded secrets.
- Security regression tests in tests/unit/test_phase_f2_security.py.