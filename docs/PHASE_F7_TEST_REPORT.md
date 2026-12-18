# Phase F7 Test Report

## Scope revision
F7 is now a Regression Coverage Consolidation and Verification Phase. Existing F1-F5 phase-specific tests are consolidated as coverage; F7 adds F6 startup-gating and index-validation tests.

## Test modules
- tests/unit/test_phase_f7_regression.py

## Behaviours covered
- validate_index malformed JSON, missing fields, fingerprint mismatch, embedding mismatch, valid JSON
- Streamlit startup gate blocks index_status on FAIL
- Resource cleanup owned store

## Commands and results
- pytest tests/unit/test_phase_f7_regression.py: 9 passed
- ruff check tests/unit/test_phase_f7_regression.py: all checks passed

## Known gaps
- No new integration tests added in this iteration.
- Repeated rerun bypass test not implemented.

## Platform limitations
- Streamlit tests run without ScriptRunContext.

## Protected artifacts
Untouched.
