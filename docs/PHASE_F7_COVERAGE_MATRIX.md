# Phase F7 Coverage Matrix

| Phase | Behaviour | Test file | Exact test function | Evidence | Result | Gap |
|---|---|---|---|---|---|---|
| F6 | validate_index malformed JSON | tests/unit/test_phase_f7_regression.py | test_validate_index_malformed_json | FAIL status | DIRECT | None |
| F6 | validate_index missing fields | tests/unit/test_phase_f7_regression.py | test_validate_index_missing_required_fields | FAIL status | DIRECT | None |
| F6 | validate_index fingerprint mismatch | tests/unit/test_phase_f7_regression.py | test_validate_index_fingerprint_mismatch | FAIL status | DIRECT | None |
| F6 | validate_index embedding mismatch | tests/unit/test_phase_f7_regression.py | test_validate_index_embedding_mismatch | FAIL status | DIRECT | None |
| F6 | validate_index valid | tests/unit/test_phase_f7_regression.py | test_validate_index_valid_json | PASS/WARNING only | DIRECT | None |
| F6 | startup gate blocks index_status | tests/unit/test_phase_f7_regression.py | test_startup_gate_blocks_index_status | index_status not called | DIRECT | None |
| F4 | owned store cleanup | tests/unit/test_phase_f7_regression.py | test_resource_cleanup_owned_store | close called once | DIRECT | None |
| F1 | config validation | tests/unit/test_phase_f1_config_validation.py | (existing) | asserted | DIRECT | None |
| F2 | security | tests/unit/test_phase_f2_security.py | (existing) | asserted | DIRECT | None |
| F3 | observability | tests/unit/test_phase_f3_observability.py | (existing) | asserted | DIRECT | None |
| F4 | lifecycle | tests/unit/test_phase_f4_lifecycle.py | (existing) | asserted | DIRECT | None |
| F5 | performance | tests/unit/test_phase_f5_measurement.py | (existing) | asserted | DIRECT | None |
