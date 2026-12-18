from measured_rag.startup import run_startup_checks


def test_startup_checks_return_statuses():
    checks = run_startup_checks()
    assert checks
    assert all(check.status in {"PASS", "WARNING", "FAIL", "NOT APPLICABLE"} for check in checks)
    assert any(check.name == "python_version" for check in checks)