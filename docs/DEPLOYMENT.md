# Deployment and startup readiness

## Installation

Supported Python version: 3.11 or newer.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,ui]"
```

## Configuration

Copy `.env.example` to `.env` and adjust values. Do not commit secrets.

Required runtime resources:

- A configured NIST-only index path.
- A compatible embedding configuration.

## Running

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

## Startup diagnostics

```powershell
.\.venv\Scripts\python.exe scripts/startup_check.py
```

## Limitations

This is a local-first application. It has not been validated for multi-user production, horizontal scaling, high availability, or production security certification.