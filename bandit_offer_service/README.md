# Bandit Offer Service

A contextual bandit service for "next best offer" decisions using LinUCB.

## Features

- LinUCB policy implementation
- Persistence of policy state (A, b matrices)
- FastAPI endpoints:
  - `POST /next-offer`
  - `POST /feedback`
  - `POST /admin/reload-policy`

## Installation

```bash
pip install -e ".[dev]"
```

## Running locally

```bash
uvicorn api.main:app --reload
```

## Tests

```bash
pytest tests/ -v
```
