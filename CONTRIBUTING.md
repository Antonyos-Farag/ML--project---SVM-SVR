# Contributing

Thanks for your interest! This project is a learning-focused ML repository.

## Development setup

```bash
git clone https://github.com/Antonyos-Farag/ML--project---SVM-SVR.git
cd ML--project---SVM-SVR
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
```

## Workflow

1. Create a branch: `git checkout -b feature/your-feature`
2. Make your change, with tests where relevant.
3. Run the checks:
   ```bash
   pytest
   ruff check .
   ```
4. Commit with a clear message and open a pull request.

## Useful commands

| Command | Purpose |
|---|---|
| `make train` | Full training run |
| `make train-fast` | Quick 8,000-row training |
| `make tune` | Hyperparameter sweep |
| `make test` | Run the test suite |
| `make app` | Launch Streamlit demo |

## Guidelines

- Keep `src/config.py` as the single source of truth for constants.
- Every behavioural change needs a test.
- Keep notebooks clean; rebuild with `python scripts/build_notebook.py`.
- Write clear docstrings — this repo doubles as a teaching resource.