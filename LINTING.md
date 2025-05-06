# Code Quality Guidelines

This project implements a staged approach to code quality checks:

## Developer Tools (Local)

- **Pre-commit hooks**: Fast checks run before each commit
  - Formatting (trailing whitespace, file endings)
  - Critical errors only
  - Run automatically when you commit

To set up:
```bash
pip install pre-commit
pre-commit install
