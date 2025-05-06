#!/usr/bin/env python3
"""
Setup a staged linting approach for Python projects.
"""
import argparse
import os
import shutil
import subprocess

TEMPLATES_DIR = os.path.join(os.path.dirname(__file__), "linting_templates")


def setup_linting(project_path, create_github_actions=True):
    """Set up staged linting for a Python project."""
    if not os.path.exists(project_path):
        os.makedirs(project_path)

    # Create templates directory if not exists
    if not os.path.exists(TEMPLATES_DIR):
        os.makedirs(TEMPLATES_DIR)

    # Copy pre-commit config
    with open(os.path.join(project_path, ".pre-commit-config.yaml"), "w") as f:
        f.write(
            """repos:
-   repo: https://github.com/pre-commit/pre-commit-hooks
    rev: v4.4.0
    hooks:
    -   id: trailing-whitespace
    -   id: end-of-file-fixer
    -   id: check-yaml
    -   id: check-added-large-files

-   repo: https://github.com/pycqa/isort
    rev: 5.12.0
    hooks:
    -   id: isort
        args: ["--profile", "black"]

-   repo: local
    hooks:
    -   id: pylint-errors-only
        name: pylint (errors only)
        entry: pylint
        language: system
        types: [python]
        args: [
            "--errors-only",
            "--disable=import-error",
            "--disable=E0401",
            "--rcfile=.pylintrc"
        ]

-   repo: https://github.com/psf/black
    rev: 23.3.0
    hooks:
    -   id: black
        args: [--line-length=120]
"""
        )

    # Create main pylintrc
    with open(os.path.join(project_path, ".pylintrc"), "w") as f:
        f.write(
            """[MASTER]
py-version = 3.8
jobs = 0
ignore=CVS,venv,.git,.vscode,__pycache__
persistent=yes

[MESSAGES CONTROL]
disable=
    raw-checker-failed,
    bad-inline-option,
    locally-disabled,
    file-ignored,
    suppressed-message,
    useless-suppression,
    deprecated-pragma,
    use-symbolic-message-instead,
    missing-module-docstring,
    missing-class-docstring,
    missing-function-docstring,
    import-error,
    wrong-import-order,
    wrong-import-position,
    wildcard-import,
    unused-wildcard-import,
    too-many-arguments,
    line-too-long

[REPORTS]
output-format=colorized
reports=yes
evaluation=10.0 - ((float(5 * error + warning + refactor + convention) / statement) * 10)

[FORMAT]
max-line-length=120
"""
        )

    # Create isort.cfg
    with open(os.path.join(project_path, "isort.cfg"), "w") as f:
        f.write(
            """[settings]
profile=black
line_length=120
multi_line_output=3
include_trailing_comma=True
force_grid_wrap=0
use_parentheses=True
ensure_newline_before_comments=True
"""
        )

    # Create GitHub Actions workflow files
    if create_github_actions:
        github_dir = os.path.join(project_path, ".github", "workflows")
        if not os.path.exists(github_dir):
            os.makedirs(github_dir)

        # Fast lint workflow
        with open(os.path.join(github_dir, "fast-lint.yml"), "w") as f:
            f.write(
                """name: Fast Lint

on:
  pull_request:
    branches: [ main, develop ]
  push:
    branches: [ main, develop ]

jobs:
  lint:
    runs-on: ubuntu-latest
    steps:
    - uses: actions/checkout@v3
    - name: Set up Python
      uses: actions/setup-python@v4
      with:
        python-version: '3.10'
    - name: Install dependencies
      run: |
        python -m pip install --upgrade pip
        pip install pylint
        if [ -f requirements.txt ]; then pip install -r requirements.txt; fi

    - name: Quick syntax check
      run: |
        python -m compileall .

    - name: Check for critical errors
      run: |
        pylint --errors-only --disable=import-error,no-name-in-module app/

    - name: Check only modified files for warnings
      if: github.event_name == 'pull_request'
      run: |
        FILES=$(git diff --name-only origin/${{ github.base_ref }} | grep -E '\\.py$')
        if [ -n "$FILES" ]; then
          echo "Checking files: $FILES"
          pylint --disable=duplicate-code,import-error,no-name-in-module $FILES || true
        else
          echo "No Python files changed"
        fi
"""
            )

        # Full lint workflow
        with open(os.path.join(github_dir, "full-lint.yml"), "w") as f:
            f.write(
                """name: Full Lint

on:
  schedule:
    # Run at 2 AM UTC every day
    - cron: '0 2 * * *'
  workflow_dispatch:  # Allow manual triggers

jobs:
  lint:
    runs-on: ubuntu-latest
    steps:
    - uses: actions/checkout@v3
    - name: Set up Python
      uses: actions/setup-python@v4
      with:
        python-version: '3.10'
    - name: Install dependencies
      run: |
        python -m pip install --upgrade pip
        pip install pylint mypy black isort
        if [ -f requirements.txt ]; then pip install -r requirements.txt; fi

    - name: Run isort check
      run: |
        isort --check --profile black app/
      continue-on-error: true

    - name: Run black check
      run: |
        black --check --line-length=120 app/
      continue-on-error: true

    - name: Run full pylint check
      run: |
        mkdir -p reports
        pylint --output-format=parseable --disable=import-error,no-name-in-module app/ > reports/pylint.txt || true

    - name: Run mypy type checking
      run: |
        mypy app/ --ignore-missing-imports > reports/mypy.txt || true

    - name: Upload lint reports
      uses: actions/upload-artifact@v3
      with:
        name: lint-reports
        path: reports/

    - name: Summarize results
      run: |
        echo "Pylint score:"
        grep "Your code has been rated" reports/pylint.txt || echo "Pylint score not found"
"""
            )

    # Install pre-commit
    try:
        subprocess.run(["pip", "install", "pre-commit"], check=True)
        os.chdir(project_path)
        subprocess.run(["pre-commit", "install"], check=True)
        print("✅ Pre-commit hooks installed successfully!")
    except subprocess.CalledProcessError:
        print(
            "⚠️ Failed to install pre-commit hooks automatically. Please run 'pip install pre-commit && pre-commit install'"
        )

    print("\n✅ Staged linting setup complete!")
    print("- Pre-commit hooks for fast checks during development")
    if create_github_actions:
        print("- GitHub Actions workflows for CI/CD:")
        print("  - Fast linting for PR validation")
        print("  - Full linting on schedule")

    print("\nNext steps:")
    print("1. Adjust the configurations to match your project's needs")
    print("2. Commit the configuration files to your repository")
    print("3. Make sure all developers install pre-commit hooks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Set up staged linting for Python projects")
    parser.add_argument("--path", default=".", help="Path to the project")
    parser.add_argument("--no-github-actions", action="store_true", help="Skip creating GitHub Actions workflows")
    args = parser.parse_args()

    setup_linting(args.path, not args.no_github_actions)
