# Contributing to Synthetic Silence

We operate on a strictly peer-reviewed, branch-based workflow to protect the scientific integrity of the `main` baseline.

## 1. Branch Strategy
- `main`: The stable, tested, verified research baseline. NEVER commit directly to `main`.
- `feature/<name>`: New infrastructure or system features.
- `research/<name>`: Novel models, mathematics, or data processing.
- `experiment/<name>`: Implementation and execution of a specific experiment.
- `fix/<name>`: Bug fixes and patches.

## 2. Commit Conventions
Use conventional commits (e.g., `feat:`, `fix:`, `chore:`, `docs:`, `test:`, `experiment:`).
Small, atomic, logically separated commits are required.

## 3. Pull Workflow
1. Pull the latest `main`.
2. Create your branch.
3. Push branch and open a Pull Request.

## 4. Testing Requirement
Every Pull Request must pass the entire `pytest` suite before it can be merged. If introducing new modeling, provide corresponding tests or validation checks.

## 5. Review & Merge Policy
A second researcher MUST review the code, verify the absence of hardcoded API keys/secrets, and confirm scientific validity before merging. Once merged, delete the remote branch.
