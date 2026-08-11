# Second Device Setup Guide

Welcome! If you are the research partner setting up Synthetic Silence on your machine for the first time, follow these beginner-friendly steps to mirror the environment perfectly.

## 1. Prerequisites
Ensure you have the following installed on your machine:
- Git
- Python (3.13+)
- `uv` (fast Python package manager: `curl -LsSf https://astral.sh/uv/install.sh | sh`)

## 2. Clone the Repository
Open your terminal and clone the GitHub repository:
```bash
git clone https://github.com/thrilokmanjunath/Synthetic_Silence.git
cd Synthetic_Silence
```

## 3. Create the Environment
We use `uv` to maintain strict dependency control without bloat.
```bash
uv venv
source .venv/bin/activate
uv pip install -e ".[dev]"
```

## 4. Verify the Baseline
Ensure your machine matches the verified Phase A0 baseline by running the test suite:
```bash
uv run pytest tests/
```
If you see a green passing test suite, your environment is perfect.

## 5. Configure Secrets (Optional for offline testing)
If you intend to run live asynchronous queries against Gemini or OpenAI, you must set up your local secrets. **Do not commit this file!**
```bash
cp .env.example .env
# Edit .env with your favorite text editor to add GEMINI_API_KEY
```

## 6. Start Working
Create a new branch for your specific task:
```bash
git checkout -b research/my-first-contribution
```

*(For further details on how to commit and open Pull Requests, read [COLLABORATION.md](COLLABORATION.md)).*
