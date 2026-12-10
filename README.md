# AutoReview — Autonomous AI PR Code Reviewer

AutoReview is a single-pass LangGraph PR code reviewer powered by Azure AI Foundry (`Phi-4-mini-instruct`) with deterministic diff parsing, grounded line-numbered file context, pure-Python hallucination checks, and GitHub PR integration.

## Setup

1. Clone the repository:
   ```bash
   git clone <your-repo-url>
   cd kurapika
   ```

2. Create a `.env` file in the project root:
   ```env
   AZURE_AI_ENDPOINT=https://<your-resource>.services.ai.azure.com/openai/v1
   AZURE_AI_API_KEY=<your-azure-api-key>
   GITHUB_TOKEN=<your-github-pat>
   ```
   - `GITHUB_TOKEN` requires the `repo` scope for private repositories (or `public_repo` for public repositories).

## Installation

Create a virtual environment and install dependencies:
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

## Usage

### Local Mode (review local fixture)
```bash
python run.py --mode local
```

### GitHub Mode (fetch PR diff & post review comment)
```bash
python run.py --mode github --owner <org-or-user> --repo <repo-name> --pr-number <number>
```

## Docker Deployment

Build and run the container:
```bash
docker build -t autoreview:latest .
docker run --env-file .env autoreview:latest
```
