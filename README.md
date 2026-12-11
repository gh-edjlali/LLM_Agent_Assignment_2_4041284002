# LLM Agent Assignment 2 — Personalized Children's Story

A three-agent solution using **Microsoft AutoGen AgentChat** and AvalAI's OpenAI-compatible API.

## Architecture / workflow

1. **Author** creates a first draft from the JSON child/story request.
2. **Editor** evaluates requirements, safety, age fit, coherence, and length. It returns `APPROVED` or actionable `REVISE` feedback.
3. **Author** revises based on feedback. There are at most **two author revision rounds** (three editor reviews including the initial review); the best available version is retained when the cap is reached.
4. **Storyteller** improves read-aloud flow while being instructed not to change approved plot/content.
5. **Editor** performs a final safety and fidelity audit. If it flags a problem and supplies `SAFE_VERSION:`, that version is used; otherwise the previously reviewed author story is the conservative fallback.
6. The program writes the required JSON contract and a trace log of agent messages.

This uses three independently configured `AssistantAgent` instances, sharing a model client, with actual outputs passed between agents and an explicit bounded Python orchestration loop.

## Requirements

- Python 3.10+
- AvalAI API key and an available model identifier compatible with your AvalAI account
- Internet access for API requests

## Install

### Windows (PowerShell)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:AVALAI_API_KEY="YOUR_KEY"
$env:AVALAI_BASE_URL="https://api.avalai.ir/v1"
$env:AVALAI_MODEL="gpt-4o-mini"
```

### macOS / Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export AVALAI_API_KEY="YOUR_KEY"
export AVALAI_BASE_URL="https://api.avalai.ir/v1"
export AVALAI_MODEL="gpt-4o-mini"
```

`AVALAI_MODEL` is a sample default only. Replace it with a model name currently enabled for your AvalAI account. Do not commit API keys. `.env.example` is a template, not a real credential file.

## Run

From the project root:
```bash
python main.py --input examples/input.json --output examples/output.json
```
Optional log path:
```bash
python main.py --input examples/input.json --output examples/output.json --log logs/run.json
```

CLI contract:
```bash
python main.py --input input.json --output output.json
```

Output keys are exactly `story_id`, `title`, `story`, `moral`, and `age_range`. The program's log records each agent's draft, reviews, revisions, narration and final audit. The default log may contain the generated story; treat it as potentially sensitive and do not store real children's identifying data.

## Input schema

See `examples/input.json`. Use fictional first names and do not provide surnames, addresses, phone numbers, school names, photos, or sensitive information about children.

## Project files

- `main.py`: CLI, model client, three-agent orchestration, bounded feedback, JSON output
- `prompts/`: separate system instructions for each role
- `examples/`: sample input
- `logs/`: runtime interaction trace (created on execution)
- `report.md`: architecture and limitations

## Important

The code has been syntax-checked, but a live AvalAI run requires a valid key and an account-enabled model. API compatibility, model availability, and provider-side rate limits can vary. If a provider model does not accept the selected parameters, adjust `AVALAI_MODEL` or client configuration to match the provider's current documentation.
