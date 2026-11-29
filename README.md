# ShadowFox AI Internship Projects (OpenRouter edition)
- `task1-beginner/` - Notes → Quiz generator (Streamlit)
- `task2-intermediate/` - Document Q&A (RAG with FAISS)
- `task3-advanced/` - Agentic RAG (FastAPI, LangGraph, FAISS, FlashRank, Docker)

All LLM calls go through OpenRouter's OpenAI-compatible API. Get a key at https://openrouter.ai/keys, then in each task folder:
`cp .env.example .env` and set `OPENROUTER_API_KEY` (and optionally `OPENROUTER_MODEL`).

## Choosing a model
- Default `openrouter/free` auto-picks a currently available free model (free models rotate often and have daily limits).
- For steadier results set a specific model, e.g. `OPENROUTER_MODEL=nvidia/nemotron-3.5-lightning:free`, or a cheap paid one.
- Task 3 makes ~3-4 LLM calls per question (rewrite, answer, grade), so use a fixed model rather than `openrouter/free` for consistent grading.

## Troubleshooting
- **401**: wrong key. **402**: model needs credits, use a `:free` one. **404**: model ID retired, change `OPENROUTER_MODEL`. **429**: free-tier limit, wait or switch model. **5xx**: provider busy; calls auto-retry 3 times.
- Edit `.env`, then for Task 3 run `docker compose up --build` again (`.env` overrides code defaults).
- **Task 2 torch/torchvision errors**: `conda create -n shadowfox python=3.11 -y && conda activate shadowfox && pip install -r requirements.txt`.
- **Docker permission denied (Linux)**: `sudo usermod -aG docker $USER`, then re-login (or use `sudo`).

## Live demo
- https://drive.google.com/file/d/1Y5LcpiO7p1Ax7_dneObcVwQZQa1Z9Xwm/view?usp=drivesdk
