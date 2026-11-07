# Task 1 - Notes to Quiz Generator

Streamlit app that turns study notes into a multiple-choice quiz using the OpenRouter API.

## Run
```bash
cd task1-beginner
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # add your key from https://openrouter.ai/keys
streamlit run app.py
```

## Design
- **Prompt template**: system prompt (tutor role + output constraints) separate from user input `{student_notes}`.
- **Validation**: empty input, minimum 30 chars, maximum 8000 chars.
- **Error handling**: `try/except` around the API call for rate limits (429), bad key (401/403), timeouts, network failures and empty responses.
- **Output**: rendered markdown, download as `.txt`, copy via code block.
