"""Task 1 - AI Student Utility App: Lecture Notes -> MCQ quiz (OpenRouter)."""
import os

import streamlit as st
from dotenv import load_dotenv
from openai import APIConnectionError, APIStatusError, OpenAI

load_dotenv()

MODEL = os.getenv("OPENROUTER_MODEL", "openrouter/free")
MIN_CHARS, MAX_CHARS = 30, 8000

SYSTEM_PROMPT = (
    "You are an expert academic tutor. Analyze the student's study notes and generate "
    "{n} multiple-choice questions with answers and detailed explanations.\n"
    "Constraint: Return the result in clean markdown. For each question give: the question, "
    "options (A-D), the correct answer, and a brief explanation. Only use facts from the notes."
)
USER_TEMPLATE = "Study notes:\n{student_notes}"


def validate_input(notes: str) -> str | None:
    """Return an error message, or None if the input is valid."""
    notes = (notes or "").strip()
    if not notes:
        return "Please paste some notes first - the input is empty."
    if len(notes) < MIN_CHARS:
        return f"Notes are too short ({len(notes)} chars). Please enter at least {MIN_CHARS} characters."
    if len(notes) > MAX_CHARS:
        return f"Notes are too long ({len(notes)} chars). Please keep them under {MAX_CHARS} characters."
    return None


def generate_quiz(notes: str, n_questions: int) -> str:
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set. Copy .env.example to .env and add your key.")
    # max_retries: the SDK automatically retries 429/5xx/timeouts with backoff
    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key, timeout=60, max_retries=3)
    resp = client.chat.completions.create(
        model=MODEL,
        temperature=0.4,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT.format(n=n_questions)},
            {"role": "user", "content": USER_TEMPLATE.format(student_notes=notes.strip())},
        ],
    )
    text = (resp.choices[0].message.content or "").strip() if resp.choices else ""
    if not text:
        raise ValueError("The model returned an empty response. Try again or pick another OPENROUTER_MODEL.")
    return text


st.set_page_config(page_title="Notes to Quiz", page_icon="📝")
st.title("📝 Lecture Notes → Quiz Generator")
st.caption("Paste your study notes and get a multiple-choice quiz with explanations.")

notes = st.text_area("Your study notes", height=250, placeholder="Paste lecture notes here...")
n_q = st.slider("Number of questions", 3, 10, 5)
st.caption(f"{len(notes.strip())} / {MAX_CHARS} characters")

if st.button("Generate quiz", type="primary"):
    error = validate_input(notes)
    if error:
        st.warning(error)
    else:
        try:
            with st.spinner("Writing your quiz..."):
                st.session_state["quiz"] = generate_quiz(notes, n_q)
        except APIStatusError as e:
            code = e.status_code
            if code == 429:
                st.error("Rate limit reached (free models have daily limits). Wait a bit or change OPENROUTER_MODEL.")
            elif code == 401:
                st.error("OpenRouter rejected the API key. Check OPENROUTER_API_KEY in your .env file.")
            elif code == 402:
                st.error("Not enough OpenRouter credits for this model. Use a ':free' model or openrouter/free.")
            elif code == 404:
                st.error("Model not found. Set OPENROUTER_MODEL in .env to an available model.")
            elif code >= 500:
                st.error("The model provider is busy (retried automatically). Try again in a moment.")
            else:
                st.error(f"OpenRouter returned an error ({code}). Please try again.")
        except APIConnectionError:
            st.error("Could not reach OpenRouter (network error or timeout). Check your connection and retry.")
        except (RuntimeError, ValueError) as e:
            st.error(str(e))
        except Exception as e:
            st.error(f"Unexpected error: {type(e).__name__}: {e}")

quiz = st.session_state.get("quiz")
if quiz:
    st.divider()
    st.markdown(quiz)
    st.download_button("⬇️ Download as .txt", quiz, file_name="quiz.txt", mime="text/plain")
    with st.expander("Copy raw text"):
        st.code(quiz, language="markdown")  # code blocks have a built-in copy button
