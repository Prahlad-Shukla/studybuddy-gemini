# utils/gemini_client.py
import os
import json
from google import genai
from google.genai import types
from dotenv import load_dotenv
import streamlit as st

_client = None

def get_client():
    """Return a singleton GenAI client instance."""
    global _client
    if _client is None:
        # Load .env locally (safe for local testing)
        load_dotenv()

        # ✅ Unified key lookup (works for both local + Streamlit Cloud)
        api_key = (
            os.getenv("GENAI_API_KEY")
            or os.getenv("GEMINI_API_KEY")
            or st.secrets.get("GENAI_API_KEY")
            or st.secrets.get("GEMINI_API_KEY")
        )

        # Defensive check
        if not api_key:
            st.error("❌ API key not found. Please set it in Streamlit Secrets or .env file.")
            st.stop()

        # Initialize Google GenAI client
        _client = genai.Client(api_key=api_key)
    return _client


def generate_study_notes(topic: str, style: str = "concise"):
    """Return a study guide as text."""
    client = get_client()
    prompt = (
        f"You are an expert college instructor. Produce a clear study guide for the topic:\n\n"
        f"Topic: {topic}\n\n"
        "Include: short intro, key definitions, step-by-step explanations, 2 examples, "
        "3 practice problems with solutions, and a 1-paragraph summary."
    )
    resp = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )
    return resp.text


def analyze_image(image_bytes: bytes, mime_type: str = "image/png"):
    """Analyze an image and explain or solve based on its contents."""
    client = get_client()
    image_part = types.Part.from_bytes(data=image_bytes, mime_type=mime_type)
    prompt = (
        "You are a helpful tutor. Analyze the attached image carefully. If the image "
        "contains a question, solve it step-by-step. If it's a diagram, explain it clearly."
    )
    resp = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=[prompt, image_part]
    )
    return resp.text


def generate_quiz(topic: str, n: int = 10):
    """Generate a 10-question quiz with explanations in JSON format."""
    client = get_client()
    schema = {
        "type": "array",
        "maxItems": n,
        "items": {
            "type": "object",
            "properties": {
                "question": {"type": "string"},
                "options": {"type": "array", "items": {"type": "string"}},
                "correct_option_index": {"type": "integer"},
                "explanation": {"type": "string"},
            },
            "required": ["question", "options", "correct_option_index"],
        },
    }

    prompt = (
        f"Generate {n} multiple-choice questions (4 options each) on '{topic}'. "
        "Include correct answer index and brief explanation for each."
    )

    try:
        resp = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=schema,
            ),
        )
        return json.loads(resp.text)
    except Exception:
        try:
            resp = client.models.generate_content(
                model="gemini-2.5-flash", contents=prompt
            )
            return resp.text
        except Exception as e:
            return f"Error generating quiz: {e}"
