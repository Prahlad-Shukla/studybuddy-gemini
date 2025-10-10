# utils/gemini_client.py
import os
import json
from google import genai
from google.genai import types
import streamlit as st



_client = None
def get_client():
    global _client
    if _client is None:
        api_key = os.getenv("GEMINI_API_KEY")
        api_key = st.secrets["GENAI_API_KEY"]# set in .env or platform secrets
        _client = genai.Client(api_key=api_key)
        client = genai.Client(api_key=api_key)
    return _client

def generate_study_notes(topic: str, style: str = "concise"):
    """Return a study guide as text."""
    client = get_client()
    prompt = (
        f"You are an expert college instructor. Produce a clear study guide for the topic:\n\n"
        f"Topic: {topic}\n\n"
        "Include: short intro, key definitions, step-by-step explanations, 2 examples, 3 practice problems with solutions, and a 1-paragraph summary."
    )
    resp = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )
    return resp.text

def analyze_image(image_bytes: bytes, mime_type: str = "image/png"):
    """
    Send an image inline to Gemini and ask for step-by-step solutions or explanation.
    For small files: use 'types.Part.from_bytes'
    """
    client = get_client()
    image_part = types.Part.from_bytes(data=image_bytes, mime_type=mime_type)
    prompt = (
        "You are a helpful tutor. Analyze the attached image carefully. If the image "
        "contains a problem or math/physics question, provide a step-by-step solution. "
        "If it's a diagram, explain key components and how a student should study it."
    )
    resp = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=[prompt, image_part]
    )
    return resp.text

def generate_quiz(topic: str, n: int = 10):
    """Try to get structured JSON output (array of questions). Falls back to text."""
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
                "explanation": {"type": "string"}
            },
            "required": ["question", "options", "correct_option_index"]
        }
    }
    prompt = f"Generate {n} multiple-choice questions (4 options each) on the topic: '{topic}'. Keep options short. Provide a short explanation for each correct answer."
    try:
        resp = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=schema,
            )
        )
        # response.text should contain JSON if schema worked
        return json.loads(resp.text)
    except Exception:
        # Fallback: return raw text so front-end can parse or display it.
        try:
            resp = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
            return resp.text
        except Exception as e:
            return f"Error generating quiz: {e}"
