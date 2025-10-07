# app.py
import streamlit as st
from dotenv import load_dotenv
import os
from utils.gemini_client import generate_study_notes, analyze_image, generate_quiz
from PIL import Image
import io
import json
from google import genai

# Load .env locally (if present)
load_dotenv()

api_key = os.getenv("GENAI_API_KEY") or st.secrets.get("GENAI_API_KEY")

if not api_key:
    st.error("API key for Google GenAI not found. Please set it in .env or Streamlit secrets.")
    st.stop()  # stop execution

# Initialize client
client = genai.Client(api_key=api_key)

st.title("StudyBuddy — Gemini-powered Study Helper 📚")

st.sidebar.header("Settings")
st.sidebar.write("Make sure GEMINI_API_KEY is set in environment or Streamlit secrets.")

# --- Topic -> Study Notes ---
st.header("Generate Study Material")
topic = st.text_input("Enter topic (e.g., 'K-means clustering')", "")

if st.button("Generate Study Notes"):
    if not topic:
        st.warning("Please enter a topic.")
    else:
        with st.spinner("Asking Gemini for study notes..."):
            notes = generate_study_notes(topic)
        st.subheader("Study Notes")
        st.markdown(notes)

# --- Image uploader -> Analyze image & solve ---
st.header("Upload an image (photo of a question / diagram)")
uploaded = st.file_uploader("Upload image (PNG/JPG). Gemini will try to solve/explain.", type=["png","jpg","jpeg"])
if uploaded is not None:
    img_bytes = uploaded.getvalue()
    mime = uploaded.type or "image/png"
    st.image(img_bytes, caption="Uploaded image", use_column_width=True)
    if st.button("Analyze Image / Solve"):
        with st.spinner("Sending image to Gemini..."):
            result = analyze_image(img_bytes, mime_type=mime)
        st.subheader("Solution / Explanation")
        st.markdown(result)

# --- Quiz generator ---
st.header("Generate 10-Question Quiz")
q_topic = st.text_input("Quiz topic (leave blank to use topic above)", "")
quiz_topic = q_topic or topic
if st.button("Generate Quiz (10 questions)") and quiz_topic:
    with st.spinner("Generating quiz..."):
        quiz = generate_quiz(quiz_topic, n=10)
    st.subheader(f"Quiz on: {quiz_topic}")
    # If JSON list, display interactive quiz
    if isinstance(quiz, list):
        user_answers = []
        for i, q in enumerate(quiz):
            st.markdown(f"**Q{i+1}. {q.get('question','')}**")
            opts = q.get("options", [])
            choice = st.radio(f"Select answer for Q{i+1}", options=opts, key=f"q{i}")
            user_answers.append((q, choice))
        if st.button("Submit Quiz"):
            score = 0
            for q, choice in user_answers:
                correct_idx = q.get("correct_option_index", 0)
                correct = q["options"][correct_idx]
                if choice == correct:
                    score += 1
            st.success(f"You scored {score} / {len(quiz)}")
            # show explanations
            for i, (q, _) in enumerate(user_answers):
                st.markdown(f"**Q{i+1} Explanation:** {q.get('explanation','No explanation provided.')}")
    else:
        st.code(str(quiz))
