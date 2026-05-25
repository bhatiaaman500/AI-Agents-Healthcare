"""
app.py — AI Agents to Empower Doctors
======================================
A multi-agent healthcare assistant built with CrewAI and Streamlit.
Agents collaborate to analyze symptoms and recommend treatment plans.

Run:
    streamlit run app.py
"""

import os
import base64
import streamlit as st
from io import BytesIO
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, Process
from crewai_tools import ScrapeWebsiteTool, SerperDevTool
from langchain_openai import ChatOpenAI
from docx import Document

# ---------------------------------------------------------------------------
# Load Environment Variables
# ---------------------------------------------------------------------------
load_dotenv()

# Validate API keys on startup
if not os.getenv("OPENAI_API_KEY"):
    st.error("❌ OPENAI_API_KEY missing from .env file")
    st.stop()
if not os.getenv("SERPER_API_KEY"):
    st.error("❌ SERPER_API_KEY missing from .env file")
    st.stop()


# ---------------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------------
def generate_docx(result: str) -> BytesIO:
    """
    Generate a DOCX file from the diagnosis result.

    Args:
        result: Plain text result from CrewAI agents.

    Returns:
        BytesIO object containing the DOCX file.
    """
    doc = Document()
    doc.add_heading("Healthcare Diagnosis and Treatment Recommendations", 0)
    doc.add_paragraph(result)
    bio = BytesIO()
    doc.save(bio)
    bio.seek(0)
    return bio


def get_download_link(bio: BytesIO, filename: str) -> str:
    """
    Generate an HTML download link for a DOCX file.

    Args:
        bio:      BytesIO object containing the DOCX file.
        filename: Name for the downloaded file.

    Returns:
        HTML anchor tag string for download.
    """
    b64 = base64.b64encode(bio.read()).decode()
    return (
        f'<a href="data:application/vnd.openxmlformats-officedocument'
        f'.wordprocessingml.document;base64,{b64}" download="{filename}">'
        f"📄 Download Diagnosis and Treatment Plan</a>"
    )


# ---------------------------------------------------------------------------
# Cache Crew — prevents rebuilding agents on every Streamlit rerun
# ---------------------------------------------------------------------------
@st.cache_resource
def load_crew():
    """
    Initialize and cache the CrewAI agents and crew.
    Runs only once per session.

    Returns:
        Crew: Configured CrewAI crew instance.
    """
    # Tools
    search_tool = SerperDevTool()
    scrape_tool = ScrapeWebsiteTool()

    # LLM — gpt-4o-mini is cheaper and more capable than gpt-3.5-turbo-16k
    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0.1,
        max_tokens=8000,
    )

    # ── Agents ────────────────────────────────────────────────────────────
    diagnostician = Agent(
        role="Medical Diagnostician",
        goal="Analyze patient symptoms and medical history to provide a preliminary diagnosis.",
        backstory=(
            "This agent specializes in diagnosing medical conditions based on "
            "patient-reported symptoms and medical history. It uses advanced "
            "algorithms and medical knowledge to identify potential health issues."
        ),
        verbose=True,
        allow_delegation=False,
        tools=[search_tool, scrape_tool],
        llm=llm,
    )

    treatment_advisor = Agent(
        role="Treatment Advisor",
        goal="Recommend appropriate treatment plans based on the diagnosis provided by the Medical Diagnostician.",
        backstory=(
            "This agent specializes in creating treatment plans tailored to "
            "individual patient needs. It considers the diagnosis, patient history, "
            "and current best practices in medicine to recommend effective treatments."
        ),
        verbose=True,
        allow_delegation=False,
        tools=[search_tool, scrape_tool],
        llm=llm,
    )

    # ── Tasks ─────────────────────────────────────────────────────────────
    diagnose_task = Task(
        description=(
            "The patient is a {age} year old {gender}.\n"
            "1. Analyze the patient's symptoms ({symptoms}) and medical history ({medical_history}).\n"
            "2. Provide a preliminary diagnosis with possible conditions.\n"
            "3. Limit the diagnosis to the most likely conditions."
        ),
        expected_output="A preliminary diagnosis with a list of possible conditions.",
        agent=diagnostician,
    )

    treatment_task = Task(
        description=(
            "The patient is a {age} year old {gender}.\n"
            "1. Based on the diagnosis, recommend appropriate treatment plans step by step.\n"
            "2. Consider the patient's medical history ({medical_history}) and symptoms ({symptoms}).\n"
            "3. Provide detailed treatment recommendations including medications, "
            "lifestyle changes, and follow-up care."
        ),
        expected_output="A comprehensive treatment plan tailored to the patient's needs.",
        agent=treatment_advisor,
    )

    # ── Crew ──────────────────────────────────────────────────────────────
    crew = Crew(
        agents=[diagnostician, treatment_advisor],
        tasks=[diagnose_task, treatment_task],
        verbose=True,
    )

    return crew


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Healthcare Assistant",
    page_icon="🏥",
    layout="wide",
)

# Title
st.title("🏥 AI Agents to Empower Doctors")
st.markdown("Powered by **CrewAI** · **OpenAI GPT-4o** · **Real-time Web Search**")

# Medical disclaimer
st.warning(
    "⚠️ **Disclaimer:** This tool is for informational purposes only "
    "and does not replace professional medical advice, diagnosis, or treatment. "
    "Always consult a qualified healthcare provider."
)

st.divider()

# ── Input Form ────────────────────────────────────────────────────────────
col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Select Gender", ("Male", "Female", "Other"))
    age    = st.number_input("Enter Age", min_value=0, max_value=120, value=25)

with col2:
    symptoms        = st.text_area("Enter Symptoms",       placeholder="e.g., fever, cough, headache", height=100)
    medical_history = st.text_area("Enter Medical History", placeholder="e.g., diabetes, hypertension", height=100)

st.divider()

# ── Run Button ────────────────────────────────────────────────────────────
if st.button("🔍 Get Diagnosis and Treatment Plan", use_container_width=True):

    # Input validation
    if not symptoms.strip():
        st.warning("⚠️ Please enter at least one symptom before proceeding.")
        st.stop()
    if not medical_history.strip():
        st.warning("⚠️ Please enter medical history (or type 'None' if not applicable).")
        st.stop()

    # Run agents
    with st.spinner("🤖 AI Agents are analyzing... this may take a minute..."):
        try:
            crew   = load_crew()
            result = crew.kickoff(
                inputs={
                    "age":             str(age),
                    "gender":          gender,
                    "symptoms":        symptoms,
                    "medical_history": medical_history,
                }
            )
            # FIX: convert CrewAI result object to plain string
            result_str = str(result)

        except Exception as e:
            st.error(f"❌ Something went wrong: {e}")
            st.stop()

    # Save result in session state so it persists on page interaction
    st.session_state.result = result_str

# ── Display Results ───────────────────────────────────────────────────────
if "result" in st.session_state and st.session_state.result:
    st.success("✅ Analysis Complete!")
    st.subheader("📋 Diagnosis and Treatment Plan")
    st.markdown(st.session_state.result)

    st.divider()

    # DOCX Download
    docx_file     = generate_docx(st.session_state.result)
    download_link = get_download_link(docx_file, "diagnosis_and_treatment_plan.docx")
    st.markdown(download_link, unsafe_allow_html=True)