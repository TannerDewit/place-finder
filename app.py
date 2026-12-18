import json
import os
from dotenv import load_dotenv
from openai import OpenAI
import streamlit as st

load_dotenv()

st.set_page_config(page_title="PlaceFinder", page_icon="📍", layout="wide")


@st.cache_resource
def get_client() -> OpenAI:
    return OpenAI(
        api_key=os.getenv("GROQ_API_KEY"),
        base_url="https://api.groq.com/openai/v1",
    )


def get_recommendations(
    mode: str,
    budget: str,
    climate: str,
    region: str,
    priorities: list[str],
    notes: str,
) -> list[dict]:
    client = get_client()
    prompt = (
        "Return a JSON object with a single key 'places' containing a list of exactly 3 recommendations. "
        "Each item must include: 'name' (City, State/Country), 'match_score' (integer 1-100), "
        "'estimated_cost' (short string like '$1,800/mo' or '$160/day'), 'best_for' (4-6 words), "
        "'summary' (2 sentences), 'pros' (list of 3 strings), 'cons' (list of 2 strings).\n\n"
        f"Goal: {mode}\n"
        f"Budget: {budget}\n"
        f"Climate: {climate}\n"
        f"Region: {region}\n"
        f"Priorities: {', '.join(priorities) if priorities else 'None'}\n"
        f"Extra Notes: {notes or 'None'}"
    )
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        response_format={"type": "json_object"},
        messages=[{"role": "user", "content": prompt}],
    )
    return json.loads(response.choices[0].message.content or "{}").get("places", [])
