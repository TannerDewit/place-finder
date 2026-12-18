import json
import os
from dotenv import load_dotenv
from openai import OpenAI
import streamlit as st

load_dotenv()

st.set_page_config(page_title="PlaceFinder", page_icon="📍", layout="wide")


def get_groq_api_key() -> str | None:
    key = os.getenv("GROQ_API_KEY")
    if key:
        return key
    try:
        return st.secrets.get("GROQ_API_KEY")
    except Exception:
        return None


@st.cache_resource
def get_client() -> OpenAI:
    api_key = get_groq_api_key()
    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is not set. Add it to your local .env file or Streamlit Secrets."
        )
    return OpenAI(
        api_key=api_key,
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


st.title("📍 PlaceFinder")
st.caption("Find destinations tailored to your goal, budget, climate, and priorities using Groq (`llama-3.3-70b-versatile`).")

with st.sidebar:
    st.header("Preferences")
    mode = st.selectbox("Goal", ["Relocate / Live", "Weekend / Short Trip", "Remote Work Stay", "Vacation"])
    budget = st.text_input("Budget", value="$2,000/mo")
    climate = st.selectbox("Climate", ["Any", "Warm & Sunny", "Mild / Temperate", "Cool / Crisp", "Tropical"])
    region = st.text_input("Region", value="United States")
    priorities = st.multiselect(
        "Top Priorities",
        ["Walkability", "Outdoor Access", "Food Scene", "Low Cost", "Safety", "Transit / Airport"],
        default=["Outdoor Access", "Food Scene"],
    )
    notes = st.text_area("Extra Notes", placeholder="Any specific vibe, hobbies, or constraints...")
    find_clicked = st.button("Find Places", type="primary", use_container_width=True)

if not get_groq_api_key():
    st.warning("`GROQ_API_KEY` was not found in `.env` or Streamlit Secrets. Add it before clicking **Find Places**.")

if find_clicked:
    with st.spinner("Finding matching places..."):
        try:
            places = get_recommendations(mode, budget, climate, region, priorities, notes)
        except Exception as exc:
            st.error(f"Could not fetch recommendations: {exc}")
            places = []

    if not places:
        st.info("No recommendations were returned. Try adjusting your preferences and searching again.")
    else:
        cols = st.columns(len(places))
        for col, place in zip(cols, places):
            with col:
                with st.container(border=True):
                    st.subheader(place.get("name", "Unknown Place"))
                    st.metric("Match Score", f"{place.get('match_score', '—')}/100")
                    st.write(f"**Estimated Cost:** {place.get('estimated_cost', 'N/A')}")
                    st.write(f"**Best For:** {place.get('best_for', 'N/A')}")
                    st.write(place.get("summary", ""))

                    pros = place.get("pros", [])
                    if pros:
                        st.markdown("**Pros**")
                        for item in pros:
                            st.markdown(f"- {item}")

                    cons = place.get("cons", [])
                    if cons:
                        st.markdown("**Cons**")
                        for item in cons:
                            st.markdown(f"- {item}")
