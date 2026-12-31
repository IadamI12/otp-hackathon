import os

import streamlit as st
import requests

ORCHESTRATOR_BASE_URL = os.environ.get("ORCHESTRATOR_BASE_URL", "http://orchestrator:8000")

st.set_page_config(page_title="Intelligens Routing")

st.title("Könnyed Majonéz")

st.write("Bloooocchhhhh")

if st.button("Küldés a modellnek"):
    try:
        #Megpróbál egy requestet az orchestrator fele, és ha kap választ akkor kiírja a content tartalmát (Remélhetőleg OK)
        resp = requests.post(f"{ORCHESTRATOR_BASE_URL}/chat", timeout=60)
        resp.raise_for_status()
        data = resp.json()
        st.success(f"Válasz: {data['content']}")
        st.caption(f"Modell: {data.get('model')} · Tokenek: {data.get('usage')}")
    except requests.RequestException as exc:
        st.error(f"Hiba a backend hívásakor: {exc}")
