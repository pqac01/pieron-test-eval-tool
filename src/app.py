import cv2
import numpy as np
import streamlit as st

import pieron_core as core

st.set_page_config(page_title="Pieron-teszt Kiértékelő", layout="wide")
st.title("Pieron-teszt Kiértékelő")

LABELS = {"T": "↑ fent", "TR": "↗ jobbra fent", "R": "→ jobbra", "BR": "↘ jobbra lent",
          "B": "↓ lent", "BL": "↙ balra lent", "L": "← balra", "TL": "↖ balra fent"}

sb = st.sidebar
uploaded = sb.file_uploader("Kép feltöltése (JPG/PNG)", type=["jpg", "jpeg", "png"])
targets = sb.multiselect("Célszimbólumok (a szár iránya)", core.NAMES, default=core.DEFAULT_TARGETS,
                         format_func=lambda k: f"{k}  {LABELS[k]}")
group = sb.selectbox("Vizsgálati csoport (szintértékek)", list(core.NORMS))
faint = sb.toggle("Halvány jelölés mód", help="Halvány ceruzás áthúzásokhoz: az áthúzás-felismerés előtt.")
strike_thr = sb.slider("Áthúzás küszöb", 0.02, 0.5, 0.1, 0.01,
                       help="A négyzet területének mekkora részét kell áthúzó vonalnak fednie.")


@st.cache_data(show_spinner="Feldolgozás...")
def run(data, faint):
    return core.analyze(core.decode(data), faint)


def show(img, caption=None):
    st.image(core.to_rgb(img) if img.ndim == 3 else img, caption=caption, use_container_width=True)


if uploaded is None:
    st.info("Tölts fel egy kitöltött Pieron-tesztlapról készült fényképet vagy szkennelt képet.")
    st.stop()

res = run(uploaded.getvalue(), faint)
if res is None:
    st.error("A 20×20-as rács nem található a képen.")
    show(core.decode(uploaded.getvalue()), "Eredeti kép")
    st.stop()

struck = res["strike"] > strike_thr
ev = core.evaluate(res["labels"], struck, targets, group)

c = st.columns(7)
c[0].metric("Feldolgozott (n)", ev["n"])
c[1].metric("Találat", ev["hits"])
c[2].metric("Kihagyás", ev["missed"])
c[3].metric("Hibás jelölés", ev["wrong"])
c[4].metric("Pontosság (T%)", f"{ev['accuracy']:.1f}")
c[5].metric("n szintérték", ev["n_category"] or "–")
c[6].metric("T% szintérték", ev["accuracy_category"] or "–")

col1, col2 = st.columns(2)
with col1:
    st.subheader("Felismert rács")
    show(core.draw_points(res["work"], core.grid_points(res["lattice"])))
with col2:
    st.subheader("Kiértékelés")
    show(core.draw_overlay(res["rect"], res["centers"], res["labels"], ev),
         "zöld = találat, piros = hibás jelölés, sárga = kihagyás, szürke = feldolgozott, nem cél, "
         "narancs = gyanús sor")

with st.expander("Köztes lépések"):
    c1, c2, c3 = st.columns(3)
    with c1:
        show(res["dark"], "1. Megvilágítás-kiegyenlítés (tinta = világos)")
    with c2:
        show(core.draw_points(res["work"], res["squares"]), "2. Megtalált négyzetek (NCC)")
    with c3:
        vis = res["rect"].copy()
        vis[res["lines"] > 0] = (0, 0, 255)
        show(vis, "4–5. Kiegyenesített rács, áthúzó vonalak pirossal")
    st.write("Felismert szimbólumok (sor × oszlop):")
    st.dataframe(np.array(core.NAMES)[res["labels"]], use_container_width=True)
