import cv2
import numpy as np
import streamlit as st

import pieron_core as core

st.set_page_config(page_title="Pieron-teszt Kiértékelő", layout="wide")

st.title("Pieron-teszt Kiértékelő")

sb = st.sidebar
uploaded = sb.file_uploader("Kép feltöltése (JPG/PNG)", type=["jpg", "jpeg", "png"])

if uploaded is not None:
    decoded_img = core.decode(uploaded.getvalue())
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Eredeti kép")
        st.image(core.to_rgb(decoded_img), use_container_width=True)

    with col2:
        st.subheader("Feldolgozott kép")
        res = core.detect_grid(decoded_img)
        if res is None:
            st.error("A rács nem található.")
        else:
            # st.image(core.to_rgb(res))
            st.image(core.to_rgb(core.draw_grid(decoded_img, res["cells"])), use_container_width=True)
            st.caption(f"Teljes sorok: {res['n_full']}/20")
        st.caption(f"Képméret: {decoded_img.shape[1]}×{decoded_img.shape[0]} px")