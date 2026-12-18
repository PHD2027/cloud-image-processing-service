import streamlit as st
import numpy as np
import pywt
from scipy.sparse.linalg import svds
from PIL import Image
from supabase import create_client, Client

st.set_page_config(
    page_title="Cloud Image Processing Service",
    page_icon="🖼️",
    layout="wide"
)
st.write("DEBUG: Application started")

# -------------------------------------------------
# Supabase connection
# -------------------------------------------------

@st.cache_resource
def get_supabase_client():
    return create_client(
        st.secrets["SUPABASE_URL"],
        st.secrets["SUPABASE_ANON_KEY"]
    )

supabase = get_supabase_client()


# -------------------------------------------------
# Authentication helpers
# -------------------------------------------------

def clear_auth_messages():
    for key in ("auth_error", "auth_success", "auth_info"):
        st.session_state.pop(key, None)


def show_auth_messages():
    if st.session_state.get("auth_error"):
        st.error(st.session_state["auth_error"])

    if st.session_state.get("auth_success"):
        st.success(st.session_state["auth_success"])

    if st.session_state.get("auth_info"):
        st.info(st.session_state["auth_info"])
