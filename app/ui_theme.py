from html import escape

import streamlit as st


# ==================================================
# STREESHIELD UI THEME
# ==================================================

def build_info_card_html(label, value):
    safe_label = escape(str(label), quote=True)
    safe_value = escape(str(value), quote=True)
    return f"""
        <div class="ss-card">
            <div class="ss-card-label">{safe_label}</div>
            <div class="ss-card-value">{safe_value}</div>
        </div>
    """


def apply_theme():
    """
    Apply presentation-only styling.
    No model or detection logic is included here.
    """

    st.markdown(
        """
        <style>
        
        .block-container {
            max-width: 1200px;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }

        .stButton > button {
            border-radius: 12px;
            min-height: 45px;
            font-weight: 600;
        }

        </style>
        """,
        unsafe_allow_html=True
    )


# ==================================================
# HEADER
# ==================================================

def render_header():

    st.title("🛡️ STREESHIELD")

    st.subheader(
        "AI-Powered Deepfake Detection"
    )

    st.caption(
        "Detect • Analyze • Explain • Understand"
    )

    st.write(
        "An AI-assisted deepfake detection platform "
        "for images and videos."
    )

    st.divider()


# ==================================================
# SECTION TITLE
# ==================================================

def render_section_title(title):

    st.header(title)


# ==================================================
# INFO CARD
# ==================================================

def render_info_card(
    label,
    value
):

    st.metric(
        label=label,
        value=value
    )


# ==================================================
# RESULT CARD
# ==================================================

def render_result_card(
    prediction,
    confidence
):

    prediction = str(
        prediction
    ).upper()

    confidence = float(
        confidence
    )

    if prediction == "REAL":

        st.success(
            f"🟢 REAL\n\n"
            f"**Uncalibrated model score: {confidence:.2f}%**"
        )

    else:

        st.error(
            f"🔴 FAKE\n\n"
            f"**Uncalibrated model score: {confidence:.2f}%**"
        )


# ==================================================
# AI SECTION
# ==================================================

def render_ai_container(
    title="🤖 AI Analysis"
):

    st.subheader(title)


# ==================================================
# FOOTER
# ==================================================

def render_footer():

    st.divider()

    st.caption(
        "STREESHIELD • AI-Powered Deepfake Detection"
    )