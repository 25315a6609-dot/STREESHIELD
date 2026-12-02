import streamlit as st


# ==================================================
# DISPLAY PREDICTION
# ==================================================

def display_prediction(label, confidence):
    """
    Display a REAL/FAKE prediction with its uncalibrated model score.
    """

    st.divider()

    if label == "FAKE":

        st.error(
            f"### 🚨 Prediction: {label}"
        )

    else:

        st.success(
            f"### ✅ Prediction: {label}"
        )

    st.metric(
        "Uncalibrated model score",
        f"{confidence:.2f}%"
    )

    st.caption(
        "This is the maximum sigmoid output for the displayed class, "
        "not a calibrated probability of correctness."
    )


# ==================================================
# PROCESSING INFORMATION
# ==================================================

def display_processing_info(metadata):
    """
    Display video preprocessing information.
    """

    with st.expander(
        "Video Processing Details"
    ):

        st.write(
            "Sampled frames:",
            metadata.get(
                "sampled_frames",
                "N/A"
            )
        )

        st.write(
            "Faces detected:",
            metadata.get(
                "faces_detected",
                "N/A"
            )
        )

        st.write(
            "Usable face frames:",
            metadata.get(
                "usable_face_frames",
                "N/A"
            )
        )

        st.write(
            "Sequence shape:",
            metadata.get(
                "sequence_shape",
                "N/A"
            )
        )