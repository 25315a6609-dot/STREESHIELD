import logging

import streamlit as st

from openai_assistant import (
    AssistantConfigurationError,
    AssistantRequestError,
    OpenAISTREESHIELDAssistant,
)


def offline_assistant_answer(question, detection_context=None):
    text = str(question).strip().lower()
    if "confidence" in text or "score" in text:
        return (
            "A displayed model score is an uncalibrated sigmoid top-class score, "
            "not a calibrated probability that the result is correct. It should "
            "not be interpreted as forensic certainty."
        )
    if "3d" in text or "video" in text:
        return (
            "The 3D CNN is an experimental 16-frame video baseline. It is not "
            "currently reliable: the documented test run predicted every sequence "
            "as FAKE and achieved only about 47% ROC-AUC."
        )
    if "cnn" in text:
        return (
            "A CNN learns spatial image patterns from training data. "
            "STREESHIELD uses it for 128 x 128 RGB face crops and returns "
            "REAL or FAKE rather than proof of media authenticity."
        )
    if "deepfake" in text:
        return (
            "A deepfake is synthetic or manipulated media. STREESHIELD is a "
            "research prototype; a model prediction is not a forensic determination."
        )
    if detection_context:
        return (
            "STREESHIELD currently reports the supplied detection context as "
            f"{detection_context}. The context is a model output, not proof of "
            "authenticity. For a detailed question, configure OPENAI_API_KEY "
            "to enable the optional OpenAI assistant."
        )
    return (
        "STREESHIELD provides image and video model predictions, structured "
        "reports, and heuristic interpretation. Configure OPENAI_API_KEY for "
        "extended conversational answers."
    )

logger = logging.getLogger(__name__)


# ==================================================
# CHAT INTERFACE
# ==================================================

def render_chat(
    detection_context=None
):
    """
    Render the STREESHIELD AI Assistant.

    detection_context can contain the current
    image/video prediction, model score, model,
    and risk information.
    """

    st.subheader(
        "🧠 STREESHIELD AI Assistant"
    )

    st.caption(
        "Ask about your detection result, deepfakes, "
        "CNN, 3D CNN, OpenCV, model score, or "
        "STREESHIELD."
    )
    st.caption(
        "Your question and text detection details are sent to OpenAI; "
        "uploaded media is not. Do not enter sensitive personal information."
    )


    # ==================================================
    # SESSION STATE
    # ==================================================

    if "ai_chat_history" not in st.session_state:

        st.session_state.ai_chat_history = []


    # ==================================================
    # CURRENT DETECTION CONTEXT
    # ==================================================

    if detection_context:

        st.info(
            "Current detection: "
            f"{detection_context.get('prediction', 'N/A')} • "
            f"{detection_context.get('confidence', 0):.2f}% "
            "uncalibrated model score • "
            f"{detection_context.get('model', 'N/A')} • "
            f"{detection_context.get('media_type', 'N/A')}"
        )


    # ==================================================
    # SUGGESTED QUESTIONS
    # ==================================================

    st.markdown(
        "#### Suggested Questions"
    )

    q1, q2, q3, q4 = st.columns(4)


    with q1:

        st.button(
            "What is CNN?",
            width="stretch",
            key="suggest_cnn",
            disabled=True
        )


    with q2:

        st.button(
            "What does the model score mean?",
            width="stretch",
            key="suggest_confidence",
            disabled=True
        )


    with q3:

        st.button(
            "How does 3D CNN work?",
            width="stretch",
            key="suggest_3dcnn",
            disabled=True
        )


    with q4:

        st.button(
            "Why was it classified this way?",
            width="stretch",
            key="suggest_prediction",
            disabled=True
        )


    st.divider()


    # ==================================================
    # DISPLAY CHAT HISTORY
    # ==================================================

    for message in st.session_state.ai_chat_history:

        with st.chat_message(
            message["role"]
        ):

            st.markdown(
                message["content"]
            )


    # ==================================================
    # USER INPUT
    # ==================================================

    question = st.chat_input(
        "Ask STREESHIELD AI..."
    )


    if question:

        # ----------------------------------------------
        # SAVE USER MESSAGE
        # ----------------------------------------------

        st.session_state.ai_chat_history.append(
            {
                "role": "user",
                "content": question
            }
        )


        with st.chat_message(
            "user"
        ):

            st.markdown(
                question
            )


        # ----------------------------------------------
        # BUILD DETECTION CONTEXT
        # ----------------------------------------------

        context = None

        if detection_context:

            context = (
                f"Media type: "
                f"{detection_context.get('media_type', 'N/A')}\n"
                f"Model: "
                f"{detection_context.get('model', 'N/A')}\n"
                f"Prediction: "
                f"{detection_context.get('prediction', 'N/A')}\n"
                f"Uncalibrated model score: "
                f"{detection_context.get('confidence', 0):.2f}%\n"
                f"Risk: "
                f"{detection_context.get('risk', 'N/A')}\n"
            )


        # ----------------------------------------------
        # AI RESPONSE
        # ----------------------------------------------

        try:

            with st.chat_message(
                "assistant"
            ):

                with st.spinner(
                    "STREESHIELD AI is thinking..."
                ):

                    assistant = (
                        OpenAISTREESHIELDAssistant()
                    )

                    answer = assistant.ask(
                        question,
                        detection_context=context
                    )

                st.markdown(
                    answer
                )


            # ------------------------------------------
            # SAVE AI RESPONSE
            # ------------------------------------------

            st.session_state.ai_chat_history.append(
                {
                    "role": "assistant",
                    "content": answer
                }
            )


        except AssistantConfigurationError as error:
            with st.chat_message("assistant"):
                st.warning("OpenAI is unavailable; showing a grounded offline answer.")
                answer = offline_assistant_answer(question, context)
                st.markdown(answer)
            st.session_state.ai_chat_history.append(
                {"role": "assistant", "content": answer}
            )

        except AssistantRequestError as error:
            cause = error.__cause__
            cause_name = type(cause).__name__ if cause is not None else "unknown"
            logger.error("OpenAI assistant request failed (%s).", cause_name)
            with st.chat_message("assistant"):
                st.warning("OpenAI is unavailable; showing a grounded offline answer.")
                answer = offline_assistant_answer(question, context)
                st.markdown(answer)
            st.session_state.ai_chat_history.append(
                {"role": "assistant", "content": answer}
            )


    # ==================================================
    # CLEAR CONVERSATION
    # ==================================================

    if st.session_state.ai_chat_history:

        if st.button(
            "🗑️ Clear Conversation",
            key="clear_ai_chat"
        ):

            st.session_state.ai_chat_history = []

            st.rerun()