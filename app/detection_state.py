DETECTION_STATE_KEYS = (
    "last_detection",
    "image_detection",
    "video_detection",
    "pending_image_upload",
    "pending_video_upload",
)


def clear_detection_results(session_state):
    for key in DETECTION_STATE_KEYS:
        session_state[key] = None
