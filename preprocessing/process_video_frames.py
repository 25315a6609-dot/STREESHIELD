import os

import cv2

if __package__:
    from .video_preprocessing import (
        ensure_empty_output_directory,
        extract_largest_face,
        require_class_directories,
    )
else:
    from video_preprocessing import (
        ensure_empty_output_directory,
        extract_largest_face,
        require_class_directories,
    )


INPUT_PATH = os.getenv(
    "STREESHIELD_VIDEO_FRAMES_PATH",
    r"D:\STREESHIELD_VideoDataset\frames",
)
OUTPUT_PATH = os.getenv(
    "STREESHIELD_VIDEO_PROCESSED_FRAMES_PATH",
    r"D:\STREESHIELD_VideoDataset\processed_frames",
)
CLASSES = ("real", "fake")
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")


def create_face_detector():
    cascade_path = os.path.join(
        cv2.data.haarcascades,
        "haarcascade_frontalface_default.xml",
    )
    detector = cv2.CascadeClassifier(cascade_path)
    if detector.empty():
        raise RuntimeError(f"Could not load Haar Cascade: {cascade_path}")
    return detector


def process_video_frames(input_path=INPUT_PATH, output_path=OUTPUT_PATH,
                         face_detector=None):
    input_path = os.fspath(input_path)
    output_path = os.fspath(output_path)
    require_class_directories(input_path, CLASSES)
    ensure_empty_output_directory(output_path, "processed-frame")
    if face_detector is None:
        face_detector = create_face_detector()
    os.makedirs(output_path, exist_ok=True)

    total_frames = 0
    faces_detected = 0
    no_face = 0
    failed = 0

    for class_name in CLASSES:
        class_input_path = os.path.join(input_path, class_name)
        class_output_path = os.path.join(output_path, class_name)
        os.makedirs(class_output_path, exist_ok=True)

        video_folders = sorted(
            folder
            for folder in os.listdir(class_input_path)
            if os.path.isdir(os.path.join(class_input_path, folder))
        )

        for video_name in video_folders:
            input_folder = os.path.join(class_input_path, video_name)
            output_folder = os.path.join(class_output_path, video_name)
            os.makedirs(output_folder, exist_ok=True)
            frame_files = sorted(
                filename
                for filename in os.listdir(input_folder)
                if filename.lower().endswith(IMAGE_EXTENSIONS)
            )

            for filename in frame_files:
                total_frames += 1
                input_file = os.path.join(input_folder, filename)
                output_file = os.path.join(output_folder, filename)
                image = cv2.imread(input_file)
                if image is None:
                    failed += 1
                    continue

                face_resized = extract_largest_face(image, face_detector)
                if face_resized is None:
                    no_face += 1
                    continue

                if cv2.imwrite(output_file, face_resized):
                    faces_detected += 1
                else:
                    failed += 1

    return {
        "frames_tested": total_frames,
        "faces_processed": faces_detected,
        "no_face": no_face,
        "failed": failed,
        "output_path": output_path,
    }


def main():
    print("\n========================================")
    print("     VIDEO FRAME FACE PROCESSING")
    print("========================================")
    summary = process_video_frames()
    print("\n========================================")
    print("      VIDEO FACE PROCESSING SUMMARY")
    print("========================================")
    print("Total frames tested :", summary["frames_tested"])
    print("Faces processed     :", summary["faces_processed"])
    print("No face detected    :", summary["no_face"])
    print("Failed              :", summary["failed"])
    print("\nProcessed faces saved to:")
    print(summary["output_path"])
    print("========================================")


if __name__ == "__main__":
    main()
