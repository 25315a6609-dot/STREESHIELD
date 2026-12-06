import os

import cv2
import numpy as np

if __package__:
    from .video_preprocessing import (
        IMAGE_SIZE,
        SEQUENCE_LENGTH,
        ensure_empty_output_directory,
        normalize_bgr_face,
        require_class_directories,
    )
else:
    from video_preprocessing import (
        IMAGE_SIZE,
        SEQUENCE_LENGTH,
        ensure_empty_output_directory,
        normalize_bgr_face,
        require_class_directories,
    )


INPUT_PATH = os.getenv(
    "STREESHIELD_VIDEO_PROCESSED_FRAMES_PATH",
    r"D:\STREESHIELD_VideoDataset\processed_frames",
)
OUTPUT_PATH = os.getenv(
    "STREESHIELD_VIDEO_SEQUENCE_DATASET",
    r"D:\STREESHIELD_VideoDataset\sequences",
)
CLASSES = ("real", "fake")
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")


def create_sequences(input_path=INPUT_PATH, output_path=OUTPUT_PATH):
    input_path = os.fspath(input_path)
    output_path = os.fspath(output_path)
    require_class_directories(input_path, CLASSES)
    ensure_empty_output_directory(output_path, "sequence")
    os.makedirs(output_path, exist_ok=True)

    total_videos = 0
    videos_with_sequences = 0
    videos_too_short = 0
    total_sequences = 0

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
            total_videos += 1
            video_folder = os.path.join(class_input_path, video_name)
            frame_files = sorted(
                filename
                for filename in os.listdir(video_folder)
                if filename.lower().endswith(IMAGE_EXTENSIONS)
            )
            if len(frame_files) < SEQUENCE_LENGTH:
                videos_too_short += 1
                continue

            video_output_folder = os.path.join(class_output_path, video_name)
            os.makedirs(video_output_folder, exist_ok=True)
            sequence_number = 0

            for start in range(
                0,
                len(frame_files) - SEQUENCE_LENGTH + 1,
                SEQUENCE_LENGTH,
            ):
                selected_frames = frame_files[start:start + SEQUENCE_LENGTH]
                sequence = []
                for frame_file in selected_frames:
                    frame_path = os.path.join(video_folder, frame_file)
                    frame = cv2.imread(frame_path)
                    if frame is None:
                        sequence = []
                        break
                    sequence.append(normalize_bgr_face(frame))

                if len(sequence) != SEQUENCE_LENGTH:
                    continue

                sequence_array = np.asarray(sequence, dtype=np.float32)
                output_file = os.path.join(
                    video_output_folder,
                    f"{video_name}_sequence_{sequence_number:03d}.npy",
                )
                np.save(output_file, sequence_array)
                sequence_number += 1
                total_sequences += 1

            if sequence_number:
                videos_with_sequences += 1
            print(f"{class_name}/{video_name}: {sequence_number} sequences")

    return {
        "videos_processed": total_videos,
        "videos_with_sequences": videos_with_sequences,
        "videos_too_short": videos_too_short,
        "sequences_created": total_sequences,
        "sequence_length": SEQUENCE_LENGTH,
        "image_size": IMAGE_SIZE,
        "output_path": output_path,
    }


def main():
    print("\n========================================")
    print("       16-FRAME SEQUENCE CREATION")
    print("========================================")
    summary = create_sequences()
    print("\n========================================")
    print("     SEQUENCE CREATION SUMMARY")
    print("========================================")
    print("Total videos processed :", summary["videos_processed"])
    print("Videos with sequences  :", summary["videos_with_sequences"])
    print("Videos too short       :", summary["videos_too_short"])
    print("Total sequences        :", summary["sequences_created"])
    print("Sequence length        :", summary["sequence_length"])
    print("Frame size             :", summary["image_size"])
    print("\nSequences saved to:")
    print(summary["output_path"])
    print("========================================")


if __name__ == "__main__":
    main()
