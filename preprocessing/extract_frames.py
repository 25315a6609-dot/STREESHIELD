import os

import cv2

if __package__:
    from .video_preprocessing import (
        FRAME_INTERVAL,
        ensure_empty_output_directory,
        require_class_directories,
    )
else:
    from video_preprocessing import (
        FRAME_INTERVAL,
        ensure_empty_output_directory,
        require_class_directories,
    )


INPUT_PATH = os.getenv(
    "STREESHIELD_VIDEO_ORIGINAL_PATH",
    r"D:\STREESHIELD_VideoDataset\original",
)
OUTPUT_PATH = os.getenv(
    "STREESHIELD_VIDEO_FRAMES_PATH",
    r"D:\STREESHIELD_VideoDataset\frames",
)
CLASSES = ("real", "fake")
VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv")


def extract_frames(input_path=INPUT_PATH, output_path=OUTPUT_PATH,
                   frame_interval=FRAME_INTERVAL):
    if not isinstance(frame_interval, int) or frame_interval <= 0:
        raise ValueError("frame_interval must be a positive integer.")

    input_path = os.fspath(input_path)
    output_path = os.fspath(output_path)
    require_class_directories(input_path, CLASSES)
    ensure_empty_output_directory(output_path, "frame extraction")
    os.makedirs(output_path, exist_ok=True)

    total_videos = 0
    total_frames_saved = 0
    failed_videos = 0

    for class_name in CLASSES:
        input_folder = os.path.join(input_path, class_name)
        output_folder = os.path.join(output_path, class_name)
        os.makedirs(output_folder, exist_ok=True)

        video_files = sorted(
            filename
            for filename in os.listdir(input_folder)
            if filename.lower().endswith(VIDEO_EXTENSIONS)
        )

        for video_filename in video_files:
            video_path = os.path.join(input_folder, video_filename)
            video_name = os.path.splitext(video_filename)[0]
            video_output_folder = os.path.join(output_folder, video_name)
            os.makedirs(video_output_folder, exist_ok=True)

            capture = cv2.VideoCapture(video_path)
            try:
                if not capture.isOpened():
                    failed_videos += 1
                    continue

                frame_number = 0
                saved_count = 0
                while True:
                    success, frame = capture.read()
                    if not success:
                        break

                    if frame_number % frame_interval == 0:
                        output_filename = (
                            f"{video_name}_frame_{frame_number:05d}.jpg"
                        )
                        output_file = os.path.join(
                            video_output_folder,
                            output_filename,
                        )
                        if not cv2.imwrite(output_file, frame):
                            raise OSError(f"Could not write frame: {output_file}")
                        saved_count += 1
                        total_frames_saved += 1

                    frame_number += 1
            finally:
                capture.release()

            total_videos += 1
            print(
                f"{class_name}/{video_filename} -> {saved_count} frames"
            )

    return {
        "videos_processed": total_videos,
        "frames_saved": total_frames_saved,
        "failed_videos": failed_videos,
        "frame_interval": frame_interval,
        "output_path": output_path,
    }


def main():
    print("\n========================================")
    print("       VIDEO FRAME EXTRACTION")
    print("========================================")
    summary = extract_frames()
    print("\n========================================")
    print("       FRAME EXTRACTION SUMMARY")
    print("========================================")
    print("Videos processed :", summary["videos_processed"])
    print("Frames saved     :", summary["frames_saved"])
    print("Failed videos    :", summary["failed_videos"])
    print("Frame interval   :", summary["frame_interval"])
    print("\nFrames saved to:")
    print(summary["output_path"])
    print("========================================")


if __name__ == "__main__":
    main()
