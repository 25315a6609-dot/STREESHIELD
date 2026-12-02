import os
import cv2

from video_preprocessing import (
    extract_largest_face,
)


# --------------------------------------------------
# PATHS
# --------------------------------------------------

INPUT_PATH = r"D:\STREESHIELD_VideoDataset\frames"
OUTPUT_PATH = r"D:\STREESHIELD_VideoDataset\processed_frames"


# --------------------------------------------------
# SETTINGS
# --------------------------------------------------

classes = ["real", "fake"]

image_extensions = (
    ".jpg",
    ".jpeg",
    ".png"
)


# --------------------------------------------------
# LOAD HAAR CASCADE
# --------------------------------------------------

cascade_path = (
    cv2.data.haarcascades
    + "haarcascade_frontalface_default.xml"
)

face_detector = cv2.CascadeClassifier(
    cascade_path
)

if face_detector.empty():

    print("ERROR: Could not load Haar Cascade.")
    exit()


# --------------------------------------------------
# COUNTERS
# --------------------------------------------------

total_frames = 0
faces_detected = 0
no_face = 0
failed = 0


# --------------------------------------------------
# PROCESS FRAMES
# --------------------------------------------------

print("\n========================================")
print("     VIDEO FRAME FACE PROCESSING")
print("========================================")


for class_name in classes:

    class_input_path = os.path.join(
        INPUT_PATH,
        class_name
    )

    class_output_path = os.path.join(
        OUTPUT_PATH,
        class_name
    )

    os.makedirs(
        class_output_path,
        exist_ok=True
    )


    video_folders = sorted([
        folder
        for folder in os.listdir(class_input_path)
        if os.path.isdir(
            os.path.join(
                class_input_path,
                folder
            )
        )
    ])


    print(f"\n========== {class_name.upper()} ==========")
    print("Videos found:", len(video_folders))


    for video_name in video_folders:

        input_folder = os.path.join(
            class_input_path,
            video_name
        )

        output_folder = os.path.join(
            class_output_path,
            video_name
        )

        os.makedirs(
            output_folder,
            exist_ok=True
        )


        frame_files = sorted([
            file
            for file in os.listdir(input_folder)
            if file.lower().endswith(
                image_extensions
            )
        ])


        video_total = 0
        video_faces = 0
        video_no_face = 0


        for filename in frame_files:

            total_frames += 1
            video_total += 1


            input_file = os.path.join(
                input_folder,
                filename
            )

            output_file = os.path.join(
                output_folder,
                filename
            )


            # --------------------------------------------------
            # READ FRAME
            # --------------------------------------------------

            image = cv2.imread(
                input_file
            )

            if image is None:

                failed += 1

                continue


            face_resized = extract_largest_face(image, face_detector)
            if face_resized is None:

                no_face += 1
                video_no_face += 1

                continue


            # --------------------------------------------------
            # SAVE FACE
            # --------------------------------------------------

            success = cv2.imwrite(
                output_file,
                face_resized
            )

            if success:

                faces_detected += 1
                video_faces += 1

            else:

                failed += 1


        print(
            f"{class_name}/{video_name} "
            f"-> Frames: {video_total}, "
            f"Faces: {video_faces}, "
            f"No face: {video_no_face}"
        )


# --------------------------------------------------
# FINAL SUMMARY
# --------------------------------------------------

print("\n========================================")
print("      VIDEO FACE PROCESSING SUMMARY")
print("========================================")

print("Total frames tested :", total_frames)
print("Faces processed     :", faces_detected)
print("No face detected    :", no_face)
print("Failed              :", failed)

print("\nProcessed faces saved to:")
print(OUTPUT_PATH)

print("========================================")