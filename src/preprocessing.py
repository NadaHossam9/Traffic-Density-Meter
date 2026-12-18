
import cv2
import os
import time


def preprocess_video(
    video_path,
    output_folder,
    frame_step=5,
    resize_dim=(960, 540),
    gaussian_kernel=(5, 5)
):
    """
    Preprocess a traffic video by:
    1. Reading video frames.
    2. Sampling every 5th frame.
    3. Resizing frames to 960x540.
    4. Converting frames to grayscale.
    5. Applying Gaussian Blur.
    6. Saving processed frames as JPG images.
    """

    os.makedirs(output_folder, exist_ok=True)

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise ValueError("Could not open video")

    frame_number = 0
    processed_count = 0
    first_frame = None

    start_time = time.time()

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        if frame_number % frame_step == 0:

            # Resize frame
            frame = cv2.resize(frame, resize_dim)

            # Convert BGR to Grayscale
            gray = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2GRAY
            )

            # Apply Gaussian Blur
            blurred = cv2.GaussianBlur(
                gray,
                gaussian_kernel,
                0
            )

            # Save processed frame
            output_path = os.path.join(
                output_folder,
                f"frame_{frame_number:06d}.jpg"
            )

            cv2.imwrite(output_path, blurred)

            if first_frame is None:
                first_frame = blurred.copy()

            processed_count += 1

        frame_number += 1

    cap.release()

    processing_time = time.time() - start_time

    print("Preprocessing Completed!")
    print("Frames Read:", frame_number)
    print("Processed Frames:", processed_count)
    print("Frame Step:", frame_step)
    print("Processing Time:", round(processing_time, 2), "seconds")
    print("Saved In:", output_folder)

    return {
        "processed_count": processed_count,
        "processing_time": processing_time,
        "first_frame": first_frame,
        "output_folder": output_folder
    }

