from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
WIDTH, HEIGHT, FPS = 640, 480, 30


def moving_shots(image, seconds, zoom_start, zoom_end, pan_amplitude):
    frames = int(seconds * FPS)
    for index in range(frames):
        progress = index / max(frames - 1, 1)
        zoom = zoom_start + (zoom_end - zoom_start) * progress
        pan = pan_amplitude * np.sin(2 * np.pi * progress)
        scale = HEIGHT * zoom / image.shape[0]
        resized = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        canvas = np.full((HEIGHT, WIDTH, 3), 40, dtype=np.uint8)
        x_offset = int((WIDTH - resized.shape[1]) / 2 + pan * WIDTH)
        y_offset = int((HEIGHT - resized.shape[0]) / 2)
        paste(canvas, resized, x_offset, y_offset)
        yield canvas


def paste(canvas, image, x_offset, y_offset):
    x1, y1 = max(x_offset, 0), max(y_offset, 0)
    x2 = min(x_offset + image.shape[1], canvas.shape[1])
    y2 = min(y_offset + image.shape[0], canvas.shape[0])
    if x2 > x1 and y2 > y1:
        canvas[y1:y2, x1:x2] = image[y1 - y_offset:y2 - y_offset, x1 - x_offset:x2 - x_offset]


def main():
    pose_image = cv2.imread(str(HERE / "pose_sample.jpg"))
    hands_image = cv2.imread(str(HERE / "hands_sample.jpg"))
    hands_image = hands_image[150:960]

    output_path = HERE / "test_person.mp4"
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT))
    for frame in moving_shots(pose_image, seconds=6, zoom_start=0.9, zoom_end=0.6, pan_amplitude=0.25):
        writer.write(frame)
    for frame in moving_shots(hands_image, seconds=6, zoom_start=1.0, zoom_end=0.7, pan_amplitude=0.2):
        writer.write(frame)
    writer.release()
    print(f"wrote {output_path}")


if __name__ == "__main__":
    main()
