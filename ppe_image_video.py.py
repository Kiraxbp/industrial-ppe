
import cv2
import argparse
from pathlib import Path
from ultralytics import YOLO

# ==========================================
# CONFIGURATION
# ==========================================

WEIGHTS = "runs/industrial_safety/yolo11s_sh17-2/weights/best.pt"

PERSON_CLASS = 0

PPE_CLASSES = {
    4: "FACE GUARD",
    8: "GLASSES",
    10: "HELMET",
    15: "SAFETY SUIT"
}

CONFIDENCE = 0.35

OUTPUT_DIR = Path("output")
IMAGE_DIR = OUTPUT_DIR / "images"
VIDEO_DIR = OUTPUT_DIR / "videos"

IMAGE_DIR.mkdir(parents=True, exist_ok=True)
VIDEO_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# LOAD MODEL
# ==========================================

model = YOLO(WEIGHTS)

print("Model loaded successfully")
print("Classes:", model.names)


# ==========================================
# PERSON-PPE ASSOCIATION
# ==========================================

def associate_ppe(person_box, ppe_detections):

    px1, py1, px2, py2 = person_box

    associated = {}

    for class_id, name in PPE_CLASSES.items():

        associated[name] = False

        for detection in ppe_detections:

            if detection["class_id"] != class_id:
                continue

            x1, y1, x2, y2 = detection["box"]

            # PPE box center
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2

            # Check whether PPE center belongs
            # to this person's bounding box
            if px1 <= cx <= px2 and py1 <= cy <= py2:
                associated[name] = True
                break

    return associated


# ==========================================
# DRAW PERSON BOX AND PPE LABELS
# ==========================================

def draw_results(frame, results):

    result = results[0]

    person_detections = []
    ppe_detections = []

    if result.boxes is None:
        return frame

    for box in result.boxes:

        class_id = int(box.cls[0])
        confidence = float(box.conf[0])

        if confidence < CONFIDENCE:
            continue

        coords = box.xyxy[0].cpu().numpy().astype(int)

        detection = {
            "class_id": class_id,
            "box": coords.tolist(),
            "confidence": confidence
        }

        if class_id == PERSON_CLASS:
            person_detections.append(detection)

        elif class_id in PPE_CLASSES:
            ppe_detections.append(detection)

    # Process each detected person
    for person_id, person in enumerate(person_detections, start=1):

        x1, y1, x2, y2 = person["box"]

        attributes = associate_ppe(
            person["box"],
            ppe_detections
        )

        # Main person bounding box
        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        # Person title
        cv2.putText(
            frame,
            f"PERSON #{person_id}",
            (x1, max(20, y1 - 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        # PPE status labels
        labels = []

        for name, detected in attributes.items():

            status = "YES" if detected else "NO"
            labels.append(f"{name}: {status}")

        # Draw status panel
        panel_y = y1 + 5
        panel_x = x1 + 5

        line_height = 25

        panel_width = min(210, max(150, x2 - x1 - 10))

        for i, label in enumerate(labels):

            detected = attributes[label.split(":")[0]]

            color = (0, 180, 0) if detected else (0, 0, 220)

            y = panel_y + (i * line_height)

            # Background
            cv2.rectangle(
                frame,
                (panel_x, y),
                (panel_x + panel_width, y + 22),
                (30, 30, 30),
                -1
            )

            # Status text
            cv2.putText(
                frame,
                label,
                (panel_x + 5, y + 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                color,
                1
            )

    return frame


# ==========================================
# IMAGE INFERENCE
# ==========================================

def process_image(image_path):

    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    results = model.predict(
        image,
        conf=CONFIDENCE,
        verbose=False
    )

    output = draw_results(image, results)

    output_path = IMAGE_DIR / f"{Path(image_path).stem}_ppe.jpg"

    cv2.imwrite(str(output_path), output)

    print(f"Image saved: {output_path}")


# ==========================================
# VIDEO INFERENCE
# ==========================================

def process_video(video_path):

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        fps = 25

    output_path = VIDEO_DIR / f"{Path(video_path).stem}_ppe.mp4"

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        str(output_path),
        fourcc,
        fps,
        (width, height)
    )

    frame_count = 0

    print("Processing video...")

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        results = model.predict(
            frame,
            conf=CONFIDENCE,
            verbose=False
        )

        annotated_frame = draw_results(frame, results)

        writer.write(annotated_frame)

        frame_count += 1

        if frame_count % 100 == 0:
            print(f"Processed {frame_count} frames")

    cap.release()
    writer.release()

    print(f"Video saved: {output_path}")
    print(f"Total frames: {frame_count}")


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="YOLO11 Person-Level PPE Detection"
    )

    parser.add_argument("--image", type=str)
    parser.add_argument("--video", type=str)

    args = parser.parse_args()

    if args.image:
        process_image(args.image)

    elif args.video:
        process_video(args.video)

    else:
        print("Choose --image or --video")
        print("Example: python ppe_image_video.py --image input/test.jpg")


