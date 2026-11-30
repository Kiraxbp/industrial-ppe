
import streamlit as st
import cv2
import tempfile
import pandas as pd
import numpy as np
from pathlib import Path
from PIL import Image
from ultralytics import YOLO

# ==========================================
# STREAMLIT CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Industrial Safety Monitor",
    page_icon="🦺",
    layout="wide"
)

MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "models" / "best.pt"
)

PERSON_CLASS = 0

PPE_CLASSES = {
    4: "FACE GUARD",
    8: "GLASSES",
    10: "HELMET",
    15: "SAFETY SUIT",
    16: "SAFETY VEST"
}

# ==========================================
# MODEL LOADING
# ==========================================

@st.cache_resource
def load_model():
    return YOLO(str(MODEL_PATH))


st.title("Industrial Safety Monitoring System")
st.caption("Person-level PPE detection using YOLO11s")

if not MODEL_PATH.exists():
    st.error(f"Model not found: {MODEL_PATH}")
    st.stop()

model = load_model()

# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.header("Detection Settings")

confidence = st.sidebar.slider(
    "Confidence threshold",
    0.05, 0.95, 0.25, 0.05
)

mode = st.sidebar.radio(
    "Input type",
    ["Image Detection", "Video Detection"]
)

# ==========================================
# PPE DETECTION AND ASSOCIATION
# ==========================================

def process_frame(frame, confidence):

    results = model.predict(
        frame,
        conf=confidence,
        imgsz=640,
        verbose=False
    )

    result = results[0]

    persons = []
    ppe_detections = []

    if result.boxes is None:
        return frame, []

    # Extract person and PPE detections
    for box in result.boxes:

        class_id = int(box.cls[0])
        conf = float(box.conf[0])

        coords = box.xyxy[0].cpu().numpy().astype(int)

        detection = {
            "box": coords,
            "confidence": conf,
            "class_id": class_id
        }

        if class_id == PERSON_CLASS:
            persons.append(detection)

        elif class_id in PPE_CLASSES:
            ppe_detections.append(detection)

    person_reports = []

    # Process each person independently
    for person_id, person in enumerate(persons, start=1):

        x1, y1, x2, y2 = person["box"]

        # Default status
        attributes = {
            class_id: False
            for class_id in PPE_CLASSES
        }

        # Associate PPE detections with this person
        for ppe in ppe_detections:

            px1, py1, px2, py2 = ppe["box"]

            center_x = (px1 + px2) / 2
            center_y = (py1 + py2) / 2

            # Clothes are detected across the torso and legs, so the
            # clothing box must overlap the person substantially; small PPE
            # items are associated by their center point.
            px_width = max(0, px2 - px1)
            px_height = max(0, py2 - py1)
            p_width = max(1, x2 - x1)
            p_height = max(1, y2 - y1)
            ix1, iy1 = max(x1, px1), max(y1, py1)
            ix2, iy2 = min(x2, px2), min(y2, py2)
            intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            ppe_area = max(1, px_width * px_height)
            overlap_of_ppe = intersection / ppe_area
            is_clothing = ppe["class_id"] == 15

            if is_clothing:
                # Require a substantial crop of the coverall to overlap the
                # person, allowing imperfect full-body detection boxes.
                associated = overlap_of_ppe >= 0.5
            else:
                associated = (
                    x1 <= center_x <= x2
                    and y1 <= center_y <= y2
                )

            if associated:
                attributes[ppe["class_id"]] = True

        # Draw ONE bounding box around the person
        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            3
        )

        # Person label
        cv2.putText(
            frame,
            f"PERSON #{person_id}",
            (x1, max(22, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        person_reports.append({
            "Person": f"Person #{person_id}",
            **{
                name: (
                    "YES" if attributes[class_id] else "NO"
                )
                for class_id, name in PPE_CLASSES.items()
            }
        })

    return frame, person_reports


# ==========================================
# IMAGE DETECTION
# ==========================================

if mode == "Image Detection":

    uploaded = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded:

        image = Image.open(uploaded).convert("RGB")

        image_rgb = np.array(image)

        image_bgr = cv2.cvtColor(
            image_rgb,
            cv2.COLOR_RGB2BGR
        )

        with st.spinner("Detecting people and PPE..."):

            annotated, reports = process_frame(
                image_bgr,
                confidence
            )

        annotated_rgb = cv2.cvtColor(
            annotated,
            cv2.COLOR_BGR2RGB
        )

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Original Image")
            st.image(image_rgb, use_container_width=True)

        with col2:
            st.subheader("PPE Detection Results")
            st.image(annotated_rgb, use_container_width=True)

        st.subheader("Person-Level PPE Analytics")

        if reports:

            df = pd.DataFrame(reports)

            st.metric("Persons detected", len(df))

            st.dataframe(
                df,
                use_container_width=True,
                hide_index=True
            )

            # Download annotated image
            success, encoded = cv2.imencode(
                ".jpg", annotated
            )

            if success:
                st.download_button(
                    "Download Annotated Image",
                    data=encoded.tobytes(),
                    file_name="ppe_detection.jpg",
                    mime="image/jpeg"
                )

        else:
            st.warning("No persons detected. Try lowering the confidence threshold in the sidebar.")


# ==========================================
# VIDEO DETECTION
# ==========================================

else:

    uploaded = st.file_uploader(
        "Upload a video",
        type=["mp4", "avi", "mov", "mkv"]
    )

    if uploaded:

        if st.button("Start Video Detection"):

            suffix = Path(uploaded.name).suffix or ".mp4"

            with tempfile.NamedTemporaryFile(
                suffix=suffix,
                delete=False
            ) as temp:

                temp.write(uploaded.read())
                video_path = temp.name

            cap = cv2.VideoCapture(video_path)

            width = int(
                cap.get(cv2.CAP_PROP_FRAME_WIDTH)
            )

            height = int(
                cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
            )

            fps = cap.get(cv2.CAP_PROP_FPS)

            if fps <= 0:
                fps = 25

            total_frames = int(
                cap.get(cv2.CAP_PROP_FRAME_COUNT)
            )

            output_temp = tempfile.NamedTemporaryFile(
                suffix=".mp4",
                delete=False
            )

            output_path = output_temp.name
            output_temp.close()

            writer = cv2.VideoWriter(
                output_path,
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                (width, height)
            )

            preview = st.empty()
            progress = st.progress(0)
            status = st.empty()

            frame_number = 0
            video_reports = []

            try:

                while cap.isOpened():

                    ret, frame = cap.read()

                    if not ret:
                        break

                    annotated, reports = process_frame(
                        frame,
                        confidence
                    )

                    writer.write(annotated)

                    # Live preview
                    if frame_number % 3 == 0:

                        preview.image(
                            cv2.cvtColor(
                                annotated,
                                cv2.COLOR_BGR2RGB
                            ),
                            channels="RGB",
                            use_container_width=True
                        )

                    for report in reports:

                        video_reports.append({
                            "Frame": frame_number,
                            **report
                        })

                    frame_number += 1

                    if total_frames > 0:

                        progress.progress(
                            min(
                                frame_number / total_frames,
                                1.0
                            )
                        )

                    status.write(
                        f"Processing frame "
                        f"{frame_number}/{total_frames}"
                    )

            finally:

                cap.release()
                writer.release()

                Path(video_path).unlink(missing_ok=True)

            st.success("Video processing completed!")

            st.subheader("Processed Video")

            with open(output_path, "rb") as video_file:

                video_bytes = video_file.read()

                st.video(video_bytes)

                st.download_button(
                    "Download Annotated Video",
                    data=video_bytes,
                    file_name="ppe_detection.mp4",
                    mime="video/mp4"
                )

            Path(output_path).unlink(missing_ok=True)

            if video_reports:

                st.subheader("Video PPE Analytics")

                df = pd.DataFrame(video_reports)

                st.dataframe(
                    df,
                    use_container_width=True,
                    hide_index=True
                )

                st.metric(
                    "Total processed frames",
                    frame_number
                )

            else:

                st.warning("No persons detected in the video.")
