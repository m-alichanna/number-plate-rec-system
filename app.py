from flask import Flask, render_template, request, Response as FlaskResponse, redirect, url_for
import os
import cv2
import easyocr
from ultralytics import YOLO
import uuid
import queue
from typing import Generator, Union, Tuple

app = Flask(__name__)

# Upload folder
UPLOAD_FOLDER: str = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load YOLO model
model: YOLO = YOLO("best.pt")  # Replace with your trained YOLO model path

# Load OCR
reader: easyocr.Reader = easyocr.Reader(['en'])

# Queue to store logs with type annotation
log_queue: queue.Queue[str] = queue.Queue()


# Function to push logs
def push_log(message: str) -> None:
    """Add a log message to the queue."""
    log_queue.put(message)


# Generator to fetch logs for sidebar (SSE)
def generate_logs() -> Generator[str, None, None]:
    """Server-Sent Events generator for logs."""
    while True:
        msg: str = log_queue.get()
        yield f"data:{msg}\n\n"


# Home page (landing page with welcome overlay)
@app.route("/")
def landing() -> str:
    return render_template("video.html")  # First page with welcome overlay


# Main index page after clicking overlay
@app.route("/index")
def index() -> str:
    return render_template("index.html")


# Description page
@app.route("/description")
def description() -> str:
    return render_template("description.html")


# FYP Developers page
@app.route("/fyp")
def fyp() -> str:
    return render_template("fyp.html")


# Upload route
@app.route("/upload", methods=["POST"])
def upload() -> FlaskResponse:
    """Upload a video file and redirect to streaming."""
    file = request.files.get("file")
    if not file or not file.filename:
        return "No file selected", 400  # type: ignore

    # Ensure filename is str
    filename: str = file.filename or "file.mp4"

    ext: str = os.path.splitext(filename)[1]
    unique_filename: str = str(uuid.uuid4()) + ext
    filepath: str = os.path.join(UPLOAD_FOLDER, unique_filename)
    file.save(filepath)

    return redirect(url_for("stream_video", filename=unique_filename))


# Video streaming generator
def gen_frames(filepath: str) -> Generator[bytes, None, None]:
    """Generate frames with YOLO + OCR detection for video streaming."""
    cap: cv2.VideoCapture = cv2.VideoCapture(filepath)
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        # YOLO + OCR detection
        results = model(frame)
        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                crop = frame[y1:y2, x1:x2]

                ocr_result = reader.readtext(crop)
                plate_text: str = ocr_result[0][-2] if len(ocr_result) > 0 else ""

                # Draw rectangle and text
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, plate_text, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

                # Push logs to queue
                push_log(f"Detected: {plate_text} at [{x1},{y1},{x2},{y2}]")

        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes: bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
    cap.release()


# Streaming route for video
@app.route("/video_stream/<filename>")
def stream_video(filename: str) -> FlaskResponse:
    filepath: str = os.path.join(UPLOAD_FOLDER, filename)
    return FlaskResponse(gen_frames(filepath),
                         mimetype='multipart/x-mixed-replace; boundary=frame')


# Streaming route for logs (Server-Sent Events)
@app.route('/logs')
def logs() -> FlaskResponse:
    return FlaskResponse(generate_logs(), mimetype='text/event-stream')


if __name__ == "__main__":
    app.run(debug=True)