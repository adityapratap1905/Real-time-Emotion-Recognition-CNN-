"""Local web server for the Visage frontend and emotion CNN."""

from __future__ import annotations

import json
import os
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
from keras.models import load_model
from keras.preprocessing.image import img_to_array
from multimodal_models import ModelUnavailable, modality_status, predict_speech, predict_text

BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BASE_DIR / "frontend"
MODEL_PATH = BASE_DIR / "model.h5"
CASCADE_PATH = BASE_DIR / "haarcascade_frontalface_default.xml"
EMOTIONS = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]
MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_SPEECH_BYTES = 12 * 1024 * 1024

if not MODEL_PATH.is_file():
    raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

face_detector = cv2.CascadeClassifier(str(CASCADE_PATH))
if face_detector.empty():
    raise RuntimeError(f"Could not load face detector: {CASCADE_PATH}")

emotion_model = load_model(str(MODEL_PATH))
model_lock = Lock()


class VisageHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(FRONTEND_DIR), **kwargs)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def send_json(self, status: int, data: dict):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/health":
            return self.send_json(200, {
                "status": "ok",
                "model": "Emotion CNN",
                "classes": EMOTIONS,
                "modalities": {
                    "face": {"status": "ready", "model": "Local Emotion CNN"},
                    **modality_status(),
                },
            })
        if self.path == "/":
            self.path = "/index.html"
        return super().do_GET()

    def do_POST(self):
        if self.path == "/api/predict/text":
            return self.handle_text_prediction()
        if self.path == "/api/predict/speech":
            return self.handle_speech_prediction()
        if self.path != "/api/predict":
            return self.send_json(404, {"error": "Endpoint not found."})

        content_length = self.headers.get("Content-Length")
        try:
            size = int(content_length or "0")
        except ValueError:
            return self.send_json(400, {"error": "Invalid Content-Length."})
        if size <= 0:
            return self.send_json(400, {"error": "Send a JPEG or PNG image in the request body."})
        if size > MAX_IMAGE_BYTES:
            return self.send_json(413, {"error": "Image is too large. Maximum size is 8 MB."})

        image_bytes = self.rfile.read(size)
        image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            return self.send_json(400, {"error": "Could not read the image. Send a JPEG or PNG frame."})

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = face_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        if len(faces) == 0:
            return self.send_json(422, {"error": "No face was detected in this frame. Try better lighting and face the camera."})

        # Analyze the largest detected face to match the original single-face model flow.
        x, y, width, height = max(faces, key=lambda face: face[2] * face[3])
        face = gray[y:y + height, x:x + width]
        face = cv2.resize(face, (48, 48), interpolation=cv2.INTER_AREA)
        model_input = img_to_array(face.astype("float32") / 255.0)
        model_input = np.expand_dims(model_input, axis=0)

        try:
            with model_lock:
                scores = np.asarray(emotion_model.predict(model_input, verbose=0)[0], dtype=float)
        except Exception as exc:
            self.log_error("Model prediction failed: %s", exc)
            return self.send_json(500, {"error": "The emotion model could not analyze this frame."})

        if scores.size != len(EMOTIONS) or not np.all(np.isfinite(scores)):
            return self.send_json(500, {"error": "The model returned invalid emotion scores."})

        # Keep model scores as-is; models normally return softmax probabilities.
        return self.send_json(200, {
            "scores": {label: float(score) for label, score in zip(EMOTIONS, scores)},
            "face_count": int(len(faces)),
            "analyzed_face": "largest",
        })

    def read_request_body(self, limit: int):
        try:
            size = int(self.headers.get("Content-Length") or "0")
        except ValueError:
            self.send_json(400, {"error": "Invalid Content-Length."})
            return None
        if size <= 0:
            self.send_json(400, {"error": "Request body is empty."})
            return None
        if size > limit:
            self.send_json(413, {"error": f"Request is too large. Maximum size is {limit // (1024 * 1024)} MB."})
            return None
        return self.rfile.read(size)

    def handle_text_prediction(self):
        body = self.read_request_body(32 * 1024)
        if body is None:
            return
        try:
            payload = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return self.send_json(400, {"error": "Send a JSON object with a text field."})
        if not isinstance(payload, dict) or not isinstance(payload.get("text"), str):
            return self.send_json(400, {"error": "Send a JSON object with a text field."})
        try:
            return self.send_json(200, predict_text(payload["text"]))
        except ValueError as exc:
            return self.send_json(422, {"error": str(exc)})
        except ModelUnavailable as exc:
            return self.send_json(503, {"error": str(exc)})
        except Exception as exc:
            self.log_error("Text emotion prediction failed: %s", exc)
            return self.send_json(500, {"error": "The text emotion model could not analyze this input."})

    def handle_speech_prediction(self):
        if self.headers.get_content_type() != "audio/wav":
            return self.send_json(415, {"error": "Send uncompressed 16-bit PCM WAV audio."})
        body = self.read_request_body(MAX_SPEECH_BYTES)
        if body is None:
            return
        try:
            return self.send_json(200, predict_speech(body))
        except ValueError as exc:
            return self.send_json(422, {"error": str(exc)})
        except ModelUnavailable as exc:
            return self.send_json(503, {"error": str(exc)})
        except Exception as exc:
            self.log_error("Speech emotion prediction failed: %s", exc)
            return self.send_json(500, {"error": "The speech emotion model could not analyze this audio."})


def main():
    host = os.environ.get("VISAGE_HOST", "127.0.0.1")
    port = int(os.environ.get("VISAGE_PORT", "8000"))
    server = ThreadingHTTPServer((host, port), VisageHandler)
    print(f"Visage is ready at http://{host}:{port}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Visage.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
