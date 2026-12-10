# Visage Emotion Studio

A local multimodal expression project with separate face, text, and speech classifiers.

## Install and run

The face model uses the existing Keras/OpenCV environment. Install the optional text and speech model dependencies once:

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements-multimodal.txt
.\venv\Scripts\python.exe server.py
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). Allow camera or microphone access when using those inputs.

## Input modes

- **Face:** uses the local `model.h5` and Haar cascade. Live analysis starts when the camera starts and sends a frame about every 1.4 seconds. The largest detected face is analyzed.
- **Text:** analyzes up to 2,000 characters of English text with [j-hartmann/emotion-english-distilroberta-base](https://huggingface.co/j-hartmann/emotion-english-distilroberta-base), which predicts seven labels.
- **Speech:** records a short clip or accepts a browser-supported audio file (0.5–30 seconds). Audio is converted in the browser to 16 kHz mono WAV, then analyzed with [superb/wav2vec2-base-superb-er](https://huggingface.co/superb/wav2vec2-base-superb-er), an English four-class IEMOCAP speech model.
- **Together:** runs the face and speech models in the same session and reports whether their top labels agree on a shared class. It keeps each model's scores separate; it does not average scores from different classifiers.

The text and speech checkpoints download from Hugging Face on their first use and are cached locally. The first request can take a while. Inputs are sent to the local server for inference and are not stored by this app. Face, text, and speech use different models and label sets; their raw scores should not be compared directly. The Together view only checks agreement between top labels that exist in both the face and speech label sets; it is not a fused or calibrated emotion score. The speech model is an English four-class model trained on IEMOCAP, while the text model predicts seven labels.

## API

- `GET /api/health` reports available model modes.
- `POST /api/predict` accepts a JPEG/PNG face frame.
- `POST /api/predict/text` accepts `{"text":"..."}` JSON.
- `POST /api/predict/speech` accepts uncompressed 16-bit PCM WAV.

`main.py` remains the original standalone OpenCV face detection window.

## Interpretation

These models predict learned expression or emotion labels from visual, written, and acoustic patterns. Results can be uncertain and should not be treated as reliable measurements of a person’s internal emotional state.

## Artwork

The interface uses downloaded color SVGs from [OpenMoji](https://openmoji.org/) (cat face, camera, cherry blossom, memo, speech balloon, and musical note). OpenMoji is licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The artwork is kept unmodified in `frontend/assets/` and credited in the page footer. The sidebar uses the downloaded [Lucide menu icon](https://github.com/lucide-icons/lucide/blob/main/icons/menu.svg), licensed under the [ISC License](https://github.com/lucide-icons/lucide/blob/main/LICENSE).
