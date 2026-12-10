const video = document.querySelector('#camera');
const stage = document.querySelector('#video-stage');
const startButton = document.querySelector('#start-button');
const analyzeButton = document.querySelector('#analyze-button');
const cameraLabel = document.querySelector('#camera-label');
const cameraState = document.querySelector('.camera-state');
const toast = document.querySelector('#toast');
const analysisIntervalMs = 1400;
let stream = null;
let facingMode = 'user';
let toastTimer;
let analysisTimer = null;
let analysisInProgress = false;
let modelErrorNotified = false;
let latestFacePrediction = null;
let latestSpeechPrediction = null;
let capturedFacePrediction = null;

async function checkModelService() {
  const status = document.querySelector('#model-status');
  const dot = document.querySelector('#model-dot');
  try {
    const response = await fetch('/api/health');
    if (!response.ok) throw new Error('offline');
    const health = await response.json();
    const extrasReady = health.modalities?.text?.status !== 'dependencies_missing';
    document.querySelector('#model-card-title').textContent = 'Local emotion models';
    status.textContent = extrasReady ? 'Face · text · speech ready' : 'Install text & speech models';
    dot.classList.add('connected');
    dot.classList.remove('disconnected');
  } catch {
    status.textContent = 'Local service unavailable';
    dot.classList.add('disconnected');
    dot.classList.remove('connected');
  }
}
checkModelService();

function notify(message) {
  toast.textContent = message;
  toast.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toast.classList.remove('show'), 3800);
}

function updateResolution() {
  document.querySelector('#resolution').textContent = `${video.videoWidth} × ${video.videoHeight}`;
}

function setWaiting(title, message) {
  document.querySelector('#result-content').hidden = true;
  document.querySelector('#result-empty').hidden = false;
  document.querySelector('#result-message-title').textContent = title;
  document.querySelector('#result-message').textContent = message;
}

async function startCamera() {
  if (!navigator.mediaDevices?.getUserMedia) {
    notify('Camera access needs HTTPS or localhost, and a browser that supports camera input.');
    return;
  }
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode, width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false,
    });
    video.srcObject = stream;
    await video.play();
    stage.classList.add('active');
    cameraState.classList.add('live');
    cameraLabel.textContent = 'Camera live';
    document.querySelector('#session-label').textContent = 'LIVE ANALYSIS';
    document.querySelector('.session-pill').classList.add('live');
    startButton.innerHTML = '<span>■</span> Stop camera';
    analyzeButton.disabled = false;
    analyzeButton.innerHTML = '<span>✳</span> Analyze now';
    video.addEventListener('loadedmetadata', updateResolution, { once: true });
    updateResolution();
    setWaiting('Looking for a face', 'Live analysis runs automatically while the camera is on.');
    modelErrorNotified = false;
    runAnalysis();
    analysisTimer = setInterval(runAnalysis, analysisIntervalMs);
  } catch (error) {
    stream?.getTracks().forEach(track => track.stop());
    stream = null;
    const message = error.name === 'NotAllowedError'
      ? 'Camera permission was denied. Allow access in your browser settings and try again.'
      : 'Could not start the camera. Check that it is connected and not in use by another app.';
    notify(message);
  }
}

function stopCamera() {
  if (analysisTimer !== null) clearInterval(analysisTimer);
  analysisTimer = null;
  stream?.getTracks().forEach(track => track.stop());
  stream = null;
  video.srcObject = null;
  stage.classList.remove('active');
  cameraState.classList.remove('live');
  cameraLabel.textContent = 'Camera off';
  document.querySelector('#session-label').textContent = 'SESSION IDLE';
  document.querySelector('.session-pill').classList.remove('live');
  document.querySelector('#resolution').textContent = '— × —';
  startButton.innerHTML = '<span>▶</span> Start camera';
  analyzeButton.innerHTML = '<span>✳</span> Analyze frame';
  analyzeButton.disabled = true;
  setWaiting('Camera paused', 'Start the camera and live analysis will begin automatically.');
  if (activeMode === 'combined') {
    latestFacePrediction = null;
    updateCombinedReadout();
  }
}

async function runAnalysis() {
  if (!stream || analysisInProgress || document.hidden || video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) return;
  analysisInProgress = true;
  analyzeButton.disabled = true;
  const canvas = document.querySelector('#capture');
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;

  try {
    const context = canvas.getContext('2d', { willReadFrequently: false });
    context.drawImage(video, 0, 0, canvas.width, canvas.height);
    const blob = await new Promise(resolve => canvas.toBlob(resolve, 'image/jpeg', 0.82));
    if (!blob) throw new Error('Could not capture a frame from the camera.');

    const response = await fetch('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'image/jpeg' },
      body: blob,
    });
    const result = await response.json();
    if (response.status === 422) {
      if (activeMode === 'combined') {
        latestFacePrediction = null;
        updateCombinedReadout();
      }
      setWaiting('No face detected', 'Face the camera and try moving into brighter light.');
      return;
    }
    if (!response.ok) throw new Error(result.error ?? `Model service returned HTTP ${response.status}.`);

    showResult(result);
    modelErrorNotified = false;
  } catch (error) {
    if (activeMode === 'combined') {
      latestFacePrediction = null;
      updateCombinedReadout();
    }
    setWaiting('Analysis unavailable', 'Check that the local emotion model service is running.');
    if (!modelErrorNotified) {
      const message = error instanceof TypeError
        ? 'Could not reach the local model service. Start it with python server.py.'
        : error.message;
      notify(message);
      modelErrorNotified = true;
    }
  } finally {
    analysisInProgress = false;
    analyzeButton.disabled = !stream;
  }
}

function showResult(result) {
  const scores = result.scores ?? result.predictions;
  if (!scores || typeof scores !== 'object') throw new Error('The model response did not include emotion scores.');
  const emojis = { Angry: '😠', Disgust: '😣', Fear: '😨', Happy: '😊', Neutral: '😐', Sad: '😢', Surprise: '😲' };
  const defaultLabels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise'];
  const entries = Array.isArray(scores)
    ? scores.map((score, index) => [result.labels?.[index] ?? defaultLabels[index], score])
    : Object.entries(scores);
  const validEntries = entries.filter(([name, score]) => typeof name === 'string' && Number.isFinite(Number(score)));
  if (validEntries.length === 0) throw new Error('The model returned no valid emotion scores.');
  const sorted = validEntries.sort((a, b) => Number(b[1]) - Number(a[1]));
  const [label, value] = sorted[0];
  latestFacePrediction = getTopPrediction(result);
  if (activeMode === 'combined') updateCombinedReadout();
  const toPercent = score => Math.max(0, Math.min(100, Number(score) <= 1 ? Number(score) * 100 : Number(score)));
  const confidence = toPercent(value);
  document.querySelector('#result-empty').hidden = true;
  document.querySelector('#result-content').hidden = false;
  document.querySelector('#result-label').textContent = label;
  document.querySelector('#result-emoji').textContent = emojis[label] ?? '✳';
  document.querySelector('#result-score').textContent = `${confidence.toFixed(1)}%`;
  document.querySelector('#result-time').textContent = new Date().toLocaleTimeString();
  document.querySelector('#scores').innerHTML = sorted.map(([name, score], index) => {
    const percent = toPercent(score);
    return `<div class="score-row ${index === 0 ? 'top' : ''}"><span>${name}</span><div class="score-track"><div class="score-fill" style="width:${percent}%"></div></div><span class="score-value">${percent.toFixed(1)}%</span></div>`;
  }).join('');
}

function getTopPrediction(result) {
  const entry = Object.entries(result.scores ?? {})
    .filter(([label, score]) => typeof label === 'string' && Number.isFinite(Number(score)))
    .sort((a, b) => Number(b[1]) - Number(a[1]))[0];
  if (!entry) return null;
  const raw = entry[0].replaceAll('_', ' ').trim();
  const key = raw.toLowerCase();
  const display = {
    ang: 'Angry', anger: 'Angry', angry: 'Angry',
    hap: 'Happy', happy: 'Happy', happiness: 'Happy',
    neu: 'Neutral', neutral: 'Neutral',
    sad: 'Sad', sadness: 'Sad',
  }[key] ?? `${raw.charAt(0).toUpperCase()}${raw.slice(1)}`;
  const comparable = {
    ang: 'angry', anger: 'angry', angry: 'angry',
    hap: 'happy', happy: 'happy', happiness: 'happy',
    neu: 'neutral', neutral: 'neutral',
    sad: 'sad', sadness: 'sad',
  }[key] ?? null;
  return { label: display, comparable };
}

function updateCombinedReadout() {
  const face = capturedFacePrediction ?? latestFacePrediction;
  const voice = latestSpeechPrediction;
  const title = document.querySelector('#combined-title');
  if (!title) return;
  document.querySelector('#combined-face-cue').textContent = `Face: ${face?.label ?? 'waiting'}`;
  document.querySelector('#combined-voice-cue').textContent = `Voice: ${voice?.label ?? 'waiting'}`;

  if (!face || !voice) {
    title.textContent = face ? 'Face readout ready' : voice ? 'Voice readout ready' : 'Waiting for both inputs';
    document.querySelector('#combined-description').textContent = face
      ? 'Face result is ready. Record or choose a voice clip and analyze it to compare the leading labels.'
      : voice
        ? 'Voice result is ready. Start the camera and wait for a face result to compare the leading labels.'
        : 'Start the camera, record a voice clip, then analyze the recording to compare the models’ leading labels.';
    return;
  }

  if (face.comparable && face.comparable === voice.comparable) {
    title.textContent = `Both models selected ${face.label}.`;
    document.querySelector('#combined-description').textContent = 'The face and voice models share the same top label for these inputs. This is model agreement, not a measurement of someone’s emotional state.';
  } else {
    title.textContent = 'The models selected different top labels.';
    document.querySelector('#combined-description').textContent = `Face selected ${face.label}; voice selected ${voice.label}. The models use different training data and label sets, so their scores are kept separate.`;
  }
}

startButton.addEventListener('click', () => stream ? stopCamera() : startCamera());
analyzeButton.addEventListener('click', () => runAnalysis());

document.querySelector('#flip-button').addEventListener('click', async () => {
  if (!stream) {
    facingMode = facingMode === 'user' ? 'environment' : 'user';
    notify(`Camera set to ${facingMode === 'user' ? 'front' : 'rear'} facing.`);
    return;
  }
  stopCamera();
  facingMode = facingMode === 'user' ? 'environment' : 'user';
  await startCamera();
});

window.addEventListener('pagehide', stopCamera);

const textInput = document.querySelector('#text-input');
const textAnalyzeButton = document.querySelector('#text-analyze');
const speechAnalyzeButton = document.querySelector('#speech-analyze');
const audioUpload = document.querySelector('#audio-upload');
const audioStatus = document.querySelector('#audio-status');
const audioPreview = document.querySelector('#audio-preview');
let selectedAudio = null;
let recorder = null;
let recorderStream = null;
let recorderParts = [];
let recordingLimit = null;
let audioPreviewUrl = null;

textInput.addEventListener('input', () => {
  document.querySelector('#text-count').textContent = `${textInput.value.length.toLocaleString()} / 2,000`;
});

function renderModalityOutput(container, result) {
  const entries = Object.entries(result.scores ?? {})
    .filter(([label, score]) => typeof label === 'string' && Number.isFinite(Number(score)))
    .sort((a, b) => Number(b[1]) - Number(a[1]));
  if (entries.length === 0) throw new Error('The model returned no emotion scores.');

  const toPercent = score => Math.max(0, Math.min(100, Number(score) <= 1 ? Number(score) * 100 : Number(score)));
  const emotionNames = {
    ang: 'Anger', angry: 'Anger', anger: 'Anger',
    dis: 'Disgust', disgust: 'Disgust',
    fea: 'Fear', fear: 'Fear',
    hap: 'Happy', happy: 'Happy', joy: 'Joy',
    neu: 'Neutral', neutral: 'Neutral',
    sad: 'Sadness', sadness: 'Sadness',
    sur: 'Surprise', surprise: 'Surprise',
  };
  const displayLabel = label => emotionNames[label.toLowerCase()] ?? `${label.charAt(0).toUpperCase()}${label.slice(1)}`;
  const top = document.createElement('div');
  top.className = 'modality-result-top';
  top.innerHTML = '<span class="modality-result-sparkle"><img src="/assets/cherry-blossom.svg" alt=""></span><span class="modality-top-copy"><small>TOP MODEL PREDICTION</small><b></b></span><strong></strong>';
  top.querySelector('b').textContent = displayLabel(entries[0][0].replaceAll('_', ' '));
  top.querySelector('strong').textContent = `${toPercent(entries[0][1]).toFixed(1)}%`;

  const list = document.createElement('div');
  list.className = 'modality-score-list';
  for (const [label, score] of entries) {
    const percent = toPercent(score);
    const row = document.createElement('div');
    row.className = 'modality-score-row';
    row.innerHTML = '<span class="modality-score-label"></span><span class="modality-score-track"><i></i></span><span class="modality-score-value"></span>';
    row.querySelector('.modality-score-label').textContent = displayLabel(label.replaceAll('_', ' '));
    row.querySelector('.modality-score-track i').style.width = `${percent}%`;
    row.querySelector('.modality-score-value').textContent = `${percent.toFixed(1)}%`;
    list.append(row);
  }

  const model = document.createElement('p');
  model.className = 'modality-model-name';
  model.textContent = `Model: ${result.model ?? 'emotion classifier'}`;
  container.replaceChildren(top, list, model);
  container.hidden = false;
}

async function postJson(url, payload) {
  const response = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error ?? `Request failed (${response.status}).`);
  return result;
}

textAnalyzeButton.addEventListener('click', async () => {
  textAnalyzeButton.disabled = true;
  const output = document.querySelector('#text-output');
  output.hidden = false;
  output.textContent = 'Warming up the text model… this may take a little while the first time.';
  try {
    const result = await postJson('/api/predict/text', { text: textInput.value });
    renderModalityOutput(output, result);
  } catch (error) {
    output.textContent = error instanceof TypeError
      ? 'Could not reach the local model service. Start it with python server.py.'
      : error.message;
  } finally {
    textAnalyzeButton.disabled = false;
  }
});

function releaseRecorderStream() {
  recorderStream?.getTracks().forEach(track => track.stop());
  recorderStream = null;
}

function setAudioSource(blob, name) {
  selectedAudio = blob;
  latestSpeechPrediction = null;
  capturedFacePrediction = activeMode === 'combined' ? latestFacePrediction : null;
  audioStatus.textContent = `${name} · ${(blob.size / 1024).toFixed(0)} KB`;
  speechAnalyzeButton.disabled = false;
  audioPreviewUrl && URL.revokeObjectURL(audioPreviewUrl);
  audioPreviewUrl = URL.createObjectURL(blob);
  audioPreview.src = audioPreviewUrl;
  audioPreview.hidden = false;
  document.querySelector('#speech-output').hidden = true;
  updateCombinedReadout();
}

async function startRecording() {
  if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
    audioStatus.textContent = 'Voice recording is not supported in this browser. Choose an audio file instead.';
    return;
  }
  try {
    recorderStream = await navigator.mediaDevices.getUserMedia({ audio: true });
    recorderParts = [];
    recorder = new MediaRecorder(recorderStream);
    recorder.addEventListener('dataavailable', event => {
      if (event.data.size) recorderParts.push(event.data);
    });
    recorder.addEventListener('stop', () => {
      const recording = new Blob(recorderParts, { type: recorder.mimeType || 'audio/webm' });
      releaseRecorderStream();
      document.querySelector('#record-button').innerHTML = '<span>●</span> Record again';
      if (recording.size) setAudioSource(recording, 'Voice recording');
      clearTimeout(recordingLimit);
      recordingLimit = null;
    }, { once: true });
    recorder.start();
    document.querySelector('#record-button').innerHTML = '<span>■</span> Stop recording';
    audioStatus.textContent = 'Recording… up to 20 seconds';
    speechAnalyzeButton.disabled = true;
    recordingLimit = setTimeout(() => stopRecording(), 20000);
  } catch (error) {
    releaseRecorderStream();
    speechAnalyzeButton.disabled = !selectedAudio;
    audioStatus.textContent = error.name === 'NotAllowedError'
      ? 'Microphone permission was denied. Allow access or choose an audio file.'
      : 'Could not start the microphone. Choose an audio file instead.';
  }
}

function stopRecording() {
  if (recorder?.state === 'recording') recorder.stop();
}

document.querySelector('#record-button').addEventListener('click', () => {
  if (recorder?.state === 'recording') stopRecording();
  else startRecording();
});

audioUpload.addEventListener('change', () => {
  const file = audioUpload.files?.[0];
  if (!file) return;
  if (file.size > 20 * 1024 * 1024) {
    audioStatus.textContent = 'Audio file is too large (maximum 20 MB).';
    audioUpload.value = '';
    return;
  }
  setAudioSource(file, file.name);
});

async function audioBlobToWav16k(blob) {
  const AudioContextClass = window.AudioContext || window.webkitAudioContext;
  if (!AudioContextClass || !window.OfflineAudioContext) throw new Error('Audio conversion is not supported in this browser.');
  const context = new AudioContextClass();
  let decoded;
  try {
    decoded = await context.decodeAudioData(await blob.arrayBuffer());
  } catch {
    throw new Error('Could not read this audio file. Try WAV, MP3, M4A, OGG, or WebM audio.');
  } finally {
    await context.close();
  }
  if (decoded.duration < 0.5 || decoded.duration > 30) throw new Error('Choose or record between 0.5 and 30 seconds of audio.');

  const outputLength = Math.ceil(decoded.duration * 16000);
  const offline = new OfflineAudioContext(1, outputLength, 16000);
  const source = offline.createBufferSource();
  source.buffer = decoded;
  source.connect(offline.destination);
  source.start(0);
  const rendered = await offline.startRendering();
  const samples = rendered.getChannelData(0);
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const writeText = (offset, value) => [...value].forEach((char, index) => view.setUint8(offset + index, char.charCodeAt(0)));
  writeText(0, 'RIFF');
  view.setUint32(4, 36 + samples.length * 2, true);
  writeText(8, 'WAVE');
  writeText(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, 16000, true);
  view.setUint32(28, 32000, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeText(36, 'data');
  view.setUint32(40, samples.length * 2, true);
  let offset = 44;
  for (const sample of samples) {
    const value = Math.max(-1, Math.min(1, sample));
    view.setInt16(offset, value < 0 ? value * 32768 : value * 32767, true);
    offset += 2;
  }
  return new Blob([buffer], { type: 'audio/wav' });
}

speechAnalyzeButton.addEventListener('click', async () => {
  if (!selectedAudio) return;
  if (activeMode === 'combined') {
    capturedFacePrediction ??= latestFacePrediction;
    latestSpeechPrediction = null;
    updateCombinedReadout();
  }
  speechAnalyzeButton.disabled = true;
  const output = document.querySelector('#speech-output');
  output.hidden = false;
  output.textContent = 'Preparing your audio for the speech model…';
  try {
    const wav = await audioBlobToWav16k(selectedAudio);
    output.textContent = 'Warming up the speech model and listening… this may take a little while the first time.';
    const response = await fetch('/api/predict/speech', {
      method: 'POST',
      headers: { 'Content-Type': 'audio/wav' },
      body: wav,
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error ?? `Request failed (${response.status}).`);
    latestSpeechPrediction = getTopPrediction(result);
    updateCombinedReadout();
    renderModalityOutput(output, result);
  } catch (error) {
    output.textContent = error instanceof TypeError
      ? 'Could not reach the local model service. Start it with python server.py.'
      : error.message;
  } finally {
    speechAnalyzeButton.disabled = !selectedAudio;
  }
});

window.addEventListener('pagehide', () => {
  stopRecording();
  releaseRecorderStream();
  if (audioPreviewUrl) URL.revokeObjectURL(audioPreviewUrl);
});

const modeTabs = [...document.querySelectorAll('.mode-tab')];
const faceMode = document.querySelector('#face-mode');
const textSpeechMode = document.querySelector('#text-speech-mode');
const textCard = document.querySelector('#text-mode');
const speechCard = document.querySelector('#speech-mode');
const workspaceContent = document.querySelector('#workspace-content');
const aboutPage = document.querySelector('#about-page');
const aboutLink = document.querySelector('[data-about-link]');
const combinedReadout = document.querySelector('#combined-readout');
let activeMode = 'face';

const modeCopy = {
  face: {
    eyebrow: 'YOUR LITTLE EXPRESSION STUDIO',
    title: 'Curious about expressions?<br><em>Let’s take a little look.</em>',
    description: 'Settle in, turn on your camera, and explore what the model notices.',
    session: 'SESSION IDLE',
    breadcrumb: 'Face studio',
    privacy: 'LOCAL ANALYSIS',
  },
  text: {
    eyebrow: 'A LITTLE SPACE TO EXPRESS',
    title: 'Put a thought into words.<br><em>See what the model notices.</em>',
    description: 'Write a short thought and let the English text model explore its tone.',
    session: 'TEXT MODE',
    breadcrumb: 'Text studio',
    privacy: 'LOCAL ANALYSIS',
  },
  speech: {
    eyebrow: 'A LITTLE SPACE TO EXPRESS',
    title: 'There’s a story in every voice.<br><em>Let’s listen gently.</em>',
    description: 'Record or choose a short clip to explore vocal expression.',
    session: 'VOICE MODE',
    breadcrumb: 'Voice studio',
    privacy: 'LOCAL ANALYSIS',
  },
  combined: {
    eyebrow: 'TWO SIGNALS, ONE SESSION',
    title: 'Face + voice.<br><em>Read both side by side.</em>',
    description: 'Keep the camera on, record a short voice clip, and compare the two model outputs.',
    session: 'TOGETHER MODE',
    breadcrumb: 'Face + voice',
    privacy: 'LOCAL ANALYSIS',
  },
};

function selectMode(mode, { updateUrl = true } = {}) {
  if (!modeCopy[mode]) return;
  if (['face', 'combined'].includes(activeMode) && !['face', 'combined'].includes(mode) && stream) stopCamera();
  if (['speech', 'combined'].includes(activeMode) && !['speech', 'combined'].includes(mode) && recorder?.state === 'recording') stopRecording();
  if (mode === 'combined' && activeMode !== 'combined') {
    latestFacePrediction = null;
    latestSpeechPrediction = null;
    capturedFacePrediction = null;
    document.querySelector('#speech-output').hidden = true;
    setWaiting('Waiting for a combined sample', 'Start the camera to begin face analysis.');
  }
  activeMode = mode;
  workspaceContent.hidden = false;
  workspaceContent.classList.toggle('combined-layout', mode === 'combined');
  aboutPage.hidden = true;
  faceMode.hidden = !['face', 'combined'].includes(mode);
  textSpeechMode.hidden = !['text', 'speech', 'combined'].includes(mode);
  textCard.hidden = mode !== 'text';
  speechCard.hidden = !['speech', 'combined'].includes(mode);
  combinedReadout.hidden = mode !== 'combined';
  if (mode === 'combined') updateCombinedReadout();

  document.querySelector('#hero-eyebrow').textContent = modeCopy[mode].eyebrow;
  document.querySelector('#hero-title').innerHTML = modeCopy[mode].title;
  document.querySelector('#hero-description').textContent = modeCopy[mode].description;
  document.querySelector('#modality-title').textContent = mode === 'text' ? 'Find a feeling in words' : mode === 'combined' ? 'Add a voice sample' : 'Let your voice be heard';
  document.querySelector('#modality-eyebrow').textContent = mode === 'text' ? 'TEXT MODEL · ENGLISH' : mode === 'combined' ? 'VOICE INPUT · ENGLISH' : 'SPEECH MODEL · ENGLISH';
  document.querySelector('#modality-description').textContent = mode === 'text'
    ? 'Write a short thought and let the text model explore its tone.'
    : mode === 'combined'
      ? 'Record a short clip while the camera is running, then analyze the voice to compare leading labels.'
      : 'Record a short clip or choose an audio file. We analyze vocal sound, not the words.';
  document.querySelector('#session-label').textContent = ['face', 'combined'].includes(mode) && stream ? 'LIVE ANALYSIS' : modeCopy[mode].session;
  document.querySelector('#breadcrumb-current').textContent = modeCopy[mode].breadcrumb;
  document.querySelector('#privacy-label').textContent = modeCopy[mode].privacy;
  document.querySelector('.session-pill').classList.toggle('live', ['face', 'combined'].includes(mode) && Boolean(stream));

  modeTabs.forEach(tab => {
    const selected = tab.dataset.mode === mode;
    tab.classList.toggle('active', selected);
    tab.setAttribute('aria-selected', String(selected));
    tab.tabIndex = selected ? 0 : -1;
  });
  document.querySelectorAll('.nav-item[data-mode-link]').forEach(link => {
    const selected = link.dataset.modeLink === mode;
    link.classList.toggle('active', selected);
    const indicator = link.querySelector('.nav-indicator');
    if (indicator) indicator.remove();
    if (selected) link.insertAdjacentHTML('beforeend', '<span class="nav-indicator"></span>');
  });
  aboutLink.classList.remove('active');
  aboutLink.querySelector('.nav-indicator')?.remove();
  if (updateUrl) history.replaceState(null, '', `#${mode}-mode`);
}

function selectAbout({ updateUrl = true, closeMenu = true } = {}) {
  if (stream) stopCamera();
  if (recorder?.state === 'recording') stopRecording();
  workspaceContent.hidden = true;
  aboutPage.hidden = false;
  document.querySelector('#breadcrumb-current').textContent = 'About Visage';
  document.querySelector('#privacy-label').textContent = 'ABOUT THIS PROJECT';
  document.querySelectorAll('.nav-item[data-mode-link]').forEach(link => {
    link.classList.remove('active');
    link.querySelector('.nav-indicator')?.remove();
  });
  aboutLink.classList.add('active');
  if (!aboutLink.querySelector('.nav-indicator')) {
    aboutLink.insertAdjacentHTML('beforeend', '<span class="nav-indicator"></span>');
  }
  if (updateUrl) history.replaceState(null, '', '#about');
  if (closeMenu && window.matchMedia('(max-width: 800px)').matches) setMenuState(false);
}

modeTabs.forEach((tab, index) => {
  tab.addEventListener('click', () => selectMode(tab.dataset.mode));
  tab.addEventListener('keydown', event => {
    if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return;
    event.preventDefault();
    const step = event.key === 'ArrowRight' ? 1 : -1;
    const next = modeTabs[(index + step + modeTabs.length) % modeTabs.length];
    next.focus();
    selectMode(next.dataset.mode);
  });
});

document.querySelectorAll('[data-mode-link]').forEach(link => {
  link.addEventListener('click', event => {
    event.preventDefault();
    selectMode(link.dataset.modeLink);
    if (window.matchMedia('(max-width: 800px)').matches) setMenuState(false);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  });
});

aboutLink.addEventListener('click', event => {
  event.preventDefault();
  selectAbout();
  window.scrollTo({ top: 0, behavior: 'smooth' });
});

const initialMode = window.location.hash === '#combined-mode' ? 'combined'
  : window.location.hash === '#text-mode' ? 'text'
    : window.location.hash === '#speech-mode' ? 'speech' : 'face';
selectMode(initialMode, { updateUrl: false });
if (window.location.hash === '#about') selectAbout({ updateUrl: false, closeMenu: false });

const appShell = document.querySelector('.app-shell');
const sidebar = document.querySelector('#sidebar');
const menuToggles = [...document.querySelectorAll('.menu-toggle')];
const mobileMenuToggle = document.querySelector('#menu-toggle');
const sidebarClose = document.querySelector('#sidebar-close');
const menuBackdrop = document.querySelector('#menu-backdrop');
const isMobileLayout = () => window.matchMedia('(max-width: 800px)').matches;

function setMenuState(open) {
  if (isMobileLayout()) {
    sidebar.classList.toggle('mobile-open', open);
    appShell.classList.remove('sidebar-collapsed');
    menuBackdrop.hidden = !open;
  } else {
    appShell.classList.toggle('sidebar-collapsed', !open);
    sidebar.classList.remove('mobile-open');
    menuBackdrop.hidden = true;
  }
  menuToggles.forEach(menuToggle => {
    menuToggle.setAttribute('aria-expanded', String(open));
    menuToggle.setAttribute('aria-label', isMobileLayout()
    ? (open ? 'Close sidebar' : 'Open sidebar')
    : (open ? 'Collapse sidebar' : 'Expand sidebar'));
  });
}

menuToggles.forEach(menuToggle => menuToggle.addEventListener('click', () => {
  const currentlyOpen = isMobileLayout()
    ? sidebar.classList.contains('mobile-open')
    : !appShell.classList.contains('sidebar-collapsed');
  setMenuState(!currentlyOpen);
}));

menuBackdrop.addEventListener('click', () => {
  setMenuState(false);
  mobileMenuToggle.focus();
});

sidebarClose.addEventListener('click', () => {
  setMenuState(false);
  mobileMenuToggle.focus();
});

window.addEventListener('keydown', event => {
  if (event.key === 'Escape' && sidebar.classList.contains('mobile-open')) {
    setMenuState(false);
    mobileMenuToggle.focus();
  }
});

window.addEventListener('resize', () => setMenuState(!isMobileLayout()));
setMenuState(!isMobileLayout());
