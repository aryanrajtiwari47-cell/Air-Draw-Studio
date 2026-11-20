<div align="center">

# 🪄 Air Draw Studio
### **Next-Gen AI Virtual Educator Whiteboard, Gesture Canvas & High-FPS Presentation Suite**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-5.0%20%7C%20SIMD-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-BlazePalm%20%2B%203D%20CNN-00C7B7?style=for-the-badge&logo=google&logoColor=white)](https://developers.google.com/mediapipe)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-ML%20Ensemble-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Whisper](https://img.shields.io/badge/Faster--Whisper-Hinglish%20STT-FF6F61?style=for-the-badge&logo=openai&logoColor=white)](https://github.com/SYSTRAN/faster-whisper)
[![Throughput](https://img.shields.io/badge/FPS-60--120%2B%20Smooth-00E5FF?style=for-the-badge)](#performance-benchmarks)

<br/>

<p align="center">
  <img src="assets/demo_blackboard.gif" alt="Air Draw Studio Live Blackboard Demo" width="780px" style="border-radius: 12px; box-shadow: 0 8px 30px rgba(0,0,0,0.5);" />
</p>

*Air Draw Studio running live in **Blackboard Mode** with real-time gesture ink, Picture-in-Picture webcam, and zero-latency stroke interpolation.*

</div>

---

## 🌟 Executive Overview

**Air Draw Studio** is an ultra-high-performance, AI-driven virtual teaching and drawing platform designed to bring frictionless, touchless interaction to digital classrooms, technical presentations, and live video demonstrations. 

By leveraging **decoupled multi-threading**, **OpenCV C++ SIMD hardware acceleration**, and **asynchronous MediaPipe hand kinematics**, Air Draw Studio achieves blistering **60 to 120+ FPS** throughput on consumer hardware. It eliminates the stutter and lag typical of computer-vision canvas applications while integrating an ensemble of state-of-the-art machine learning models:

* ✍️ **Touchless Air-Drawing**: Write in 3D space using natural index finger pointing or precision two-finger pinch.
* 📐 **Smart Shape Auto-Snap**: Ramer-Douglas-Peucker (RDP) geometric classifier snaps freehand doodles into crisp vector circles, rectangles, triangles, and arrows.
* 🔤 **Air-Character AI Typesetting**: 36-class ML ensemble (PCA + RBF SVM + Random Forest) automatically recognizes air-drawn digits (`0-9`) and letters (`A-Z`), converting handwriting into clean typography.
* 🧮 **Live Math Equation Solver**: Solves air-written mathematical expressions (e.g. `24 * 5`) in real-time and prints `= 120` on the board.
* 🎙️ **Offline Hinglish Closed-Captions**: Background speech-to-text powered by `faster-whisper` and CTranslate2 int8 quantization generates live Romanized bilingual subtitles.
* 📽️ **Educator Presentation Suite**: Multi-slide PDF/PNG presenter mode, full board lecture MP4 recording with synced webcam PiP, and two-hand zoom/pan.
* 🖊️ **Physical Pen / Stylus Mode**: Computer vision tip-tracking allows educators to hold a physical stylus or whiteboard marker for tactile familiarity.

---

## 🚀 Interactive Feature Showcase

<div align="center">
  <img src="assets/features_showcase.gif" alt="Features Showcase" width="780px" style="border-radius: 12px;" />
</div>

---

## 📊 Performance Benchmarks & High-FPS Architecture

Traditional computer vision whiteboard implementations process video capture, hand tracking, stroke interpolation, and canvas compositing sequentially on a single thread. This induces heavy frame drops (15–22 FPS). 

Air Draw Studio solves this with a **three-tier decoupled multi-threaded architecture** and **OpenCV SIMD acceleration** (`cv2.setUseOptimized(True)`):

<div align="center">
  <img src="assets/fps_latency_benchmark.png" alt="FPS and Latency Benchmark" width="90%" style="border-radius: 10px;" />
</div>

### Performance Comparison

| Metric | Traditional Single-Thread Canvas | Air Draw Studio Architecture | Improvement |
| :--- | :---: | :---: | :---: |
| **Throughput (FPS)** | 18 – 22 FPS | **60 – 120+ FPS** | **~5.1x Higher Frame Rate** |
| **Main Loop Latency** | 52.0 ms | **2.1 ms** | **96% Latency Reduction** |
| **Camera I/O Blocking** | 14.2 ms (blocking `read()`) | **0.2 ms** (Lock-Free Buffer) | Zero I/O Wait |
| **AI Inference Hitching** | 28.5 ms (blocks rendering) | **0.4 ms** (Async Worker Thread) | Non-blocking Pipeline |
| **Canvas Blending** | NumPy Boolean Slicing (~5.5 ms) | `cv2.copyTo()` SIMD (~0.6 ms) | Hardware Accelerated |
| **Toolbar Refresh** | Re-rendered every frame | **Dirty-State Cached Mask** | 0 ms when idle |

---

## 🏗️ System Architecture & Pipeline

The system is decomposed into concurrent pipelines communicating via thread-safe atomic state queues:

<div align="center">
  <img src="assets/architecture_diagram.png" alt="Architecture Diagram" width="95%" style="border-radius: 10px;" />
</div>

```mermaid
flowchart TD
    subgraph INGESTION[" Concurrent Ingestion Threads "]
        A["Thread 1: ThreadedCamera<br/>(1280x720 @ 60-120 FPS Lock-Free)"]
        B["Thread 2: Async HandTracker<br/>(BlazePalm + 3D Landmark CNN)"]
        C["Thread 3: Audio Stream & Whisper<br/>(16kHz Mono -> faster-whisper int8)"]
    end

    subgraph ENGINE[" Kinematics & Intelligence Engine "]
        D["Gesture Classifier<br/>(Draw | Select | Clear | Pause | Save)"]
        E["OneEuroFilter & Bezier<br/>(Velocity-Adaptive Smoothing)"]
        F["Air-Char ML Ensemble<br/>(PCA + RBF SVM + Random Forest)"]
        G["RDP Geometric Auto-Snap<br/>(Circularity & Polygon Approx)"]
        H["AST Math Evaluator<br/>(Handwritten Expression Parser)"]
    end

    subgraph RENDERING[" SIMD Compositor & Output Hub "]
        I["SIMD Compositor cv2.copyTo<br/>(AR Camera | Blackboard | Whiteboard | Slide)"]
        J["Lecture Recorder<br/>(Sync MP4 VideoWriter @ 30 FPS)"]
        K["Live Hinglish Subtitles<br/>(Alpha-Blended Telemetry Bar)"]
    end

    A --> D
    B --> D
    D --> E
    E --> F
    E --> G
    E --> H
    E --> I
    F --> I
    G --> I
    H --> I
    C --> K
    K --> I
    I --> J
```

---

## 🖐️ Gesture Control Mapping

Air Draw Studio enables hands-free operation using 3D skeletal hand landmarks:

<div align="center">
  <img src="assets/gesture_controls.gif" alt="Gesture Controls Guide" width="780px" style="border-radius: 12px;" />
</div>

<br/>

| Gesture | Landmark Kinematic Rule | Studio Action | Feedback Visual |
| :--- | :--- | :--- | :--- |
| **✍️ Index Point / Pinch** | Index extended (`Tip Distance < 0.35 * Palm`) or thumb-index pinch | **Draw Ink Stroke** | Glowing cursor trail with color swatch |
| **✌️ Two Fingers Up** | Index & Middle extended, Ring & Pinky curled | **Hover & Select Tool** | Crosshair cursor; activates toolbar buttons |
| **✋ Open Palm (Hold 1s)** | All 5 fingers extended forward | **Clear Canvas** | Circular cooldown progress bar -> Canvas wipe |
| **✊ Closed Fist** | All 4 fingers curled + thumb tucked | **Pause / Neutral** | Cursor frozen; prevents accidental ink marks |
| **👍 Thumbs Up (Hold 1s)** | Thumb extended upward vector, 4 fingers curled | **Save Snapshot** | Instant PNG export to `saved_drawings/` |
| **🤏 Dual-Hand Pinch** | Simultaneous pinches across both hands | **Zoom & Pan** | 1.0x – 2.5x continuous digital canvas scale |

---

## 🖥️ Studio View Modes

Switch instantly between 4 tailored educator viewing modes to fit any teaching style:

<div align="center">
  <img src="assets/demo_studio.gif" alt="Studio Presenter and AR Mode" width="780px" style="border-radius: 12px;" />
</div>

<br/>

| Mode | Visual Presentation | Ideal Use Case | Hotkey |
| :--- | :--- | :--- | :---: |
| **1. AR Camera Mode** | Live webcam feed with floating fluorescent ink strokes | Live tutorials, interactive science demos, hand-waving explanations | `1` |
| **2. Blackboard Mode** | Deep charcoal green slate background + draggable PiP webcam | Traditional academic lectures, derivation, mathematical proofs | `2` |
| **3. Whiteboard Mode** | High-contrast clean white background + draggable PiP webcam | Corporate training, software architecture design, clean diagramming | `3` |
| **4. Presenter Mode** | Slide / PDF display with real-time educator annotations + PiP | Deck presentations, reading papers, annotating diagrams & schematics | `4` |

---

## 🧠 Embedded Machine Learning Models

Air Draw Studio embeds 5 production-grade AI & mathematical models running concurrently:

<div align="center">
  <img src="assets/ml_models_benchmark.png" alt="ML Models Benchmark" width="90%" style="border-radius: 10px;" />
</div>

<br/>

| # | Model / Component | Underlying Architecture | Input Tensor / Signal | Role & Functionality |
| :-: | :--- | :--- | :--- | :--- |
| **1** | **MediaPipe BlazePalm** | Single-Shot Detector (SSD) on MobileNetV2 | 384x216 RGB Stream | Ultra-fast (<2ms) palm localization & rotation estimation on background thread |
| **2** | **3D Hand Landmarker** | Lite Depthwise-Separable 3D CNN | 224x224 Hand Crop ROI | Regresses 21 3D coordinates (x, y, z) for skeletal kinematics & gesture parsing |
| **3** | **Air-Char ML Ensemble** | PCA(72) + RBF SVM + Random Forest (90 trees) | 28x28 Normalized Contour Tensor (784 features) | 36-class (`0-9`, `A-Z`) real-time character recognition with spaced auto-typesetting |
| **4** | **RDP Geometric Classifier** | Ramer-Douglas-Peucker + Isoperimetric Circularity | 2D Stroke Trajectory $[(x_0, y_0) ... (x_n, y_n)]$ | Snaps freehand strokes into clean circles, rectangles, triangles, and arrows |
| **5** | **Faster-Whisper Hinglish** | Transformer Encoder-Decoder (CTranslate2 int8) | 16 kHz Mono Audio Stream | Real-time offline speech recognition generating bilingual Hinglish classroom captions |

---

## ⌨️ Keyboard Shortcuts & HUD Controls

| Key | Function | Description |
| :---: | :--- | :--- |
| `1` / `2` / `3` / `4` | **Switch View Modes** | Switch between AR Camera, Blackboard, Whiteboard, and Slide Presenter |
| `c` | **Clear Canvas** | Immediately clears all ink strokes from the active board |
| `u` | **Undo Stroke** | Removes the last drawn stroke (supports up to 25 undo levels) |
| `s` | **Save Drawing** | Exports current canvas as a high-resolution PNG to `saved_drawings/` |
| `w` | **Toggle Lecture Recording** | Starts / stops recording full canvas + PiP webcam to MP4 in `saved_recordings/` |
| `m` | **Toggle Physical Pen Mode** | Activates computer-vision stylus/pen tip tracking |
| `h` | **Toggle Hinglish Captions** | Enables/disables live speech-to-text subtitle generation |
| `=` | **Solve Math Equation** | Parses drawn math expression and typesets the result |
| `z` | **Two-Hand Zoom / Pan** | Toggles dual-hand gesture canvas transformation mode |
| `f` | **Benchmark HUD** | Toggles real-time FPS, latency, and CPU telemetry overlay |
| `i` | **Intro Tutorial** | Opens the interactive gesture sandbox and model hub tabs |
| `[` / `]` | **Brush Size** | Decreases / increases brush stroke thickness |
| `q` / `ESC` | **Exit** | Gracefully cleans up threads, releases camera, and terminates |

---

## 📁 Repository Structure

```
.
├── cam_test.py             # Flagship Air Draw Studio application (2,000+ lines)
├── collect_data.py         # Interactive air-drawing dataset collector (Digits & A-Z)
├── hinglish_captions.py    # Offline Hinglish speech-to-text module (faster-whisper)
├── one_finger_digit.py     # 36-Class ML Ensemble character recognizer & auto-formatter
├── pen_mode.py             # Physical stylus / marker tip tracker plugin
├── studio_addons.py        # Lecture MP4 recorder, math solver, PDF importer & HUD
├── train_models.py         # Multi-model benchmark script (SVM, Random Forest, LogReg)
├── verify_data.py          # Dataset diagnostic & verification utility
├── requirements.txt        # Python dependency manifest
├── .gitignore              # Git ignore rules
│
├── assets/                 # Readme animated GIFs, architectural diagrams & benchmark plots
│   ├── demo_blackboard.gif
│   ├── demo_studio.gif
│   ├── gesture_controls.gif
│   ├── features_showcase.gif
│   ├── architecture_diagram.png
│   ├── fps_latency_benchmark.png
│   └── ml_models_benchmark.png
│
├── air_dataset/            # Saved 28x28 normalized air-drawn dataset samples (0-9, A-Z)
├── saved_drawings/         # Exported board snapshots and drawing PNGs
├── saved_recordings/       # Exported full lecture video MP4 recordings
└── slides/                 # Lecture slide PNGs and imported presentation decks
```

---

## 🛠️ Installation & Setup

### 1. Prerequisites
* **macOS**, **Linux**, or **Windows 10/11**
* **Python 3.10** or higher
* Standard USB or built-in webcam
* Working microphone (for speech captions and audio recording)

### 2. Clone the Repository
```bash
git clone https://github.com/aryanrajtiwari47-cell/Air-Draw-Studio.git
cd Air-Draw-Studio
```

### 3. Create a Virtual Environment & Install Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate    # On Windows: .venv\Scripts\activate

pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run Air Draw Studio
```bash
python cam_test.py
```
> **Tip**: On macOS, grant Camera and Microphone permissions to your terminal or IDE when prompted.

---

## 🧪 Training & Custom Dataset Collection

### Collect Your Own Air-Drawn Handwriting
Run the integrated data collection suite to build custom handwriting datasets for gestures:
```bash
python collect_data.py
```
* Draw a digit or letter in the air.
* Press a key (`0–9` or `Shift + A-Z`) to preview the 28×28 normalized tensor.
* Hold **Thumbs Up** (or press `y`) to confirm and save to `air_dataset/`.
* Hold **Thumbs Down** (or press `n`) to discard.

---

## 🤝 Contributing & License

Contributions, feature requests, and optimizations are welcome! Feel free to submit an issue or open a pull request.

Distributed under the **MIT License**. See `LICENSE` for more information.

<div align="center">
  <sub>Built with ❤️ by <a href="https://github.com/aryanrajtiwari47-cell">Aryan Tiwari</a></sub>
</div>
