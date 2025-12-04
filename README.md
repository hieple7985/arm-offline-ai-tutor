# Arm Offline AI Tutor

Offline AI tutor that runs **fully on Arm-based Android devices**, powered by a tiny transformer model exported from PyTorch and executed with **PyTorch Mobile Lite**.

- **Platform (MVP):** Android (tested on Pixel 8a, Redmi A5) written in Kotlin.
- **AI runtime:** TorchScript Lite model (`.ptl`) loaded with `pytorch_android_lite`.
- **Goal:** Fast, private study/chat assistant for math and basic ML concepts that works even without network connectivity.

## Project structure

```bash
arm_offline_ai/
├── mobile_app/      # Android app (Kotlin + PyTorch Lite integration)
├── python/          # TinyTutor model definition + export tooling
├── models/          # Exported on-device models (large, usually git-ignored)
└── README.md
```

### Android app (`mobile_app/`)

- Single-activity chat UI (`MainActivity`):
  - Status line shows model output shape and measured on-device latency.
  - Scrollable chat area with user/tutor message bubbles.
  - Input box + **SEND** button.
- Tiny transformer model is loaded from `app/src/main/assets/tiny_tutor_torchscript.ptl` using `LiteModuleLoader`.
- Each user question is encoded into token IDs, passed through the model, and combined with rule-based explanations to produce a short, structured answer.

### Python tooling (`python/`)

- `export_model.py` defines a small transformer (`TinyTutorModel`) and exports it as:
  - Full TorchScript model (`tiny_tutor_torchscript.pt`).
  - Optimized Lite interpreter model (`tiny_tutor_torchscript.ptl`) via `optimize_for_mobile`.
- The Lite model is the one actually used on-device.

## How to export the model

From the repo root (virtualenv recommended):

```bash
cd projects/012-arm-ai-dev/3_dev/arm_offline_ai/python
pip install -r requirements.txt
python export_model.py
```

This creates

```bash
projects/012-arm-ai-dev/3_dev/models/
  ├── tiny_tutor_torchscript.pt
  └── tiny_tutor_torchscript.ptl
```

Copy the Lite model into the Android app assets:

```bash
cp ../../models/tiny_tutor_torchscript.ptl \
  ../mobile_app/app/src/main/assets/tiny_tutor_torchscript.ptl
```

## How to build and run the Android app

```bash
cd projects/012-arm-ai-dev/3_dev/arm_offline_ai/mobile_app
./gradlew :app:assembleDebug
```

Then install/run the **ArmOfflineAi** app from Android Studio on an Arm-based device (e.g. Pixel 8a, Redmi A5). The app works completely offline.

On startup the status line shows:

- Model output shape (e.g. `1x64x32000`).
- Measured load time and average inference latency for `seq_len=64`, collected on-device using `System.nanoTime()`.

## Architecture overview

1. **Model design (Python)**
   - Tiny transformer with embedding → encoder → linear head.
   - Designed to be small enough for entry-level Arm devices while still capturing sequence structure.

2. **Export for mobile (Python)**
   - Trace the model with dummy input.
   - Run `optimize_for_mobile` and `_save_for_lite_interpreter` to produce a `.ptl` Lite interpreter file.

3. **On-device runtime (Android + PyTorch Lite)**
   - Copy `.ptl` into `assets/`.
   - At app startup, `MainActivity` copies the asset to internal storage and loads it with `LiteModuleLoader`.
   - The app measures load and inference time and reports them in the UI.

4. **Tutor experience (Android)**
   - User enters a math/ML question.
   - The text is encoded into token IDs and passed through the tiny transformer.
   - A lightweight rule-based layer turns this into step-by-step English explanations and quick-check questions.

## Roadmap

- Plug in a more advanced, competition-grade math tutor model (trained separately, e.g. on Kaggle/Olympiad data) while keeping the same on-device runtime.
- Extend explanations with richer multi-step reasoning and quizzes.
- Package a polished Play Store release using the `kts.ai.arm.off.tutor` application ID.

