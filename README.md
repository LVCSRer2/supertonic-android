# Supertonic TTS - Android

On-device multilingual text-to-speech app powered by [Supertonic 2](https://huggingface.co/Supertone/supertonic-2) ONNX models.

## Features

- **On-device inference** — no server, no internet required after setup
- **5 languages** — English, 한국어, Español, Português, Français
- **10 voices** — M1–M5, F1–F5
- **Adjustable NFE steps** (2–15) for quality/speed tradeoff

## Requirements

- Android 8.0+ (API 26)
- ~300MB free storage for models
- JDK 21, Android SDK (API 30) for building

## Quick Start

```bash
# 1. Clone
git clone https://github.com/LVCSRer2/supertonic-android.git
cd supertonic-android

# 2. Build & deploy (downloads models, builds APK, installs, pushes models)
./build.sh
```

## Manual Build

```bash
export JAVA_HOME=/path/to/jdk-21
export ANDROID_HOME=/path/to/android-sdk

# Build APK
./gradlew assembleDebug

# Install
adb install app/build/outputs/apk/debug/app-debug.apk

# Download models (~260MB)
huggingface-cli download Supertone/supertonic-2 --local-dir ../assets

# Push models to device
adb push ../assets/onnx          /sdcard/Android/data/com.supertonic.tts/files/onnx
adb push ../assets/voice_styles  /sdcard/Android/data/com.supertonic.tts/files/voice_styles

# Launch
adb shell am start -n com.supertonic.tts/.MainActivity
```

## Architecture

```
app/src/main/java/com/supertonic/tts/
  MainActivity.java   — UI, background threading (ExecutorService), AudioTrack playback
  TTSEngine.java      — Inference pipeline (ported from java/Helper.java)
  WavWriter.java      — Manual WAV file writing (16-bit PCM, mono)
```

**Inference pipeline:** Text → UnicodeProcessor → Duration Predictor → Text Encoder → Vector Estimator (denoising loop) → Vocoder → PCM audio

## Key Adaptations from Desktop Java

| Desktop | Android |
|---|---|
| Jackson ObjectMapper | org.json.JSONObject/JSONArray |
| javax.sound.sampled | WavWriter (manual RIFF/WAV bytes) |
| File paths | getExternalFilesDir() |
| Console output | Log + TextView status |

## License

See [Supertonic 2 model card](https://huggingface.co/Supertone/supertonic-2) for model license.
