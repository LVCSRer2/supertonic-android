#!/bin/bash
set -e

cd "$(dirname "$0")"

# ── Environment ─────────────────────────────────────────────────────────
export JAVA_HOME=${JAVA_HOME:-/usr/lib/jvm/java-21-openjdk-amd64}
export ANDROID_HOME=${ANDROID_HOME:-/home/fred/android-sdk}
ADB=${ADB:-/mnt/d/platform-tools-win/platform-tools/adb.exe}
ASSETS_DIR=${ASSETS_DIR:-../assets}

echo "=== Supertonic TTS Android Build ==="
echo "JAVA_HOME=$JAVA_HOME"
echo "ANDROID_HOME=$ANDROID_HOME"
echo ""

# ── Step 1: Download assets if missing ──────────────────────────────────
if [ ! -f "$ASSETS_DIR/onnx/vocoder.onnx" ]; then
    echo "[1/4] Downloading model assets..."
    huggingface-cli download Supertone/supertonic-2 --local-dir "$ASSETS_DIR"
else
    echo "[1/4] Assets already present, skipping download"
fi

# ── Step 2: Build APK ──────────────────────────────────────────────────
echo "[2/4] Building APK..."
./gradlew assembleDebug

APK=app/build/outputs/apk/debug/app-debug.apk
echo "APK: $APK ($(du -h "$APK" | cut -f1))"

# ── Step 3: Install APK ────────────────────────────────────────────────
if command -v "$ADB" &>/dev/null || [ -x "$ADB" ]; then
    echo "[3/4] Installing APK..."
    "$ADB" install -r "$APK"
else
    echo "[3/4] adb not found at $ADB, skipping install"
    echo "       Set ADB=/path/to/adb and re-run, or install manually"
fi

# ── Step 4: Push models & launch ────────────────────────────────────────
if command -v "$ADB" &>/dev/null || [ -x "$ADB" ]; then
    DEST=/sdcard/Android/data/com.supertonic.tts/files
    echo "[4/4] Pushing models & launching..."
    "$ADB" push "$ASSETS_DIR/onnx"          "$DEST/onnx"
    "$ADB" push "$ASSETS_DIR/voice_styles"  "$DEST/voice_styles"
    "$ADB" shell am start -n com.supertonic.tts/.MainActivity
    echo ""
    echo "=== Done! App launched on device ==="
else
    echo "[4/4] Skipped (no adb). Push manually:"
    echo "  adb push $ASSETS_DIR/onnx          /sdcard/Android/data/com.supertonic.tts/files/onnx"
    echo "  adb push $ASSETS_DIR/voice_styles   /sdcard/Android/data/com.supertonic.tts/files/voice_styles"
fi
