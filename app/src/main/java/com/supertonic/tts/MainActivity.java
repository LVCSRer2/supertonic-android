package com.supertonic.tts;

import android.app.Activity;
import android.media.AudioAttributes;
import android.media.AudioFormat;
import android.media.AudioTrack;
import android.os.Bundle;
import android.util.Log;
import android.view.View;
import android.widget.*;

import ai.onnxruntime.OrtEnvironment;

import java.io.File;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public class MainActivity extends Activity {
    private static final String TAG = "SupertonicTTS";

    private EditText textInput;
    private Spinner langSpinner, voiceSpinner;
    private SeekBar nfeSeekBar;
    private TextView nfeLabel, statusText;
    private Button generateBtn, playBtn;

    private TextToSpeech tts;
    private Style currentStyle;
    private OrtEnvironment env;
    private float[] lastWav;
    private int sampleRate;

    private final ExecutorService executor = Executors.newSingleThreadExecutor();
    private AudioTrack audioTrack;
    private volatile boolean isPlaying = false;

    private String basePath;
    private String onnxDir;
    private String voiceStyleDir;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        textInput = findViewById(R.id.textInput);
        langSpinner = findViewById(R.id.langSpinner);
        voiceSpinner = findViewById(R.id.voiceSpinner);
        nfeSeekBar = findViewById(R.id.nfeSeekBar);
        nfeLabel = findViewById(R.id.nfeLabel);
        statusText = findViewById(R.id.statusText);
        generateBtn = findViewById(R.id.generateBtn);
        playBtn = findViewById(R.id.playBtn);

        basePath = getExternalFilesDir(null).getAbsolutePath();
        onnxDir = basePath + "/onnx";
        voiceStyleDir = basePath + "/voice_styles";

        setupLanguageSpinner();
        setupNfeSeekBar();

        generateBtn.setOnClickListener(v -> onGenerate());
        playBtn.setOnClickListener(v -> onPlay());

        loadModels();
    }

    private void setupLanguageSpinner() {
        String[] langs = {"en - English", "ko - 한국어", "es - Español", "pt - Português", "fr - Français"};
        ArrayAdapter<String> adapter = new ArrayAdapter<>(this,
                android.R.layout.simple_spinner_item, langs);
        adapter.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item);
        langSpinner.setAdapter(adapter);
    }

    private void setupVoiceSpinner() {
        List<String> voices = TTSEngine.listVoiceStyles(voiceStyleDir);
        if (voices.isEmpty()) {
            voices = Arrays.asList("M1");
        }
        ArrayAdapter<String> adapter = new ArrayAdapter<>(this,
                android.R.layout.simple_spinner_item, voices);
        adapter.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item);
        voiceSpinner.setAdapter(adapter);
    }

    private void setupNfeSeekBar() {
        // SeekBar range: 0..13 maps to NFE steps 2..15
        nfeSeekBar.setMax(13);
        nfeSeekBar.setProgress(3); // default = 5
        nfeLabel.setText("5");

        nfeSeekBar.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
            @Override
            public void onProgressChanged(SeekBar sb, int progress, boolean fromUser) {
                nfeLabel.setText(String.valueOf(progress + 2));
            }
            @Override
            public void onStartTrackingTouch(SeekBar sb) {}
            @Override
            public void onStopTrackingTouch(SeekBar sb) {}
        });
    }

    private String getSelectedLang() {
        String sel = (String) langSpinner.getSelectedItem();
        return sel.substring(0, 2);
    }

    private int getNfeSteps() {
        return nfeSeekBar.getProgress() + 2;
    }

    private String getSelectedVoice() {
        Object sel = voiceSpinner.getSelectedItem();
        return sel != null ? sel.toString() : "M1";
    }

    // ── Model loading ──────────────────────────────────────────────────

    private void loadModels() {
        setStatus("Checking model files...");

        executor.execute(() -> {
            try {
                // Check model files exist
                File onnxFile = new File(onnxDir + "/vocoder.onnx");
                if (!onnxFile.exists()) {
                    runOnUiThread(() -> setStatus("Models not found. Push via adb:\n"
                            + "adb push assets/onnx " + onnxDir + "\n"
                            + "adb push assets/voice_styles " + voiceStyleDir));
                    return;
                }

                runOnUiThread(() -> setStatus("Loading models..."));

                env = OrtEnvironment.getEnvironment();
                long t0 = System.currentTimeMillis();
                tts = TTSEngine.loadTextToSpeech(onnxDir, env);
                sampleRate = tts.sampleRate;
                long loadTime = System.currentTimeMillis() - t0;

                Log.i(TAG, "Models loaded in " + loadTime + "ms");

                // Setup voice spinner and load default style
                runOnUiThread(() -> {
                    setupVoiceSpinner();
                    setStatus("Models loaded (" + (loadTime / 1000.0) + "s). Loading voice style...");
                });

                loadVoiceStyle();

                runOnUiThread(() -> {
                    generateBtn.setEnabled(true);
                    setStatus("Ready");
                });
            } catch (Exception e) {
                Log.e(TAG, "Error loading models", e);
                runOnUiThread(() -> setStatus("Error: " + e.getMessage()));
            }
        });
    }

    private void loadVoiceStyle() throws Exception {
        String voice = getSelectedVoice();
        String stylePath = voiceStyleDir + "/" + voice + ".json";

        if (!new File(stylePath).exists()) {
            throw new RuntimeException("Voice style not found: " + stylePath);
        }

        if (currentStyle != null) {
            currentStyle.close();
        }
        currentStyle = TTSEngine.loadVoiceStyle(Arrays.asList(stylePath), env);
        Log.i(TAG, "Loaded voice style: " + voice);
    }

    // ── Generate ───────────────────────────────────────────────────────

    private void onGenerate() {
        String text = textInput.getText().toString().trim();
        if (text.isEmpty()) {
            setStatus("Please enter text");
            return;
        }
        if (tts == null || currentStyle == null) {
            setStatus("Models not loaded yet");
            return;
        }

        String lang = getSelectedLang();
        int nfeSteps = getNfeSteps();
        String voice = getSelectedVoice();

        generateBtn.setEnabled(false);
        playBtn.setEnabled(false);
        setStatus("Generating speech (NFE=" + nfeSteps + ", voice=" + voice + ")...");

        executor.execute(() -> {
            try {
                // Reload voice style if changed
                String stylePath = voiceStyleDir + "/" + voice + ".json";
                loadVoiceStyle();

                long t0 = System.currentTimeMillis();
                TTSResult result = tts.call(text, lang, currentStyle, nfeSteps,
                        1.05f, 0.3f, env);
                long elapsed = System.currentTimeMillis() - t0;

                float duration = result.duration[0];
                float rtf = (elapsed / 1000.0f) / duration;

                lastWav = result.wav;

                // Save WAV file
                String wavPath = basePath + "/output.wav";
                WavWriter.write(wavPath, lastWav, sampleRate);

                Log.i(TAG, String.format("Generated %.2fs audio in %.2fs (RTF=%.2f)",
                        duration, elapsed / 1000.0, rtf));

                runOnUiThread(() -> {
                    generateBtn.setEnabled(true);
                    playBtn.setEnabled(true);
                    setStatus(String.format("Done: %.2fs audio in %.1fs (RTF=%.2f)",
                            duration, elapsed / 1000.0, rtf));
                });
            } catch (Exception e) {
                Log.e(TAG, "Error generating speech", e);
                runOnUiThread(() -> {
                    generateBtn.setEnabled(true);
                    setStatus("Error: " + e.getMessage());
                });
            }
        });
    }

    // ── Play ───────────────────────────────────────────────────────────

    private void onPlay() {
        if (lastWav == null) {
            setStatus("No audio to play. Generate first.");
            return;
        }

        if (isPlaying) {
            stopPlayback();
            return;
        }

        playBtn.setText("Stop");
        setStatus("Playing...");
        isPlaying = true;

        executor.execute(() -> {
            try {
                // Convert float to 16-bit PCM
                short[] pcm = new short[lastWav.length];
                for (int i = 0; i < lastWav.length; i++) {
                    pcm[i] = (short) Math.max(-32768, Math.min(32767, lastWav[i] * 32767));
                }

                int bufSize = AudioTrack.getMinBufferSize(sampleRate,
                        AudioFormat.CHANNEL_OUT_MONO, AudioFormat.ENCODING_PCM_16BIT);

                audioTrack = new AudioTrack.Builder()
                        .setAudioAttributes(new AudioAttributes.Builder()
                                .setUsage(AudioAttributes.USAGE_MEDIA)
                                .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                                .build())
                        .setAudioFormat(new AudioFormat.Builder()
                                .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                                .setSampleRate(sampleRate)
                                .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                                .build())
                        .setBufferSizeInBytes(Math.max(bufSize, pcm.length * 2))
                        .setTransferMode(AudioTrack.MODE_STATIC)
                        .build();

                audioTrack.write(pcm, 0, pcm.length);
                audioTrack.setNotificationMarkerPosition(pcm.length);
                audioTrack.setPlaybackPositionUpdateListener(
                        new AudioTrack.OnPlaybackPositionUpdateListener() {
                            @Override
                            public void onMarkerReached(AudioTrack track) {
                                runOnUiThread(() -> {
                                    isPlaying = false;
                                    playBtn.setText("Play");
                                    setStatus("Ready");
                                });
                            }
                            @Override
                            public void onPeriodicNotification(AudioTrack track) {}
                        });

                audioTrack.play();

            } catch (Exception e) {
                Log.e(TAG, "Error playing audio", e);
                runOnUiThread(() -> {
                    isPlaying = false;
                    playBtn.setText("Play");
                    setStatus("Playback error: " + e.getMessage());
                });
            }
        });
    }

    private void stopPlayback() {
        isPlaying = false;
        if (audioTrack != null) {
            try {
                audioTrack.stop();
                audioTrack.release();
            } catch (Exception e) {
                Log.w(TAG, "Error stopping playback", e);
            }
            audioTrack = null;
        }
        playBtn.setText("Play");
        setStatus("Ready");
    }

    private void setStatus(String msg) {
        statusText.setText(msg);
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        stopPlayback();
        executor.shutdownNow();
        try {
            if (currentStyle != null) currentStyle.close();
            if (tts != null) tts.close();
        } catch (Exception e) {
            Log.w(TAG, "Error cleaning up", e);
        }
    }
}
