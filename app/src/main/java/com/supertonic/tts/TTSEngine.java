package com.supertonic.tts;

import ai.onnxruntime.*;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.*;
import java.nio.FloatBuffer;
import java.nio.LongBuffer;
import java.text.Normalizer;
import java.util.*;
import java.util.regex.Pattern;

// ── Languages ──────────────────────────────────────────────────────────

class Languages {
    static final List<String> AVAILABLE = Arrays.asList("en", "ko", "es", "pt", "fr");

    static boolean isValid(String lang) {
        return AVAILABLE.contains(lang);
    }
}

// ── Config ─────────────────────────────────────────────────────────────

class Config {
    static class AEConfig {
        int sampleRate;
        int baseChunkSize;
    }

    static class TTLConfig {
        int chunkCompressFactor;
        int latentDim;
    }

    AEConfig ae;
    TTLConfig ttl;
}

// ── Voice Style Data ───────────────────────────────────────────────────

class VoiceStyleData {
    static class StyleData {
        float[][][] data;
        long[] dims;
        String type;
    }

    StyleData styleTtl;
    StyleData styleDp;
}

// ── Unicode Processor ──────────────────────────────────────────────────

class UnicodeProcessor {
    private long[] indexer;

    public UnicodeProcessor(String unicodeIndexerJsonPath) throws Exception {
        this.indexer = TTSEngine.loadJsonLongArray(unicodeIndexerJsonPath);
    }

    private static String removeEmojis(String text) {
        StringBuilder result = new StringBuilder();
        for (int i = 0; i < text.length(); i++) {
            int codePoint;
            if (Character.isHighSurrogate(text.charAt(i)) && i + 1 < text.length()
                    && Character.isLowSurrogate(text.charAt(i + 1))) {
                codePoint = Character.codePointAt(text, i);
                i++;
            } else {
                codePoint = text.charAt(i);
            }

            boolean isEmoji = (codePoint >= 0x1F600 && codePoint <= 0x1F64F) ||
                    (codePoint >= 0x1F300 && codePoint <= 0x1F5FF) ||
                    (codePoint >= 0x1F680 && codePoint <= 0x1F6FF) ||
                    (codePoint >= 0x1F700 && codePoint <= 0x1F77F) ||
                    (codePoint >= 0x1F780 && codePoint <= 0x1F7FF) ||
                    (codePoint >= 0x1F800 && codePoint <= 0x1F8FF) ||
                    (codePoint >= 0x1F900 && codePoint <= 0x1F9FF) ||
                    (codePoint >= 0x1FA00 && codePoint <= 0x1FA6F) ||
                    (codePoint >= 0x1FA70 && codePoint <= 0x1FAFF) ||
                    (codePoint >= 0x2600 && codePoint <= 0x26FF) ||
                    (codePoint >= 0x2700 && codePoint <= 0x27BF) ||
                    (codePoint >= 0x1F1E6 && codePoint <= 0x1F1FF);

            if (!isEmoji) {
                if (codePoint > 0xFFFF) {
                    result.append(Character.toChars(codePoint));
                } else {
                    result.append((char) codePoint);
                }
            }
        }
        return result.toString();
    }

    public TextProcessResult call(List<String> textList, List<String> langList) {
        List<String> processedTexts = new ArrayList<>();
        for (int i = 0; i < textList.size(); i++) {
            processedTexts.add(preprocessText(textList.get(i), langList.get(i)));
        }

        List<int[]> allUnicodeVals = new ArrayList<>();
        for (String text : processedTexts) {
            allUnicodeVals.add(textToUnicodeValues(text));
        }

        int[] textIdsLengths = new int[processedTexts.size()];
        int maxLen = 0;
        for (int i = 0; i < allUnicodeVals.size(); i++) {
            textIdsLengths[i] = allUnicodeVals.get(i).length;
            maxLen = Math.max(maxLen, textIdsLengths[i]);
        }

        long[][] textIds = new long[processedTexts.size()][maxLen];
        for (int i = 0; i < allUnicodeVals.size(); i++) {
            int[] unicodeVals = allUnicodeVals.get(i);
            for (int j = 0; j < unicodeVals.length; j++) {
                textIds[i][j] = indexer[unicodeVals[j]];
            }
        }

        float[][][] textMask = getTextMask(textIdsLengths);
        return new TextProcessResult(textIds, textMask);
    }

    private String preprocessText(String text, String lang) {
        text = Normalizer.normalize(text, Normalizer.Form.NFKD);
        text = removeEmojis(text);

        Map<String, String> replacements = new HashMap<>();
        replacements.put("\u2013", "-");
        replacements.put("\u2011", "-");
        replacements.put("\u2014", "-");
        replacements.put("_", " ");
        replacements.put("\u201C", "\"");
        replacements.put("\u201D", "\"");
        replacements.put("\u2018", "'");
        replacements.put("\u2019", "'");
        replacements.put("\u00B4", "'");
        replacements.put("`", "'");
        replacements.put("[", " ");
        replacements.put("]", " ");
        replacements.put("|", " ");
        replacements.put("/", " ");
        replacements.put("#", " ");
        replacements.put("\u2192", " ");
        replacements.put("\u2190", " ");

        for (Map.Entry<String, String> entry : replacements.entrySet()) {
            text = text.replace(entry.getKey(), entry.getValue());
        }

        text = text.replaceAll("[\u2665\u2606\u2661\u00A9\\\\]", "");

        Map<String, String> exprReplacements = new HashMap<>();
        exprReplacements.put("@", " at ");
        exprReplacements.put("e.g.,", "for example, ");
        exprReplacements.put("i.e.,", "that is, ");
        for (Map.Entry<String, String> entry : exprReplacements.entrySet()) {
            text = text.replace(entry.getKey(), entry.getValue());
        }

        text = text.replaceAll(" ,", ",");
        text = text.replaceAll(" \\.", ".");
        text = text.replaceAll(" !", "!");
        text = text.replaceAll(" \\?", "?");
        text = text.replaceAll(" ;", ";");
        text = text.replaceAll(" :", ":");
        text = text.replaceAll(" '", "'");

        while (text.contains("\"\"")) text = text.replace("\"\"", "\"");
        while (text.contains("''")) text = text.replace("''", "'");
        while (text.contains("``")) text = text.replace("``", "`");

        text = text.replaceAll("\\s+", " ").trim();

        if (!text.matches(".*[.!?;:,'\"\u201C\u201D\u2018\u2019)\\]}…\u3002\u300D\u300F\u3011\u3009\u300B\u203A\u00BB]$")) {
            text += ".";
        }

        if (!Languages.isValid(lang)) {
            throw new IllegalArgumentException("Invalid language: " + lang + ". Available: " + Languages.AVAILABLE);
        }

        text = "<" + lang + ">" + text + "</" + lang + ">";
        return text;
    }

    private int[] textToUnicodeValues(String text) {
        return text.codePoints().toArray();
    }

    private float[][][] getTextMask(int[] lengths) {
        int bsz = lengths.length;
        int maxLen = 0;
        for (int len : lengths) maxLen = Math.max(maxLen, len);

        float[][][] mask = new float[bsz][1][maxLen];
        for (int i = 0; i < bsz; i++) {
            for (int j = 0; j < maxLen; j++) {
                mask[i][0][j] = j < lengths[i] ? 1.0f : 0.0f;
            }
        }
        return mask;
    }

    static class TextProcessResult {
        long[][] textIds;
        float[][][] textMask;

        TextProcessResult(long[][] textIds, float[][][] textMask) {
            this.textIds = textIds;
            this.textMask = textMask;
        }
    }
}

// ── Text-to-Speech ─────────────────────────────────────────────────────

class TextToSpeech {
    private Config config;
    private UnicodeProcessor textProcessor;
    private OrtSession dpSession;
    private OrtSession textEncSession;
    private OrtSession vectorEstSession;
    private OrtSession vocoderSession;
    public int sampleRate;
    private int baseChunkSize;
    private int chunkCompress;
    private int ldim;

    public TextToSpeech(Config config, UnicodeProcessor textProcessor,
                        OrtSession dpSession, OrtSession textEncSession,
                        OrtSession vectorEstSession, OrtSession vocoderSession) {
        this.config = config;
        this.textProcessor = textProcessor;
        this.dpSession = dpSession;
        this.textEncSession = textEncSession;
        this.vectorEstSession = vectorEstSession;
        this.vocoderSession = vocoderSession;
        this.sampleRate = config.ae.sampleRate;
        this.baseChunkSize = config.ae.baseChunkSize;
        this.chunkCompress = config.ttl.chunkCompressFactor;
        this.ldim = config.ttl.latentDim;
    }

    private TTSResult _infer(List<String> textList, List<String> langList,
                             Style style, int totalStep, float speed,
                             OrtEnvironment env) throws OrtException {
        int bsz = textList.size();

        UnicodeProcessor.TextProcessResult textResult = textProcessor.call(textList, langList);
        long[][] textIds = textResult.textIds;
        float[][][] textMask = textResult.textMask;

        OnnxTensor textIdsTensor = TTSEngine.createLongTensor(textIds, env);
        OnnxTensor textMaskTensor = TTSEngine.createFloatTensor(textMask, env);

        // Predict duration
        Map<String, OnnxTensor> dpInputs = new HashMap<>();
        dpInputs.put("text_ids", textIdsTensor);
        dpInputs.put("style_dp", style.dpTensor);
        dpInputs.put("text_mask", textMaskTensor);

        OrtSession.Result dpResult = dpSession.run(dpInputs);
        Object dpValue = dpResult.get(0).getValue();
        float[] duration;
        if (dpValue instanceof float[][]) {
            duration = ((float[][]) dpValue)[0];
        } else {
            duration = (float[]) dpValue;
        }

        for (int i = 0; i < duration.length; i++) {
            duration[i] /= speed;
        }

        // Encode text
        Map<String, OnnxTensor> textEncInputs = new HashMap<>();
        textEncInputs.put("text_ids", textIdsTensor);
        textEncInputs.put("style_ttl", style.ttlTensor);
        textEncInputs.put("text_mask", textMaskTensor);

        OrtSession.Result textEncResult = textEncSession.run(textEncInputs);
        OnnxTensor textEmbTensor = (OnnxTensor) textEncResult.get(0);

        // Sample noisy latent
        NoisyLatentResult noisyLatentResult = sampleNoisyLatent(duration);
        float[][][] xt = noisyLatentResult.noisyLatent;
        float[][][] latentMask = noisyLatentResult.latentMask;

        float[] totalStepArray = new float[bsz];
        Arrays.fill(totalStepArray, (float) totalStep);
        OnnxTensor totalStepTensor = OnnxTensor.createTensor(env, totalStepArray);

        // Denoising loop
        for (int step = 0; step < totalStep; step++) {
            float[] currentStepArray = new float[bsz];
            Arrays.fill(currentStepArray, (float) step);
            OnnxTensor currentStepTensor = OnnxTensor.createTensor(env, currentStepArray);
            OnnxTensor noisyLatentTensor = TTSEngine.createFloatTensor(xt, env);
            OnnxTensor latentMaskTensor = TTSEngine.createFloatTensor(latentMask, env);
            OnnxTensor textMaskTensor2 = TTSEngine.createFloatTensor(textMask, env);

            Map<String, OnnxTensor> vectorEstInputs = new HashMap<>();
            vectorEstInputs.put("noisy_latent", noisyLatentTensor);
            vectorEstInputs.put("text_emb", textEmbTensor);
            vectorEstInputs.put("style_ttl", style.ttlTensor);
            vectorEstInputs.put("latent_mask", latentMaskTensor);
            vectorEstInputs.put("text_mask", textMaskTensor2);
            vectorEstInputs.put("current_step", currentStepTensor);
            vectorEstInputs.put("total_step", totalStepTensor);

            OrtSession.Result vectorEstResult = vectorEstSession.run(vectorEstInputs);
            float[][][] denoised = (float[][][]) vectorEstResult.get(0).getValue();

            xt = denoised;

            currentStepTensor.close();
            noisyLatentTensor.close();
            latentMaskTensor.close();
            textMaskTensor2.close();
            vectorEstResult.close();
        }

        // Generate waveform
        OnnxTensor finalLatentTensor = TTSEngine.createFloatTensor(xt, env);
        Map<String, OnnxTensor> vocoderInputs = new HashMap<>();
        vocoderInputs.put("latent", finalLatentTensor);

        OrtSession.Result vocoderResult = vocoderSession.run(vocoderInputs);
        float[][] wavBatch = (float[][]) vocoderResult.get(0).getValue();

        int totalSamples = 0;
        for (float[] w : wavBatch) totalSamples += w.length;
        float[] wav = new float[totalSamples];
        int offset = 0;
        for (float[] w : wavBatch) {
            System.arraycopy(w, 0, wav, offset, w.length);
            offset += w.length;
        }

        textIdsTensor.close();
        textMaskTensor.close();
        dpResult.close();
        textEncResult.close();
        totalStepTensor.close();
        finalLatentTensor.close();
        vocoderResult.close();

        return new TTSResult(wav, duration);
    }

    private NoisyLatentResult sampleNoisyLatent(float[] duration) {
        int bsz = duration.length;
        float maxDur = 0;
        for (float d : duration) maxDur = Math.max(maxDur, d);

        long wavLenMax = (long) (maxDur * sampleRate);
        long[] wavLengths = new long[bsz];
        for (int i = 0; i < bsz; i++) {
            wavLengths[i] = (long) (duration[i] * sampleRate);
        }

        int chunkSize = baseChunkSize * chunkCompress;
        int latentLen = (int) ((wavLenMax + chunkSize - 1) / chunkSize);
        int latentDim = ldim * chunkCompress;

        Random rng = new Random();
        float[][][] noisyLatent = new float[bsz][latentDim][latentLen];
        for (int b = 0; b < bsz; b++) {
            for (int d = 0; d < latentDim; d++) {
                for (int t = 0; t < latentLen; t++) {
                    double u1 = Math.max(1e-10, rng.nextDouble());
                    double u2 = rng.nextDouble();
                    noisyLatent[b][d][t] = (float) (Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2));
                }
            }
        }

        float[][][] latentMask = TTSEngine.getLatentMask(wavLengths, config);

        for (int b = 0; b < bsz; b++) {
            for (int d = 0; d < latentDim; d++) {
                for (int t = 0; t < latentLen; t++) {
                    noisyLatent[b][d][t] *= latentMask[b][0][t];
                }
            }
        }

        return new NoisyLatentResult(noisyLatent, latentMask);
    }

    public TTSResult call(String text, String lang, Style style, int totalStep,
                          float speed, float silenceDuration, OrtEnvironment env)
            throws OrtException {
        int maxLen = lang.equals("ko") ? 120 : 300;
        List<String> chunks = TTSEngine.chunkText(text, maxLen);

        List<Float> wavCat = new ArrayList<>();
        float durCat = 0.0f;

        for (int i = 0; i < chunks.size(); i++) {
            TTSResult result = _infer(Arrays.asList(chunks.get(i)),
                    Arrays.asList(lang), style, totalStep, speed, env);

            float dur = result.duration[0];
            int wavLen = (int) (sampleRate * dur);
            float[] wavChunk = new float[wavLen];
            System.arraycopy(result.wav, 0, wavChunk, 0, Math.min(wavLen, result.wav.length));

            if (i == 0) {
                for (float val : wavChunk) wavCat.add(val);
                durCat = dur;
            } else {
                int silenceLen = (int) (silenceDuration * sampleRate);
                for (int j = 0; j < silenceLen; j++) wavCat.add(0.0f);
                for (float val : wavChunk) wavCat.add(val);
                durCat += silenceDuration + dur;
            }
        }

        float[] wavArray = new float[wavCat.size()];
        for (int i = 0; i < wavCat.size(); i++) wavArray[i] = wavCat.get(i);

        return new TTSResult(wavArray, new float[]{durCat});
    }

    public void close() throws OrtException {
        if (dpSession != null) dpSession.close();
        if (textEncSession != null) textEncSession.close();
        if (vectorEstSession != null) vectorEstSession.close();
        if (vocoderSession != null) vocoderSession.close();
    }
}

// ── Style ──────────────────────────────────────────────────────────────

class Style {
    OnnxTensor ttlTensor;
    OnnxTensor dpTensor;

    Style(OnnxTensor ttlTensor, OnnxTensor dpTensor) {
        this.ttlTensor = ttlTensor;
        this.dpTensor = dpTensor;
    }

    public void close() throws OrtException {
        if (ttlTensor != null) ttlTensor.close();
        if (dpTensor != null) dpTensor.close();
    }
}

// ── TTSResult ──────────────────────────────────────────────────────────

class TTSResult {
    float[] wav;
    float[] duration;

    TTSResult(float[] wav, float[] duration) {
        this.wav = wav;
        this.duration = duration;
    }
}

// ── NoisyLatentResult ──────────────────────────────────────────────────

class NoisyLatentResult {
    float[][][] noisyLatent;
    float[][][] latentMask;

    NoisyLatentResult(float[][][] noisyLatent, float[][][] latentMask) {
        this.noisyLatent = noisyLatent;
        this.latentMask = latentMask;
    }
}

// ── TTSEngine (Helper replacement) ─────────────────────────────────────

public class TTSEngine {

    private static final int MAX_CHUNK_LENGTH = 300;
    private static final String[] ABBREVIATIONS = {
            "Dr.", "Mr.", "Mrs.", "Ms.", "Prof.", "Sr.", "Jr.",
            "St.", "Ave.", "Rd.", "Blvd.", "Dept.", "Inc.", "Ltd.",
            "Co.", "Corp.", "etc.", "vs.", "i.e.", "e.g.", "Ph.D."
    };

    // ── Text chunking ──────────────────────────────────────────────────

    public static List<String> chunkText(String text, int maxLen) {
        if (maxLen == 0) maxLen = MAX_CHUNK_LENGTH;

        text = text.trim();
        if (text.isEmpty()) return Arrays.asList("");

        String[] paragraphs = text.split("\\n\\s*\\n");
        List<String> chunks = new ArrayList<>();

        for (String para : paragraphs) {
            para = para.trim();
            if (para.isEmpty()) continue;

            if (para.length() <= maxLen) {
                chunks.add(para);
                continue;
            }

            List<String> sentences = splitSentences(para);
            StringBuilder current = new StringBuilder();
            int currentLen = 0;

            for (String sentence : sentences) {
                sentence = sentence.trim();
                if (sentence.isEmpty()) continue;

                int sentenceLen = sentence.length();
                if (sentenceLen > maxLen) {
                    if (current.length() > 0) {
                        chunks.add(current.toString().trim());
                        current.setLength(0);
                        currentLen = 0;
                    }

                    String[] parts = sentence.split(",");
                    for (String part : parts) {
                        part = part.trim();
                        if (part.isEmpty()) continue;

                        int partLen = part.length();
                        if (partLen > maxLen) {
                            String[] words = part.split("\\s+");
                            StringBuilder wordChunk = new StringBuilder();
                            int wordChunkLen = 0;

                            for (String word : words) {
                                int wordLen = word.length();
                                if (wordChunkLen + wordLen + 1 > maxLen && wordChunk.length() > 0) {
                                    chunks.add(wordChunk.toString().trim());
                                    wordChunk.setLength(0);
                                    wordChunkLen = 0;
                                }
                                if (wordChunk.length() > 0) {
                                    wordChunk.append(" ");
                                    wordChunkLen++;
                                }
                                wordChunk.append(word);
                                wordChunkLen += wordLen;
                            }
                            if (wordChunk.length() > 0) chunks.add(wordChunk.toString().trim());
                        } else {
                            if (currentLen + partLen + 1 > maxLen && current.length() > 0) {
                                chunks.add(current.toString().trim());
                                current.setLength(0);
                                currentLen = 0;
                            }
                            if (current.length() > 0) {
                                current.append(", ");
                                currentLen += 2;
                            }
                            current.append(part);
                            currentLen += partLen;
                        }
                    }
                    continue;
                }

                if (currentLen + sentenceLen + 1 > maxLen && current.length() > 0) {
                    chunks.add(current.toString().trim());
                    current.setLength(0);
                    currentLen = 0;
                }

                if (current.length() > 0) {
                    current.append(" ");
                    currentLen++;
                }
                current.append(sentence);
                currentLen += sentenceLen;
            }

            if (current.length() > 0) chunks.add(current.toString().trim());
        }

        if (chunks.isEmpty()) return Arrays.asList("");
        return chunks;
    }

    private static List<String> splitSentences(String text) {
        StringBuilder abbrevPattern = new StringBuilder();
        for (int i = 0; i < ABBREVIATIONS.length; i++) {
            if (i > 0) abbrevPattern.append("|");
            abbrevPattern.append(Pattern.quote(ABBREVIATIONS[i]));
        }
        String patternStr = "(?<!(?:" + abbrevPattern.toString() + "))(?<=[.!?])\\s+";
        Pattern pattern = Pattern.compile(patternStr);
        return Arrays.asList(pattern.split(text));
    }

    // ── Voice style loading (org.json) ─────────────────────────────────

    public static Style loadVoiceStyle(List<String> voiceStylePaths, OrtEnvironment env)
            throws Exception {
        int bsz = voiceStylePaths.size();

        String firstContent = readFileToString(voiceStylePaths.get(0));
        JSONObject firstRoot = new JSONObject(firstContent);

        JSONArray ttlDimsArr = firstRoot.getJSONObject("style_ttl").getJSONArray("dims");
        JSONArray dpDimsArr = firstRoot.getJSONObject("style_dp").getJSONArray("dims");

        long ttlDim1 = ttlDimsArr.getLong(1);
        long ttlDim2 = ttlDimsArr.getLong(2);
        long dpDim1 = dpDimsArr.getLong(1);
        long dpDim2 = dpDimsArr.getLong(2);

        int ttlSize = (int) (bsz * ttlDim1 * ttlDim2);
        int dpSize = (int) (bsz * dpDim1 * dpDim2);
        float[] ttlFlat = new float[ttlSize];
        float[] dpFlat = new float[dpSize];

        for (int i = 0; i < bsz; i++) {
            String content = readFileToString(voiceStylePaths.get(i));
            JSONObject root = new JSONObject(content);

            int ttlOffset = (int) (i * ttlDim1 * ttlDim2);
            JSONArray ttlData = root.getJSONObject("style_ttl").getJSONArray("data");
            int idx = 0;
            for (int b = 0; b < ttlData.length(); b++) {
                JSONArray batch = ttlData.getJSONArray(b);
                for (int r = 0; r < batch.length(); r++) {
                    JSONArray row = batch.getJSONArray(r);
                    for (int c = 0; c < row.length(); c++) {
                        ttlFlat[ttlOffset + idx++] = (float) row.getDouble(c);
                    }
                }
            }

            int dpOffset = (int) (i * dpDim1 * dpDim2);
            JSONArray dpData = root.getJSONObject("style_dp").getJSONArray("data");
            idx = 0;
            for (int b = 0; b < dpData.length(); b++) {
                JSONArray batch = dpData.getJSONArray(b);
                for (int r = 0; r < batch.length(); r++) {
                    JSONArray row = batch.getJSONArray(r);
                    for (int c = 0; c < row.length(); c++) {
                        dpFlat[dpOffset + idx++] = (float) row.getDouble(c);
                    }
                }
            }
        }

        long[] ttlShape = {bsz, ttlDim1, ttlDim2};
        long[] dpShape = {bsz, dpDim1, dpDim2};

        OnnxTensor ttlTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(ttlFlat), ttlShape);
        OnnxTensor dpTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(dpFlat), dpShape);

        return new Style(ttlTensor, dpTensor);
    }

    // ── TTS loading ────────────────────────────────────────────────────

    public static TextToSpeech loadTextToSpeech(String onnxDir, OrtEnvironment env)
            throws Exception {
        Config config = loadCfgs(onnxDir);

        OrtSession.SessionOptions opts = new OrtSession.SessionOptions();
        opts.setIntraOpNumThreads(4);

        OrtSession dpSession = env.createSession(onnxDir + "/duration_predictor.onnx", opts);
        OrtSession textEncSession = env.createSession(onnxDir + "/text_encoder.onnx", opts);
        OrtSession vectorEstSession = env.createSession(onnxDir + "/vector_estimator.onnx", opts);
        OrtSession vocoderSession = env.createSession(onnxDir + "/vocoder.onnx", opts);

        UnicodeProcessor textProcessor = new UnicodeProcessor(onnxDir + "/unicode_indexer.json");

        return new TextToSpeech(config, textProcessor, dpSession, textEncSession,
                vectorEstSession, vocoderSession);
    }

    // ── Config loading (org.json) ──────────────────────────────────────

    public static Config loadCfgs(String onnxDir) throws Exception {
        String content = readFileToString(onnxDir + "/tts.json");
        JSONObject root = new JSONObject(content);

        Config config = new Config();
        config.ae = new Config.AEConfig();
        config.ae.sampleRate = root.getJSONObject("ae").getInt("sample_rate");
        config.ae.baseChunkSize = root.getJSONObject("ae").getInt("base_chunk_size");

        config.ttl = new Config.TTLConfig();
        config.ttl.chunkCompressFactor = root.getJSONObject("ttl").getInt("chunk_compress_factor");
        config.ttl.latentDim = root.getJSONObject("ttl").getInt("latent_dim");

        return config;
    }

    // ── Latent mask ────────────────────────────────────────────────────

    public static float[][][] getLatentMask(long[] wavLengths, Config config) {
        long baseChunkSize = config.ae.baseChunkSize;
        long chunkCompressFactor = config.ttl.chunkCompressFactor;
        long latentSize = baseChunkSize * chunkCompressFactor;

        long[] latentLengths = new long[wavLengths.length];
        long maxLen = 0;
        for (int i = 0; i < wavLengths.length; i++) {
            latentLengths[i] = (wavLengths[i] + latentSize - 1) / latentSize;
            maxLen = Math.max(maxLen, latentLengths[i]);
        }

        float[][][] mask = new float[wavLengths.length][1][(int) maxLen];
        for (int i = 0; i < wavLengths.length; i++) {
            for (int j = 0; j < maxLen; j++) {
                mask[i][0][j] = j < latentLengths[i] ? 1.0f : 0.0f;
            }
        }
        return mask;
    }

    // ── Tensor helpers ─────────────────────────────────────────────────

    public static OnnxTensor createFloatTensor(float[][][] array, OrtEnvironment env)
            throws OrtException {
        int dim0 = array.length;
        int dim1 = array[0].length;
        int dim2 = array[0][0].length;

        float[] flat = new float[dim0 * dim1 * dim2];
        int idx = 0;
        for (int i = 0; i < dim0; i++)
            for (int j = 0; j < dim1; j++)
                for (int k = 0; k < dim2; k++)
                    flat[idx++] = array[i][j][k];

        long[] shape = {dim0, dim1, dim2};
        return OnnxTensor.createTensor(env, FloatBuffer.wrap(flat), shape);
    }

    public static OnnxTensor createLongTensor(long[][] array, OrtEnvironment env)
            throws OrtException {
        int dim0 = array.length;
        int dim1 = array[0].length;

        long[] flat = new long[dim0 * dim1];
        int idx = 0;
        for (int i = 0; i < dim0; i++)
            for (int j = 0; j < dim1; j++)
                flat[idx++] = array[i][j];

        long[] shape = {dim0, dim1};
        return OnnxTensor.createTensor(env, LongBuffer.wrap(flat), shape);
    }

    // ── JSON long array loading (org.json) ─────────────────────────────

    public static long[] loadJsonLongArray(String filePath) throws Exception {
        String content = readFileToString(filePath);
        JSONArray arr = new JSONArray(content);
        long[] result = new long[arr.length()];
        for (int i = 0; i < arr.length(); i++) {
            result[i] = arr.getLong(i);
        }
        return result;
    }

    // ── File I/O helper ────────────────────────────────────────────────

    public static String readFileToString(String path) throws IOException {
        File file = new File(path);
        byte[] bytes = new byte[(int) file.length()];
        try (FileInputStream fis = new FileInputStream(file)) {
            int totalRead = 0;
            while (totalRead < bytes.length) {
                int read = fis.read(bytes, totalRead, bytes.length - totalRead);
                if (read == -1) break;
                totalRead += read;
            }
        }
        return new String(bytes, "UTF-8");
    }

    // ── Available voice styles ─────────────────────────────────────────

    public static List<String> listVoiceStyles(String voiceStyleDir) {
        List<String> styles = new ArrayList<>();
        File dir = new File(voiceStyleDir);
        if (dir.exists() && dir.isDirectory()) {
            File[] files = dir.listFiles();
            if (files != null) {
                Arrays.sort(files);
                for (File f : files) {
                    if (f.getName().endsWith(".json")) {
                        styles.add(f.getName().replace(".json", ""));
                    }
                }
            }
        }
        return styles;
    }
}
