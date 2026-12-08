package it.lingbot.map;

import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.RectF;
import android.media.MediaExtractor;
import android.media.MediaFormat;
import android.media.MediaMetadataRetriever;
import java.io.BufferedOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.Arrays;
import org.json.JSONArray;
import org.json.JSONObject;
import org.pytorch.executorch.EValue;
import org.pytorch.executorch.Module;
import org.pytorch.executorch.Tensor;

/** Runs LingBot streaming inference directly inside the Android application. */
final class NativeReconstruction {
    static final int SIZE = 224;
    static final String[] ASSETS = {"stem.pte", "dino.pte", "frames.pte", "temporal.pte",
        "camera.pte", "depth.pte", "rope.f32"};
    private static final int PATCHES = 256;
    private static final int TOKENS = PATCHES + 6;
    private static final int CHANNELS = 1024;
    private static final int POSE_CHANNELS = 2048;
    private static final int FRAME_VALUES = TOKENS * CHANNELS;
    private static final int CAMERA_BLOCKS = 16;
    private static final int PIXELS = SIZE * SIZE;
    private static final long SAMPLE_US = 500000L;

    interface Progress {
        void update(int done, int count) throws Exception;
    }

    private static final class Frame {
        final int[] colors = new int[PIXELS];
        final long time;

        Frame(Bitmap raw, long time) {
            this.time = time;
            Bitmap padded = Bitmap.createBitmap(SIZE, SIZE, Bitmap.Config.ARGB_8888);
            try {
                Canvas canvas = new Canvas(padded);
                canvas.drawColor(Color.WHITE);
                float scale = SIZE / (float) Math.max(raw.getWidth(), raw.getHeight());
                float halfW = raw.getWidth() * scale / 2f, halfH = raw.getHeight() * scale / 2f;
                canvas.drawBitmap(raw, null, new RectF(SIZE / 2f - halfW, SIZE / 2f - halfH,
                    SIZE / 2f + halfW, SIZE / 2f + halfH), new Paint(Paint.FILTER_BITMAP_FLAG));
                padded.getPixels(colors, 0, SIZE, 0, 0, SIZE, SIZE);
            } finally {
                raw.recycle();
                padded.recycle();
            }
        }

        float[] input() {
            float[] rgb = new float[3 * PIXELS];
            for (int i = 0; i < PIXELS; i++) {
                rgb[i] = Color.red(colors[i]) / 255f;
                rgb[i + PIXELS] = Color.green(colors[i]) / 255f;
                rgb[i + 2 * PIXELS] = Color.blue(colors[i]) / 255f;
            }
            return rgb;
        }
    }

    private static final class SampleTimes {
        final long first;
        final int count;

        SampleTimes(long first, int count) {
            this.first = first;
            this.count = count;
        }
    }

    private static SampleTimes sampleTimes(File video, EmbeddedModelFormat format) throws IOException {
        long first = Long.MAX_VALUE;
        long last = -1;
        MediaExtractor extractor = new MediaExtractor();
        try {
            extractor.setDataSource(video.getPath());
            for (int i = 0; i < extractor.getTrackCount(); i++) {
                MediaFormat track = extractor.getTrackFormat(i);
                String type = track.getString(MediaFormat.KEY_MIME);
                if (type != null && type.startsWith("video/")) {
                    extractor.selectTrack(i);
                    for (long time; (time = extractor.getSampleTime()) >= 0; extractor.advance()) {
                        first = Math.min(first, time);
                        last = Math.max(last, time);
                    }
                    break;
                }
            }
        } finally {
            extractor.release();
        }
        if (last < 0) throw new IOException("The video track contains no frames.");
        long samples = (last - first) / SAMPLE_US + 1;
        if (samples > format.maxSamples) {
            throw new IOException(format.streaming ? "The video exceeds 4,096 sampled frames."
                : "Update the built-in model bundle to process videos longer than 3 seconds.");
        }
        return new SampleTimes(first, (int) samples);
    }

    private static Frame decodeFrame(MediaMetadataRetriever decoder, long time) throws IOException {
        Bitmap bitmap = decoder.getScaledFrameAtTime(time, MediaMetadataRetriever.OPTION_CLOSEST, SIZE, SIZE);
        if (bitmap == null) throw new IOException("Video frame unavailable.");
        return new Frame(bitmap, time);
    }

    static void run(File models, File video, File output, String region, Progress progress) throws Exception {
        long started = System.nanoTime();
        EmbeddedModelFormat format = EmbeddedModelFormat.load(models);
        SampleTimes timeline = sampleTimes(video, format);
        int samples = timeline.count;
        byte[] raw = Files.readAllBytes(new File(models, "rope.f32").toPath());
        if (raw.length != 6 * TOKENS * 64 * Float.BYTES) throw new IOException("Incompatible RoPE asset.");
        NativeRope rope = new NativeRope(TOKENS, ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer());
        NativeHistory history = new NativeHistory(format.temporalFrames, format.archivedFrames, format.cameraFrames,
            TOKENS, CHANNELS, TOKENS - PATCHES);
        FloatBuffer[] temporalHistory = new FloatBuffer[24];
        for (int block = 0; block < temporalHistory.length; block++) {
            temporalHistory[block] = Tensor.allocateFloatBuffer(history.rows() * 2 * CHANNELS);
        }
        FloatBuffer cameraHistory = Tensor.allocateFloatBuffer(CAMERA_BLOCKS * format.cameraFrames * POSE_CHANNELS * 2);
        EValue cameraCache = EValue.from(Tensor.fromBlob(cameraHistory,
            new long[]{CAMERA_BLOCKS, format.cameraFrames, 2 * POSE_CHANNELS}));
        NativeObjectVolume object = region == null ? null : new NativeObjectVolume(region);
        int count = 0, triangles;
        JSONArray cameras = new JSONArray();
        File vertices = new File(output, "vertices.tmp");
        try (MediaMetadataRetriever decoder = new MediaMetadataRetriever();
             Module stem = load(models, "stem"); Module dino = load(models, "dino");
             Module spatial = load(models, "frames"); Module temporal = load(models, "temporal");
             Module camera = load(models, "camera"); Module depth = load(models, "depth");
             DepthSurface mesh = new DepthSurface(output, SIZE);
             OutputStream points = new BufferedOutputStream(new FileOutputStream(vertices))) {
            decoder.setDataSource(video.getPath());
            progress.update(0, samples);
            for (int start = 0; start < samples;) {
                int active = start == 0 ? Math.min(2, samples) : 1;
                boolean keep = start == 0 || (start - 2) % 2 == 0;
                NativeHistory.Step step = history.step(active, keep);
                Frame[] frames = new Frame[active];
                float[] tokens = new float[2 * FRAME_VALUES];
                for (int i = 0; i < active; i++) {
                    frames[i] = decodeFrame(decoder, timeline.first + (start + i) * SAMPLE_US);
                    float[] stemmed = take(stem.execute("stem", value(frames[i].input(), 1, 3, SIZE, SIZE)));
                    float[] embedded = take(dino.forward(value(stemmed, 1, 261, CHANNELS)));
                    String stage = start == 0 ? (i == 0 ? "first" : "scale") : "stream";
                    float[] prepared = take(stem.execute(stage, value(embedded, 1, 261, CHANNELS)));
                    System.arraycopy(prepared, 0, tokens, i * FRAME_VALUES, FRAME_VALUES);
                }
                EValue position = value(rope.positions(step.position, active), 1, 2 * TOKENS, 64);
                float[] attention = step.temporalMask();
                EValue mask = value(attention, 1, 1, 1, attention.length);
                float[][] packed = new float[active][4 * PATCHES * POSE_CHANNELS];
                float[] cameraTokens = new float[2 * POSE_CHANNELS];
                int depthStage = 0;
                for (int block = 0; block < 24; block++) {
                    for (int i = 0; i < active; i++) {
                        int offset = i * FRAME_VALUES;
                        float[] before = Arrays.copyOfRange(tokens, offset, offset + FRAME_VALUES);
                        float[] after = take(spatial.execute("frame_" + block, value(before, 1, TOKENS, CHANNELS)));
                        System.arraycopy(after, 0, tokens, offset, FRAME_VALUES);
                    }
                    step.archive(temporalHistory[block]);
                    float[] result = take(temporal.execute("temporal_" + block,
                        value(tokens, 1, 2 * TOKENS, CHANNELS), position,
                        EValue.from(Tensor.fromBlob(temporalHistory[block],
                            new long[]{1, history.rows(), 2 * CHANNELS})), mask));
                    boolean pack = block == 4 || block == 11 || block == 17 || block == 23;
                    for (int i = 0; i < active * TOKENS; i++) {
                        int offset = i * CHANNELS;
                        int row = i * 3 * CHANNELS;
                        int frame = i / TOKENS;
                        int patch = i % TOKENS - 6;
                        if (pack && patch >= 0) {
                            int destination = (depthStage * PATCHES + patch) * POSE_CHANNELS;
                            System.arraycopy(tokens, offset, packed[frame], destination, CHANNELS);
                            System.arraycopy(result, row, packed[frame], destination + CHANNELS, CHANNELS);
                        }
                        if (block == 23 && i % TOKENS == 0) {
                            System.arraycopy(tokens, offset, cameraTokens, frame * POSE_CHANNELS, CHANNELS);
                            System.arraycopy(result, row, cameraTokens, frame * POSE_CHANNELS + CHANNELS, CHANNELS);
                        }
                        System.arraycopy(result, row, tokens, offset, CHANNELS);
                        if (keep) {
                            temporalHistory[block].position((step.writeSlot * TOKENS + i) * 2 * CHANNELS);
                            temporalHistory[block].put(result, row + CHANNELS, 2 * CHANNELS);
                        }
                    }
                    temporalHistory[block].rewind();
                    if (pack) depthStage++;
                }
                float[] cameraMask = step.cameraMask();
                EValue[] pose = camera.execute("forward", value(cameraTokens, 1, 2, POSE_CHANNELS),
                    cameraCache, value(cameraMask, 1, 1, 1, cameraMask.length));
                if (keep) {
                    float[] addition = pose[2].toTensor().getDataAsFloatArray();
                    for (int layer = 0; layer < CAMERA_BLOCKS; layer++) {
                        cameraHistory.position((layer * format.cameraFrames + step.cameraSlot) * 2 * POSE_CHANNELS);
                        cameraHistory.put(addition, layer * 4 * POSE_CHANNELS, active * 2 * POSE_CHANNELS);
                    }
                    cameraHistory.rewind();
                }
                step.commit();
                float[] transforms = pose[0].toTensor().getDataAsFloatArray();
                float[] intrinsics = pose[1].toTensor().getDataAsFloatArray();
                for (int i = 0; i < active; i++) {
                    Frame current = frames[i];
                    float[] surface = take(depth.forward(value(packed[i], 1, 4 * PATCHES, POSE_CHANNELS)));
                    count += writePoints(points, current, surface, transforms, intrinsics, i, object);
                    mesh.add(surface, current.colors, transforms, intrinsics, i, object);
                    cameras.put(new JSONObject().put("source", current.time / 1e6)
                        .put("camera_to_world", matrix(transforms, i * 12, 4))
                        .put("intrinsics", matrix(intrinsics, i * 9, 3)));
                }
                start += active;
                progress.update(start, samples);
            }
            triangles = mesh.write(new File(output, "mesh.ply"));
        }
        if (count < 1) throw new IOException("The reconstruction contains no valid points.");
        try (OutputStream scene = new BufferedOutputStream(new FileOutputStream(new File(output, "scene.ply")));
             FileInputStream payload = new FileInputStream(vertices)) {
            scene.write(("ply\nformat binary_little_endian 1.0\nelement vertex " + count
                + "\nproperty float x\nproperty float y\nproperty float z\n"
                + "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
                .getBytes(StandardCharsets.US_ASCII));
            byte[] chunk = new byte[65536];
            for (int read; (read = payload.read(chunk)) != -1;) scene.write(chunk, 0, read);
        } finally {
            vertices.delete();
        }
        JSONObject report = new JSONObject().put("backend", "ExecuTorch Android Vulkan")
            .put("mode", object == null ? "scene" : "object")
            .put("frames", samples).put("vertices", count).put("cameras", cameras)
            .put("retained_keyframes", format.temporalFrames).put("archived_keyframes", format.archivedFrames)
            .put("mesh", new JSONObject().put("method", "depth_grid").put("triangles", triangles))
            .put("processing_seconds", (System.nanoTime() - started) / 1e9);
        Files.write(new File(output, "benchmark.json").toPath(), report.toString().getBytes(StandardCharsets.UTF_8));
    }

    private static int writePoints(OutputStream stream, Frame frame, float[] surface, float[] poses,
                                   float[] intrinsics, int index, NativeObjectVolume object) throws IOException {
        int t = index * 12, intr = index * 9;
        float fx = intrinsics[intr], fy = intrinsics[intr + 4];
        if (!(Float.isFinite(fx) && Float.isFinite(fy) && fx > 0 && fy > 0)) {
            throw new IOException("Invalid camera calibration.");
        }
        if (object != null) object.begin(surface, intrinsics, poses, index, SIZE);
        ByteBuffer data = ByteBuffer.allocate((SIZE / 4) * (SIZE / 4) * 15).order(ByteOrder.LITTLE_ENDIAN);
        for (int y = 0; y < SIZE; y += 4) {
            for (int x = 0; x < SIZE; x += 4) {
                int pixel = y * SIZE + x;
                float z = surface[pixel], certainty = surface[pixel + PIXELS];
                if (!(Float.isFinite(z) && z > 0 && Float.isFinite(certainty) && certainty >= 1.5)) continue;
                float xc = (x - intrinsics[intr + 2]) * z / fx;
                float yc = (y - intrinsics[intr + 5]) * z / fy;
                float wx = coordinate(poses, t, xc, yc, z);
                float wy = coordinate(poses, t + 4, xc, yc, z);
                float wz = coordinate(poses, t + 8, xc, yc, z);
                if (!Float.isFinite(wx) || !Float.isFinite(wy) || !Float.isFinite(wz)) continue;
                if (object != null && !object.contains(x, y, SIZE, z, wx, wy, wz)) continue;
                int color = frame.colors[pixel];
                data.putFloat(wx).putFloat(wy).putFloat(wz);
                data.put((byte) Color.red(color)).put((byte) Color.green(color)).put((byte) Color.blue(color));
            }
        }
        stream.write(data.array(), 0, data.position());
        return data.position() / 15;
    }

    private static float coordinate(float[] pose, int offset, float x, float y, float z) {
        return pose[offset] * x + pose[offset + 1] * y + pose[offset + 2] * z + pose[offset + 3];
    }

    private static JSONArray matrix(float[] data, int offset, int width) throws Exception {
        JSONArray matrix = new JSONArray();
        for (int row = 0; row < 3; row++) {
            JSONArray line = new JSONArray();
            for (int column = 0; column < width; column++) line.put(data[offset + row * width + column]);
            matrix.put(line);
        }
        return matrix;
    }

    private static Module load(File folder, String name) {
        return Module.load(new File(folder, name + ".pte").getAbsolutePath());
    }

    private static float[] take(EValue[] output) {
        return output[0].toTensor().getDataAsFloatArray();
    }

    private static EValue value(float[] data, long... shape) {
        return EValue.from(Tensor.fromBlob(data, shape));
    }

}
