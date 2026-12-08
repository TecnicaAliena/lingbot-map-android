import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.DataInputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.Arrays;
import java.util.Locale;
import org.pytorch.executorch.EValue;
import org.pytorch.executorch.Module;
import org.pytorch.executorch.Tensor;

public final class VulkanBenchmark {
    private static float[] readFloats(Path path, int size) throws Exception {
        byte[] raw = Files.readAllBytes(path);
        if (raw.length != Math.multiplyExact(size, Float.BYTES)) {
            throw new IllegalArgumentException("Wrong tensor byte count in " + path);
        }
        float[] values = new float[size];
        ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(values);
        return values;
    }

    public static void main(String[] args) throws Exception {
        if ((args.length == 5 || args.length == 6) && args[0].equals("--stream-temporal-explicit")) {
            runTemporalExplicit(Paths.get(args[1]), Integer.parseInt(args[2]), Integer.parseInt(args[3]),
                    Integer.parseInt(args[4]), args.length == 6 ? Integer.parseInt(args[5]) : 2);
            System.exit(0);
        }
        if (args.length == 4 && args[0].equals("--stream-temporal")) {
            runTemporal(Paths.get(args[1]), Integer.parseInt(args[2]), Integer.parseInt(args[3]));
            System.exit(0);
        }
        if (args.length >= 4 && args[0].startsWith("--stream")) {
            runStream(Paths.get(args[1]), Integer.parseInt(args[2]), Integer.parseInt(args[3]),
                    args[0], args.length == 5 ? Integer.parseInt(args[4]) : 0);
            System.exit(0);
        }
        if (args.length != 4) {
            throw new IllegalArgumentException("Usage: VulkanBenchmark DIR TOKENS CHANNELS REPEATS");
        }
        Path directory = Paths.get(args[0]);
        int tokens = Integer.parseInt(args[1]);
        int channels = Integer.parseInt(args[2]);
        int repeats = Integer.parseInt(args[3]);
        if (tokens < 1 || channels < 1 || repeats < 1) {
            throw new IllegalArgumentException("Dimensions and repeats must be positive");
        }
        int size = Math.multiplyExact(tokens, channels);
        float[] input = readFloats(directory.resolve("input.f32"), size);
        float[] expected = readFloats(directory.resolve("expected.f32"), size);
        EValue example = EValue.from(Tensor.fromBlob(input, new long[]{1, tokens, channels}));
        double meanMs;
        float[] actual;
        try (Module model = Module.load(directory.resolve("dino.pte").toString())) {
            model.forward(example);
            long start = System.nanoTime();
            EValue[] output = model.forward(example);
            for (int i = 1; i < repeats; i++) {
                output = model.forward(example);
            }
            meanMs = (System.nanoTime() - start) / (1e6 * repeats);
            actual = output[0].toTensor().getDataAsFloatArray();
        }
        if (actual.length != expected.length) {
            throw new IllegalStateException("Output size mismatch");
        }
        double maxError = 0, error2 = 0, reference2 = 0;
        for (int i = 0; i < size; i++) {
            double error = actual[i] - expected[i];
            maxError = Math.max(maxError, Math.abs(error));
            error2 += error * error;
            reference2 += (double) expected[i] * expected[i];
        }
        double relL2 = Math.sqrt(error2 / reference2);
        System.out.printf(Locale.ROOT,
                "{\"mean_ms\":%.4f,\"repeats\":%d,\"max_abs_error\":%.7g,\"relative_l2\":%.7g}%n",
                meanMs, repeats, maxError, relL2);
        if (!Double.isFinite(relL2) || relL2 > 0.02) {
            throw new IllegalStateException("Output differs from the PyTorch reference");
        }
        System.exit(0);
    }

    private static void runStream(Path program, int tokens, int channels, String mode, int outputSize)
            throws Exception {
        String methodPrefix;
        switch (mode) {
            case "--stream-frame-blocks": methodPrefix = "frame_"; break;
            case "--stream-global-mlp": methodPrefix = "global_mlp_"; break;
            case "--stream-depth":
            case "--stream": methodPrefix = null; break;
            default: throw new IllegalArgumentException("Invalid Vulkan stream " + mode);
        }
        int size = Math.multiplyExact(tokens, channels);
        byte[] raw = new byte[Math.multiplyExact(size, Float.BYTES)];
        int resultSize = outputSize > 0 ? outputSize : size;
        byte[] response = resultSize == size ? raw : new byte[Math.multiplyExact(resultSize, Float.BYTES)];
        float[] input = new float[size];
        long[] shape = {1, tokens, channels};
        ByteBuffer bytes = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN);
        ByteBuffer output = ByteBuffer.wrap(response).order(ByteOrder.LITTLE_ENDIAN);
        DataInputStream reader = new DataInputStream(new BufferedInputStream(System.in));
        BufferedOutputStream writer = new BufferedOutputStream(System.out);
        boolean profile = "1".equals(System.getenv("LINGBOT_PROFILE_VULKAN"));
        try (Module model = Module.load(program.toString())) {
            writer.write(1);
            writer.flush();
            for (int first; (first = reader.read()) != -1;) {
                if (methodPrefix != null) {
                    if (first >= 24) {
                        throw new IllegalArgumentException("Invalid frame block index " + first);
                    }
                    reader.readFully(raw);
                } else {
                    raw[0] = (byte) first;
                    reader.readFully(raw, 1, raw.length - 1);
                }
                bytes.asFloatBuffer().get(input);
                EValue tensor = EValue.from(Tensor.fromBlob(input, shape));
                long started = profile ? System.nanoTime() : 0L;
                EValue[] outputs = methodPrefix == null
                        ? model.forward(tensor) : model.execute(methodPrefix + first, tensor);
                float[] result = outputs[0].toTensor().getDataAsFloatArray();
                if (profile) {
                    String stage = mode.equals("--stream") ? "LINGBOT_VULKAN_FORWARD_MS " : mode + "_ms ";
                    System.err.printf(Locale.ROOT, stage + "%.4f%n",
                            (System.nanoTime() - started) / 1e6);
                }
                if (result.length != resultSize) {
                    throw new IllegalStateException("Output size mismatch");
                }
                output.asFloatBuffer().put(result);
                writer.write(response);
                writer.flush();
            }
        }
    }

    private static void runTemporal(Path program, int tokensPerFrame, int channels) throws Exception {
        int ropeChannels = 64;
        int maxTokens = 2 * tokensPerFrame;
        byte[] raw = new byte[Math.multiplyExact(maxTokens * channels, Float.BYTES)];
        byte[] rawRope = new byte[Math.multiplyExact(maxTokens * ropeChannels, Float.BYTES)];
        ByteBuffer bytes = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN);
        ByteBuffer ropeBytes = ByteBuffer.wrap(rawRope).order(ByteOrder.LITTLE_ENDIAN);
        DataInputStream reader = new DataInputStream(new BufferedInputStream(System.in));
        BufferedOutputStream writer = new BufferedOutputStream(System.out);
        boolean profile = "1".equals(System.getenv("LINGBOT_PROFILE_VULKAN"));
        try (Module model = Module.load(program.toString())) {
            writer.write(1);
            writer.flush();
            for (int index; (index = reader.read()) != -1;) {
                int frames = reader.readUnsignedByte();
                int startPosition = reader.readInt();
                if (index >= 24 || frames < 1 || frames > 2 || startPosition < 0) {
                    throw new IllegalArgumentException("Invalid temporal block request");
                }
                int tokens = frames * tokensPerFrame;
                int tokenCount = tokens * channels;
                int ropeCount = tokens * ropeChannels;
                reader.readFully(raw, 0, tokenCount * Float.BYTES);
                reader.readFully(rawRope, 0, ropeCount * Float.BYTES);
                float[] input = new float[tokenCount];
                float[] rope = new float[ropeCount];
                bytes.asFloatBuffer().get(input);
                ropeBytes.asFloatBuffer().get(rope);
                EValue tokenValue = EValue.from(Tensor.fromBlob(input, new long[]{1, tokens, channels}));
                EValue ropeValue = EValue.from(Tensor.fromBlob(rope, new long[]{1, tokens, ropeChannels}));
                EValue pos = EValue.from(Tensor.fromBlob(new long[]{startPosition}, new long[]{1}));
                long started = profile ? System.nanoTime() : 0L;
                EValue[] outputs = model.execute("temporal_" + index, tokenValue, ropeValue, pos);
                float[] result = outputs[0].toTensor().getDataAsFloatArray();
                if (profile) {
                    System.err.printf(Locale.ROOT, "--stream-temporal_ms %.4f%n",
                            (System.nanoTime() - started) / 1e6);
                }
                if (result.length != tokenCount) {
                    throw new IllegalStateException("Output size mismatch");
                }
                bytes.asFloatBuffer().put(result);
                writer.write(raw, 0, tokenCount * Float.BYTES);
                writer.flush();
            }
        }
    }

    private static void runTemporalExplicit(Path program, int tokensPerFrame, int channels,
            int capacityFrames, int queryFrames) throws Exception {
        int ropeChannels = 64;
        if (queryFrames < 1 || queryFrames > 2) {
            throw new IllegalArgumentException("Invalid temporal query frame count");
        }
        int queryTokens = queryFrames * tokensPerFrame;
        int capacity = Math.multiplyExact(capacityFrames, tokensPerFrame);
        int kvChannels = 2 * channels;
        FloatBuffer[] history = new FloatBuffer[24];
        long[] historyShape = {1, capacity, kvChannels};
        long[] inputShape = {1, queryTokens, channels};
        long[] ropeShape = {1, queryTokens, ropeChannels};
        long[] maskShape = {1, 1, 1, capacity + queryTokens};
        float[] mask = new float[capacity + queryTokens];
        byte[] raw = new byte[Math.multiplyExact(queryTokens * channels, Float.BYTES)];
        byte[] rawRope = new byte[Math.multiplyExact(queryTokens * ropeChannels, Float.BYTES)];
        ByteBuffer bytes = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN);
        ByteBuffer ropeBytes = ByteBuffer.wrap(rawRope).order(ByteOrder.LITTLE_ENDIAN);
        DataInputStream reader = new DataInputStream(new BufferedInputStream(System.in));
        BufferedOutputStream writer = new BufferedOutputStream(System.out);
        boolean profile = "1".equals(System.getenv("LINGBOT_PROFILE_VULKAN"));
        try (Module model = Module.load(program.toString())) {
            writer.write(1);
            writer.flush();
            for (int index; (index = reader.read()) != -1;) {
                int frames = reader.readUnsignedByte(), start = reader.readInt();
                if (index >= history.length || frames > queryFrames || start < 0 || start > capacity) {
                    throw new IllegalArgumentException("Invalid temporal block request");
                }
                if (history[index] == null) {
                    history[index] = Tensor.allocateFloatBuffer(capacity * kvChannels);
                }
                FloatBuffer cache = history[index];
                if (frames == 0) {
                    byte[] seed = new byte[Math.multiplyExact(start * kvChannels, Float.BYTES)];
                    reader.readFully(seed);
                    cache.put(ByteBuffer.wrap(seed).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer());
                    cache.rewind();
                    writer.write(1);
                    writer.flush();
                    continue;
                }
                int active = frames * tokensPerFrame;
                reader.readFully(raw, 0, active * channels * Float.BYTES);
                reader.readFully(rawRope, 0, active * ropeChannels * Float.BYTES);
                float[] input = new float[queryTokens * channels];
                float[] rope = new float[queryTokens * ropeChannels];
                bytes.asFloatBuffer().get(input, 0, active * channels);
                ropeBytes.asFloatBuffer().get(rope, 0, active * ropeChannels);
                Arrays.fill(mask, 0);
                Arrays.fill(mask, start, capacity, -10000);
                Arrays.fill(mask, capacity + active, mask.length, -10000);
                EValue tokenValue = EValue.from(Tensor.fromBlob(input, inputShape));
                EValue ropeValue = EValue.from(Tensor.fromBlob(rope, ropeShape));
                EValue historyValue = EValue.from(Tensor.fromBlob(cache, historyShape));
                EValue maskValue = EValue.from(Tensor.fromBlob(mask, maskShape));
                long started = profile ? System.nanoTime() : 0L;
                EValue[] output = model.execute("temporal_" + index, tokenValue, ropeValue, historyValue, maskValue);
                float[] result = output[0].toTensor().getDataAsFloatArray();
                if (profile) {
                    System.err.printf(Locale.ROOT, "--stream-temporal-explicit_ms %.4f%n",
                            (System.nanoTime() - started) / 1e6);
                }
                if (result.length != queryTokens * 3 * channels) {
                    throw new IllegalStateException("Output size mismatch");
                }
                FloatBuffer response = bytes.asFloatBuffer();
                for (int token = 0; token < active; token++) {
                    int offset = token * 3 * channels;
                    response.put(result, offset, channels);
                    if (start + token < capacity) {
                        cache.position((start + token) * kvChannels);
                        cache.put(result, offset + channels, kvChannels);
                    }
                }
                cache.rewind();
                writer.write(raw, 0, active * channels * Float.BYTES);
                writer.flush();
            }
        }
    }
}
