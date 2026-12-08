package it.lingbot.map;

import java.io.IOException;
import java.util.Arrays;

final class NativeObjectVolume {
    private final float[] region = new float[4];
    private final float[] midpoint = new float[3];
    private final float[] extent = new float[3];
    private final float[] firstPose = new float[12];
    private boolean initialized;
    private boolean first;
    private float seedDepth;
    private float tolerance;

    NativeObjectVolume(String selection) {
        String[] parts = selection.split(",");
        for (int i = 0; i < region.length; i++) region[i] = Float.parseFloat(parts[i]);
    }

    void begin(float[] surface, float[] intrinsics, float[] poses, int index, int size) throws IOException {
        first = !initialized;
        if (!first) return;
        int n = 0, intr = index * 9;
        float[] seed = new float[size * size];
        float centerX = (region[0] + region[2]) / 2f, centerY = (region[1] + region[3]) / 2f;
        for (int y = 0; y < size; y++) {
            for (int x = 0; x < size; x++) {
                if (Math.abs(x / (float) size - centerX) <= (region[2] - region[0]) * .25f
                    && Math.abs(y / (float) size - centerY) <= (region[3] - region[1]) * .25f
                    && valid(surface, y * size + x, size * size)) seed[n++] = surface[y * size + x];
            }
        }
        if (n < 8) throw new IOException("Not enough points at the center of the selection.");
        Arrays.sort(seed, 0, n);
        seedDepth = percentile(seed, n, .5f);
        for (int i = 0; i < n; i++) seed[i] = Math.abs(seed[i] - seedDepth);
        Arrays.sort(seed, 0, n);
        tolerance = Math.max(.035f * seedDepth, Math.min(.22f * seedDepth, 3 * percentile(seed, n, .5f)));
        float[][] positions = new float[3][size * size];
        int count = 0;
        for (int y = (int) Math.ceil(region[1] * size); y < region[3] * size; y++) {
            for (int x = (int) Math.ceil(region[0] * size); x < region[2] * size; x++) {
                int pixel = y * size + x;
                float depth = surface[pixel];
                if (!valid(surface, pixel, size * size) || Math.abs(depth - seedDepth) > tolerance) continue;
                positions[0][count] = (x - intrinsics[intr + 2]) * depth / intrinsics[intr];
                positions[1][count] = (y - intrinsics[intr + 5]) * depth / intrinsics[intr + 4];
                positions[2][count++] = depth;
            }
        }
        if (count < 8) throw new IOException("The selection does not identify a consistent surface.");
        for (int axis = 0; axis < 3; axis++) {
            Arrays.sort(positions[axis], 0, count);
            float low = percentile(positions[axis], count, .025f), high = percentile(positions[axis], count, .975f);
            midpoint[axis] = (low + high) / 2;
            extent[axis] = Math.max((high - low) / 2, seedDepth * .008f);
        }
        extent[2] = Math.max(extent[2] * 1.2f, Math.max(extent[0], extent[1]) * .60f);
        extent[0] *= 1.15f;
        extent[1] *= 1.15f;
        System.arraycopy(poses, index * 12, firstPose, 0, firstPose.length);
        initialized = true;
    }

    boolean contains(int x, int y, int size, float depth, float worldX, float worldY, float worldZ) {
        if (first) return x >= region[0] * size && x < region[2] * size && y >= region[1] * size
            && y < region[3] * size && Math.abs(depth - seedDepth) <= tolerance;
        float dx = worldX - firstPose[3], dy = worldY - firstPose[7], dz = worldZ - firstPose[11];
        for (int axis = 0; axis < 3; axis++) {
            float local = dx * firstPose[axis] + dy * firstPose[4 + axis] + dz * firstPose[8 + axis];
            if (Math.abs(local - midpoint[axis]) > extent[axis]) return false;
        }
        return true;
    }

    private static boolean valid(float[] frame, int pixel, int plane) {
        float depth = frame[pixel], certainty = frame[pixel + plane];
        return Float.isFinite(depth) && depth > 0 && Float.isFinite(certainty) && certainty >= 1.5;
    }

    private static float percentile(float[] sorted, int length, float q) {
        float location = (length - 1) * q;
        int low = (int) location, high = (int) Math.ceil(location);
        return sorted[low] + (location - low) * (sorted[high] - sorted[low]);
    }
}
