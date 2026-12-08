package it.lingbot.map;

import java.nio.FloatBuffer;
import java.util.Arrays;

/** History layout shared by all transformer blocks for a single reconstruction. */
final class NativeHistory {
    private static final float HIDDEN = -10000f;
    private static final int SCALE_FRAMES = 2;
    private final int fullFrames;
    private final int archiveFrames;
    private final int cameraFrames;
    private final int tokensPerFrame;
    private final int specialTokens;
    private final float[] archiveScratch;
    private int retained;

    NativeHistory(int fullFrames, int archiveFrames, int cameraFrames,
                  int tokensPerFrame, int channels, int specialTokens) {
        this.fullFrames = fullFrames;
        this.archiveFrames = archiveFrames;
        this.cameraFrames = cameraFrames;
        this.tokensPerFrame = tokensPerFrame;
        this.specialTokens = specialTokens;
        archiveScratch = new float[specialTokens * 2 * channels];
    }

    int rows() {
        return fullFrames * tokensPerFrame + archiveFrames * specialTokens;
    }

    final class Step {
        final int position;
        final int count;
        final int writeSlot;
        final int cameraSlot;
        final int evictedArchiveSlot;
        final boolean keep;

        private Step(int count, boolean keep) {
            position = retained;
            this.count = count;
            this.keep = keep;
            writeSlot = slot(position, fullFrames);
            cameraSlot = slot(position, cameraFrames);
            evictedArchiveSlot = keep && position >= fullFrames && archiveFrames > 0
                ? (position - fullFrames) % archiveFrames : -1;
        }

        float[] temporalMask() {
            int fullRows = fullFrames * tokensPerFrame;
            float[] attention = new float[rows() + 2 * tokensPerFrame];
            Arrays.fill(attention, HIDDEN);
            Arrays.fill(attention, 0, Math.min(position, fullFrames) * tokensPerFrame, 0);
            if (keep && position >= fullFrames) {
                Arrays.fill(attention, writeSlot * tokensPerFrame, (writeSlot + 1) * tokensPerFrame, HIDDEN);
            }
            int archived = Math.min(archiveFrames, Math.max(0, position - fullFrames) + (evictedArchiveSlot >= 0 ? 1 : 0));
            Arrays.fill(attention, fullRows, fullRows + archived * specialTokens, 0);
            Arrays.fill(attention, rows(), rows() + count * tokensPerFrame, 0);
            return attention;
        }

        float[] cameraMask() {
            float[] attention = new float[cameraFrames + 2];
            Arrays.fill(attention, HIDDEN);
            Arrays.fill(attention, 0, Math.min(position, cameraFrames), 0);
            if (keep && position >= cameraFrames) attention[cameraSlot] = HIDDEN;
            Arrays.fill(attention, cameraFrames, cameraFrames + count, 0);
            return attention;
        }

        void archive(FloatBuffer history) {
            if (evictedArchiveSlot < 0) return;
            int rowValues = archiveScratch.length / specialTokens;
            history.position(writeSlot * tokensPerFrame * rowValues);
            history.get(archiveScratch);
            history.position((fullFrames * tokensPerFrame + evictedArchiveSlot * specialTokens) * rowValues);
            history.put(archiveScratch);
            history.rewind();
        }

        void commit() {
            if (keep) retained += count;
        }
    }

    Step step(int count, boolean keep) {
        return new Step(count, keep);
    }

    private static int slot(int position, int capacity) {
        return position < capacity ? position : SCALE_FRAMES + (position - SCALE_FRAMES) % (capacity - SCALE_FRAMES);
    }
}
