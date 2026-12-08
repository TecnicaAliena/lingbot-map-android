package it.lingbot.map;

import java.nio.FloatBuffer;

/** Uses the checkpoint's exported spatial positions and computes the temporal axis on demand. */
final class NativeRope {
    private static final int HEAD_DIM = 64;
    private static final int TIME_DIM = 20;
    private final int tokens;
    private final float[] spatial;
    private final double[] inverse = new double[TIME_DIM / 2];

    NativeRope(int tokens, FloatBuffer exported) {
        this.tokens = tokens;
        spatial = new float[tokens * (HEAD_DIM - TIME_DIM)];
        for (int token = 0; token < tokens; token++) {
            exported.position(token * HEAD_DIM + TIME_DIM);
            exported.get(spatial, token * (HEAD_DIM - TIME_DIM), HEAD_DIM - TIME_DIM);
        }
        for (int frequency = 0; frequency < inverse.length; frequency++) {
            inverse[frequency] = 1.0 / Math.pow(10000.0, 2.0 * frequency / TIME_DIM);
        }
    }

    float[] positions(int start, int count) {
        float[] result = new float[2 * tokens * HEAD_DIM];
        float[] time = new float[TIME_DIM];
        for (int frame = 0; frame < count; frame++) {
            for (int frequency = 0; frequency < inverse.length; frequency++) {
                double phase = (start + frame) * inverse[frequency];
                time[2 * frequency] = (float) Math.cos(phase);
                time[2 * frequency + 1] = (float) Math.sin(phase);
            }
            for (int token = 0; token < tokens; token++) {
                int offset = (frame * tokens + token) * HEAD_DIM;
                System.arraycopy(time, 0, result, offset, TIME_DIM);
                System.arraycopy(spatial, token * (HEAD_DIM - TIME_DIM), result, offset + TIME_DIM, HEAD_DIM - TIME_DIM);
            }
        }
        return result;
    }
}
