package it.lingbot.map;

import java.io.BufferedOutputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.Arrays;

final class DepthSurface implements AutoCloseable {
    private static final int STRIDE = 2;
    private static final float DEPTH_JUMP = .05f;
    private final File vertices;
    private final File triangles;
    private final OutputStream positions;
    private final OutputStream faces;
    private final int size;
    private int vertexCount;
    private int faceCount;

    DepthSurface(File directory, int size) throws IOException {
        this.size = size;
        vertices = new File(directory, "mesh-vertices.tmp");
        triangles = new File(directory, "mesh-faces.tmp");
        positions = new BufferedOutputStream(new FileOutputStream(vertices));
        try {
            faces = new BufferedOutputStream(new FileOutputStream(triangles));
        } catch (IOException error) {
            positions.close();
            vertices.delete();
            throw error;
        }
    }

    void add(float[] surface, int[] colors, float[] poses, float[] intrinsics, int index, NativeObjectVolume object)
            throws IOException {
        int side = (size + STRIDE - 1) / STRIDE;
        int samples = side * side;
        int pose = index * 12, intr = index * 9;
        float[] depth = new float[samples];
        float[] world = new float[samples * 3];
        int[] sampleColors = new int[samples];
        for (int id = 0; id < samples; id++) {
            int x = (id % side) * STRIDE, y = (id / side) * STRIDE;
            int pixel = y * size + x;
            float z = surface[pixel], certainty = surface[size * size + pixel];
            if (!Float.isFinite(z) || z <= 0 || !Float.isFinite(certainty) || certainty < 1.5f) continue;
            float xc = (x - intrinsics[intr + 2]) * z / intrinsics[intr];
            float yc = (y - intrinsics[intr + 5]) * z / intrinsics[intr + 4];
            for (int axis = 0; axis < 3; axis++) {
                int row = pose + axis * 4;
                world[id * 3 + axis] = poses[row] * xc + poses[row + 1] * yc + poses[row + 2] * z + poses[row + 3];
            }
            int row = id * 3;
            if (!Float.isFinite(world[row]) || !Float.isFinite(world[row + 1]) || !Float.isFinite(world[row + 2])) continue;
            if (object != null && !object.contains(x, y, size, z, world[row], world[row + 1], world[row + 2])) continue;
            depth[id] = z;
            sampleColors[id] = colors[pixel];
        }
        int[] mapped = new int[samples];
        Arrays.fill(mapped, -1);
        ByteBuffer vertexBlock = ByteBuffer.allocate(samples * 15).order(ByteOrder.LITTLE_ENDIAN);
        ByteBuffer faceBlock = ByteBuffer.allocate((side - 1) * (side - 1) * 2 * 13).order(ByteOrder.LITTLE_ENDIAN);
        for (int row = 0; row < side - 1; row++) {
            for (int col = 0; col < side - 1; col++) {
                int a = row * side + col, b = a + 1, c = a + side, d = c + 1;
                if (Math.abs(depth[b] - depth[c]) < Math.abs(depth[a] - depth[d])) {
                    triangle(a, c, b, depth, world, sampleColors, mapped, vertexBlock, faceBlock);
                    triangle(c, d, b, depth, world, sampleColors, mapped, vertexBlock, faceBlock);
                } else {
                    triangle(a, c, d, depth, world, sampleColors, mapped, vertexBlock, faceBlock);
                    triangle(a, d, b, depth, world, sampleColors, mapped, vertexBlock, faceBlock);
                }
            }
        }
        positions.write(vertexBlock.array(), 0, vertexBlock.position());
        faces.write(faceBlock.array(), 0, faceBlock.position());
    }

    private void triangle(int a, int b, int c, float[] depth, float[] world, int[] colors, int[] mapped,
                          ByteBuffer verticesOut, ByteBuffer facesOut) {
        float near = Math.min(depth[a], Math.min(depth[b], depth[c]));
        float far = Math.max(depth[a], Math.max(depth[b], depth[c]));
        if (near <= 0 || far - near > DEPTH_JUMP * near) return;
        facesOut.put((byte) 3);
        facesOut.putInt(vertex(a, world, colors, mapped, verticesOut));
        facesOut.putInt(vertex(b, world, colors, mapped, verticesOut));
        facesOut.putInt(vertex(c, world, colors, mapped, verticesOut));
        faceCount++;
    }

    private int vertex(int id, float[] world, int[] colors, int[] mapped, ByteBuffer out) {
        if (mapped[id] == -1) {
            mapped[id] = vertexCount++;
            out.putFloat(world[id * 3]).putFloat(world[id * 3 + 1]).putFloat(world[id * 3 + 2]);
            int rgb = colors[id];
            out.put((byte) (rgb >>> 16)).put((byte) (rgb >>> 8)).put((byte) rgb);
        }
        return mapped[id];
    }

    int write(File destination) throws IOException {
        if (faceCount == 0) return 0;
        positions.flush();
        faces.flush();
        try (OutputStream output = new BufferedOutputStream(new FileOutputStream(destination))) {
            output.write(("ply\nformat binary_little_endian 1.0\nelement vertex " + vertexCount
                + "\nproperty float x\nproperty float y\nproperty float z\n"
                + "property uchar red\nproperty uchar green\nproperty uchar blue\nelement face " + faceCount
                + "\nproperty list uchar int vertex_indices\nend_header\n").getBytes(StandardCharsets.US_ASCII));
            Files.copy(vertices.toPath(), output);
            Files.copy(triangles.toPath(), output);
        }
        return faceCount;
    }

    @Override public void close() throws IOException {
        try (OutputStream pointsOut = positions; OutputStream facesOut = faces) {
            // Close both streams before deleting their temporary files.
        } finally {
            vertices.delete();
            triangles.delete();
        }
    }
}
