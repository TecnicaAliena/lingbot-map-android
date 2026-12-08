package it.lingbot.map;

import java.io.File;
import java.io.IOException;
import java.io.RandomAccessFile;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.nio.channels.FileChannel;

final class SurfaceMesh {
    private static final int FACE_LIMIT = 300000;
    private static final int VERTEX_BYTES = 15;
    private static final int FACE_BYTES = 13;
    final FloatBuffer vertices;
    final int count;

    private SurfaceMesh(FloatBuffer vertices, int count) {
        this.vertices = vertices;
        this.count = count;
    }

    static SurfaceMesh read(File file) throws IOException {
        try (RandomAccessFile source = new RandomAccessFile(file, "r")) {
            PointCloud.Header header = PointCloud.readHeader(source);
            long start = source.getFilePointer();
            if (header.vertices <= 0 || header.vertices > Integer.MAX_VALUE / VERTEX_BYTES
                || header.faces <= 0 || header.faces > Integer.MAX_VALUE / FACE_BYTES) {
                throw new IOException("Unsupported mesh size");
            }
            long vertexBytes = header.vertices * VERTEX_BYTES;
            long faceBytes = header.faces * FACE_BYTES;
            if (vertexBytes + faceBytes > source.length() - start) throw new IOException("Incomplete mesh file");
            FileChannel channel = source.getChannel();
            ByteBuffer positions = channel.map(FileChannel.MapMode.READ_ONLY, start, vertexBytes).order(ByteOrder.LITTLE_ENDIAN);
            ByteBuffer faces = channel.map(FileChannel.MapMode.READ_ONLY, start + vertexBytes, faceBytes).order(ByteOrder.LITTLE_ENDIAN);
            int sampled = (int) Math.min(header.faces, FACE_LIMIT);
            FloatBuffer output = ByteBuffer.allocateDirect(sampled * 3 * 9 * Float.BYTES)
                .order(ByteOrder.nativeOrder()).asFloatBuffer();
            float[] points = new float[9];
            int[] colors = new int[9];
            float[] lo = {Float.POSITIVE_INFINITY, Float.POSITIVE_INFINITY, Float.POSITIVE_INFINITY};
            float[] hi = {Float.NEGATIVE_INFINITY, Float.NEGATIVE_INFINITY, Float.NEGATIVE_INFINITY};
            for (int face = 0; face < sampled; face++) {
                faces.position((int) ((face * header.faces / sampled) * FACE_BYTES));
                if (faces.get() != 3) throw new IOException("The PLY file contains non-triangular faces");
                boolean valid = true;
                for (int corner = 0; corner < 3; corner++) {
                    int id = faces.getInt();
                    if (id < 0 || id >= header.vertices) throw new IOException("Invalid triangle index");
                    positions.position(id * VERTEX_BYTES);
                    for (int axis = 0; axis < 3; axis++) {
                        float value = positions.getFloat();
                        points[corner * 3 + axis] = axis == 0 ? value : -value;
                        valid &= Float.isFinite(value);
                    }
                    for (int color = 0; color < 3; color++) colors[corner * 3 + color] = positions.get() & 255;
                }
                if (valid) append(output, points, colors, lo, hi);
            }
            int count = output.position() / 9;
            if (count == 0) throw new IOException("The mesh has no valid triangles");
            normalize(output, count, lo, hi);
            output.position(0);
            return new SurfaceMesh(output, count);
        }
    }

    private static void append(FloatBuffer output, float[] p, int[] colors, float[] lo, float[] hi) {
        double ux = (double) p[3] - p[0], uy = (double) p[4] - p[1], uz = (double) p[5] - p[2];
        double vx = (double) p[6] - p[0], vy = (double) p[7] - p[1], vz = (double) p[8] - p[2];
        double nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
        double norm = Math.sqrt(nx * nx + ny * ny + nz * nz);
        if (!(norm > 0) || !Double.isFinite(norm)) return;
        for (int off = 0; off < 9; off += 3) {
            for (int axis = 0; axis < 3; axis++) {
                float coordinate = p[off + axis];
                lo[axis] = Math.min(lo[axis], coordinate);
                hi[axis] = Math.max(hi[axis], coordinate);
                output.put(coordinate);
            }
            for (int color = 0; color < 3; color++) output.put(colors[off + color] / 255f);
            output.put((float) (nx / norm)).put((float) (ny / norm)).put((float) (nz / norm));
        }
    }

    private static void normalize(FloatBuffer vertices, int count, float[] low, float[] high) {
        double[] center = new double[3];
        double extent = 1e-8;
        for (int axis = 0; axis < 3; axis++) {
            center[axis] = ((double) low[axis] + high[axis]) / 2;
            extent = Math.max(extent, ((double) high[axis] - low[axis]) / 2);
        }
        for (int index = 0; index < count * 9; index += 9) {
            for (int axis = 0; axis < 3; axis++) {
                int position = index + axis;
                vertices.put(position, (float) ((vertices.get(position) - center[axis]) / extent));
            }
        }
    }
}
