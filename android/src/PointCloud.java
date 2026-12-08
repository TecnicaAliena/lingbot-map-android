package it.lingbot.map;

import java.io.EOFException;
import java.io.File;
import java.io.IOException;
import java.io.RandomAccessFile;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;

final class PointCloud {
    private static final int RECORD = 15;
    private static final int DISPLAY_LIMIT = 200000;
    final FloatBuffer vertices;
    final int count;

    private PointCloud(FloatBuffer vertices, int count) {
        this.vertices = vertices;
        this.count = count;
    }

    static PointCloud read(File file) throws IOException {
        try (RandomAccessFile source = new RandomAccessFile(file, "r")) {
            Header header = readHeader(source);
            if (header.faces != 0) throw new IOException("The file contains a mesh");
            long total = header.vertices;
            if (total < 1 || total > (source.length() - source.getFilePointer()) / RECORD) {
                throw new IOException("Nuvola vuota o incompleta");
            }
            long stride = (total + DISPLAY_LIMIT - 1) / DISPLAY_LIMIT;
            int capacity = (int) ((total + stride - 1) / stride);
            FloatBuffer vertices = ByteBuffer.allocateDirect(capacity * 6 * Float.BYTES)
                .order(ByteOrder.nativeOrder()).asFloatBuffer();
            float[] low = {Float.POSITIVE_INFINITY, Float.POSITIVE_INFINITY, Float.POSITIVE_INFINITY};
            float[] high = {Float.NEGATIVE_INFINITY, Float.NEGATIVE_INFINITY, Float.NEGATIVE_INFINITY};
            byte[] data = new byte[RECORD * 4096];
            ByteBuffer block = ByteBuffer.wrap(data).order(ByteOrder.LITTLE_ENDIAN);
            long nextPoint = 0;
            for (long start = 0; start < total;) {
                int rows = (int) Math.min(4096, total - start);
                source.readFully(data, 0, rows * RECORD);
                for (; nextPoint < start + rows; nextPoint += stride) {
                    block.position((int) (nextPoint - start) * RECORD);
                    float x = block.getFloat(), y = -block.getFloat(), z = -block.getFloat();
                    if (!Float.isFinite(x) || !Float.isFinite(y) || !Float.isFinite(z)) continue;
                    vertices.put(x).put(y).put(z);
                    for (int channel = 0; channel < 3; channel++) {
                        vertices.put((block.get() & 255) / 255f);
                    }
                    low[0] = Math.min(low[0], x);
                    low[1] = Math.min(low[1], y);
                    low[2] = Math.min(low[2], z);
                    high[0] = Math.max(high[0], x);
                    high[1] = Math.max(high[1], y);
                    high[2] = Math.max(high[2], z);
                }
                start += rows;
            }
            int count = vertices.position() / 6;
            if (count == 0) throw new IOException("No valid points");
            normalize(vertices, count, low, high);
            vertices.position(0);
            return new PointCloud(vertices, count);
        }
    }

    static final class Header {
        final long vertices;
        final long faces;

        Header(long vertices, long faces) {
            this.vertices = vertices;
            this.faces = faces;
        }
    }

    static Header readHeader(RandomAccessFile source) throws IOException {
        if (!"ply".equals(line(source)) || !"format binary_little_endian 1.0".equals(line(source))) {
            throw new IOException("Unsupported PLY format");
        }
        String[] properties = {"float x", "float y", "float z", "uchar red", "uchar green", "uchar blue"};
        long count = -1;
        long faces = -1;
        boolean faceProperty = false;
        int property = 0;
        while (source.getFilePointer() < 16384) {
            String line = line(source);
            if (line.equals("end_header") && property == properties.length && count >= 0
                    && (faces == -1 || faceProperty)) return new Header(count, Math.max(0, faces));
            if (line.startsWith("comment ") || line.startsWith("obj_info ")) continue;
            if (line.startsWith("element vertex ") && count == -1) {
                try {
                    count = Long.parseLong(line.substring(15));
                    continue;
                } catch (NumberFormatException exception) {
                    throw new IOException("Invalid PLY point count", exception);
                }
            }
            if (count >= 0 && property < properties.length && line.equals("property " + properties[property])) {
                property++;
                continue;
            }
            if (property == properties.length && faces == -1 && line.startsWith("element face ")) {
                try {
                    faces = Long.parseLong(line.substring(13));
                    if (faces >= 0) continue;
                } catch (NumberFormatException exception) {
                    throw new IOException("Invalid PLY face count", exception);
                }
            }
            if (faces >= 0 && !faceProperty && line.equals("property list uchar int vertex_indices")) {
                faceProperty = true;
                continue;
            }
            throw new IOException("Unsupported PLY structure");
        }
        throw new IOException("PLY header is too large");
    }

    private static String line(RandomAccessFile source) throws IOException {
        StringBuilder text = new StringBuilder();
        for (int offset = 0; offset < 1024; offset++) {
            int next = source.read();
            if (next == -1) throw new EOFException("Incomplete PLY header");
            if (next == '\n') return text.toString().trim();
            text.append((char) next);
        }
        throw new IOException("Invalid PLY header");
    }

    private static void normalize(FloatBuffer vertices, int count, float[] low, float[] high) {
        double[] center = new double[3];
        double extent = 1e-8;
        for (int axis = 0; axis < 3; axis++) {
            center[axis] = ((double) low[axis] + high[axis]) / 2;
            extent = Math.max(extent, ((double) high[axis] - low[axis]) / 2);
        }
        for (int index = 0; index < count * 6; index += 6) {
            for (int axis = 0; axis < 3; axis++) {
                int position = index + axis;
                vertices.put(position, (float) ((vertices.get(position) - center[axis]) / extent));
            }
        }
    }
}
