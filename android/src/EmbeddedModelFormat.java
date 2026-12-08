package it.lingbot.map;

import java.io.File;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import org.json.JSONException;
import org.json.JSONObject;

final class EmbeddedModelFormat {
    static final String MANIFEST = "native-stream.json";
    final boolean streaming;
    final int temporalFrames;
    final int archivedFrames;
    final int cameraFrames;
    final int maxSamples;

    private EmbeddedModelFormat(boolean streaming, int temporalFrames, int archivedFrames, int cameraFrames,
                                int maxSamples) {
        this.streaming = streaming;
        this.temporalFrames = temporalFrames;
        this.archivedFrames = archivedFrames;
        this.cameraFrames = cameraFrames;
        this.maxSamples = maxSamples;
    }

    static EmbeddedModelFormat load(File folder) throws IOException {
        File path = new File(folder, MANIFEST);
        if (!path.isFile()) return new EmbeddedModelFormat(false, 4, 0, 16, 6);
        if (path.length() > 4096) throw new IOException("The model manifest is too large.");
        try {
            JSONObject format = new JSONObject(new String(Files.readAllBytes(path.toPath()), StandardCharsets.UTF_8));
            int temporal = format.getInt("temporal_frames");
            int archived = format.getInt("archive_frames");
            int camera = format.getInt("camera_frames");
            if (format.getInt("version") == 2 && temporal == 6 && archived == 64 && camera == 64) {
                return new EmbeddedModelFormat(true, temporal, archived, camera, 4096);
            }
        } catch (JSONException error) {
            throw new IOException("Invalid model manifest.", error);
        }
        throw new IOException("Unsupported built-in model format.");
    }
}
