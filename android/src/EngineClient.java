package it.lingbot.map;

import android.content.ContentResolver;
import android.net.Uri;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import org.json.JSONObject;

final class EngineClient {
    static final String LOCAL = "http://127.0.0.1:8765";
    static final String NATIVE = "embedded";
    static final String KAGGLE = "kaggle";
    private final String base;
    private final String token;
    private final NativeJobs nativeJobs;
    private final KaggleJobs kaggle;

    static final class HttpError extends IOException {
        final int status;

        HttpError(int status) {
            super("Engine returned HTTP " + status);
            this.status = status;
        }
    }

    EngineClient(String base, String token, NativeJobs nativeJobs, KaggleJobs kaggle) {
        this.base = base.replaceAll("/+$", "");
        this.token = token;
        this.nativeJobs = NATIVE.equals(base) ? nativeJobs : null;
        this.kaggle = KAGGLE.equals(base) ? kaggle : null;
    }

    static boolean validCloud(String address) {
        try {
            URL url = new URL(address);
            return "https".equals(url.getProtocol()) && !url.getHost().isEmpty()
                && url.getUserInfo() == null && url.getQuery() == null && url.getRef() == null;
        } catch (IOException error) {
            return false;
        }
    }

    private HttpURLConnection connect(String path) throws IOException {
        HttpURLConnection connection = (HttpURLConnection) new URL(base + "/v1/jobs" + path).openConnection();
        prepare(connection);
        return connection;
    }

    private void prepare(HttpURLConnection connection) {
        connection.setInstanceFollowRedirects(false);
        connection.setConnectTimeout(8000);
        connection.setReadTimeout(30000);
        if (!token.isEmpty()) connection.setRequestProperty("Authorization", "Bearer " + token);
    }

    String submit(ContentResolver resolver, Uri video, String objectRegion) throws Exception {
        if (nativeJobs != null) return nativeJobs.submit(resolver, video, objectRegion);
        if (kaggle != null) return kaggle.submit(resolver, video, objectRegion);
        if (objectRegion != null) {
            HttpURLConnection capabilities = (HttpURLConnection) new URL(base + "/v1/capabilities").openConnection();
            try {
                prepare(capabilities);
                if (!readJson(capabilities).optBoolean("object_region")) {
                    throw new IOException("This engine does not support object scanning");
                }
            } finally {
                capabilities.disconnect();
            }
        }
        HttpURLConnection connection = connect("");
        try (InputStream input = resolver.openInputStream(video)) {
            if (input == null) throw new IOException("Could not read the video");
            connection.setRequestMethod("POST");
            connection.setRequestProperty("Content-Type", "application/octet-stream");
            if (objectRegion != null) connection.setRequestProperty("X-LingBot-Object-Region", objectRegion);
            connection.setDoOutput(true);
            connection.setChunkedStreamingMode(65536);
            try (OutputStream output = connection.getOutputStream()) {
                copy(input, output);
            }
            String id = readJson(connection).getString("id");
            if (!id.matches("[A-Za-z0-9_-]{1,96}")) throw new IOException("Invalid job ID");
            return id;
        } finally {
            connection.disconnect();
        }
    }

    JSONObject status(String id) throws Exception {
        if (nativeJobs != null) return nativeJobs.status(id);
        if (kaggle != null) return kaggle.status(id);
        HttpURLConnection connection = connect("/" + id);
        try {
            return readJson(connection);
        } finally {
            connection.disconnect();
        }
    }

    void result(String id, boolean mesh, OutputStream output) throws IOException {
        if (nativeJobs != null) {
            nativeJobs.result(id, mesh, output);
            return;
        }
        if (kaggle != null) {
            kaggle.result(id, mesh, output);
            return;
        }
        HttpURLConnection connection = connect("/" + id + (mesh ? "/mesh.ply" : "/scene.ply"));
        try {
            requireSuccess(connection);
            try (InputStream input = connection.getInputStream()) {
                copy(input, output);
            }
        } finally {
            connection.disconnect();
        }
    }

    private static JSONObject readJson(HttpURLConnection connection) throws Exception {
        requireSuccess(connection);
        try (InputStream input = connection.getInputStream()) {
            ByteArrayOutputStream bytes = new ByteArrayOutputStream();
            byte[] buffer = new byte[4096];
            int count;
            while ((count = input.read(buffer)) != -1) {
                if (bytes.size() + count > 32768) throw new IOException("Response is too large");
                bytes.write(buffer, 0, count);
            }
            return new JSONObject(new String(bytes.toByteArray(), StandardCharsets.UTF_8));
        }
    }

    private static void requireSuccess(HttpURLConnection connection) throws IOException {
        int status = connection.getResponseCode();
        if (status < 200 || status >= 300) throw new HttpError(status);
    }

    private static void copy(InputStream input, OutputStream output) throws IOException {
        byte[] buffer = new byte[65536];
        int count;
        while ((count = input.read(buffer)) != -1) output.write(buffer, 0, count);
    }
}
