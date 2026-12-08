package it.lingbot.map;

import android.content.ContentResolver;
import android.content.Context;
import android.content.SharedPreferences;
import android.net.Uri;
import android.os.SystemClock;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.util.Locale;
import java.util.UUID;
import org.json.JSONArray;
import org.json.JSONObject;

final class KaggleJobs {
    private static final String API = "https://api.kaggle.com/v1/";
    private static final String BLOBS = "blobs.BlobApiService/";
    private static final String DATASETS = "datasets.DatasetApiService/";
    private static final String KERNELS = "kernels.KernelsApiService/";
    private static final String NOTEBOOK = "lingbot-map-mobile";
    private static final String PROGRESS = "LINGBOT_PROGRESS ";
    private static final long MAX_VIDEO = 1024L * 1024 * 1024;
    private final Context context;
    private final SharedPreferences settings;

    KaggleJobs(Context context, SharedPreferences settings) {
        this.context = context.getApplicationContext();
        this.settings = settings;
    }

    static boolean validOwner(String owner) {
        return owner.matches("[a-z0-9][a-z0-9_-]{1,39}");
    }

    boolean configured() {
        return validOwner(settings.getString("kaggle_owner", "")) && settings.contains("kaggle_token");
    }

    private String owner() throws IOException {
        return owner(settings.getString("kaggle_owner", ""));
    }

    private static String owner(String owner) throws IOException {
        if (!validOwner(owner)) throw new IOException("Invalid Kaggle username.");
        return owner;
    }

    String submit(ContentResolver resolver, Uri source, String region) throws Exception {
        String owner = owner();
        String id = UUID.randomUUID().toString().replace("-", "");
        String dataset = "lingbot-video-" + id.substring(0, 16);
        File video = File.createTempFile("kaggle-video-", ".mp4", context.getCacheDir());
        try {
            try (InputStream input = resolver.openInputStream(source); OutputStream out = new FileOutputStream(video)) {
                if (input == null || copy(input, out, MAX_VIDEO) == 0) throw new IOException("The video is empty.");
            }
            JSONArray files = new JSONArray();
            try (InputStream input = new FileInputStream(video)) {
                files.put(upload("video.mp4", video.length(), input));
            }
            if (region != null) {
                JSONArray coordinates = new JSONArray();
                for (String value : region.split(",")) coordinates.put(Double.parseDouble(value));
                byte[] request = new JSONObject().put("object_region", coordinates).toString().getBytes(StandardCharsets.UTF_8);
                files.put(upload("request.json", request.length, new java.io.ByteArrayInputStream(request)));
            }
            JSONObject creation = rpc(DATASETS + "CreateDataset", new JSONObject().put("ownerSlug", owner)
                .put("slug", dataset).put("title", dataset).put("licenseName", "unknown")
                .put("isPrivate", true).put("files", files));
            requireAccepted(creation);
            waitForDataset(owner, dataset);
            String reference = owner + "/" + dataset;
            JSONObject result = rpc(KERNELS + "SaveKernel", new JSONObject().put("slug", owner + "/" + NOTEBOOK)
                .put("newTitle", "LingBot Map Mobile").put("language", "python").put("kernelType", "notebook")
                .put("datasetDataSources", new JSONArray().put(reference)).put("text", notebook(reference))
                .put("isPrivate", true).put("enableGpu", true).put("enableInternet", true)
                .put("sessionTimeoutSeconds", 1800).put("machineShape", "NvidiaTeslaT4"));
            requireAccepted(result);
            int version = result.optInt("versionNumber");
            if (version < 1) throw new IOException("Kaggle returned no job version.");
            String job = owner + "_" + id + "_" + version;
            return job;
        } finally {
            video.delete();
        }
    }

    private String notebook(String dataset) throws Exception {
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        try (InputStream input = context.getAssets().open("lingbot-gpu.ipynb")) {
            copy(input, bytes, 2 * 1024 * 1024);
        }
        JSONObject document = new JSONObject(bytes.toString("UTF-8"));
        JSONArray cells = document.getJSONArray("cells");
        JSONObject parameters = cells.getJSONObject(1);
        parameters.put("source", sourceText(parameters.get("source")) + "\nMODE = 'dataset'\nDATASET = '"
            + dataset + "'\n");
        for (int i = 0; i < cells.length(); i++) {
            JSONObject cell = cells.getJSONObject(i);
            if (cell.opt("source") instanceof JSONArray) cell.put("source", sourceText(cell.get("source")));
        }
        return document.toString();
    }

    private static String sourceText(Object source) throws Exception {
        if (source instanceof String) return (String) source;
        StringBuilder text = new StringBuilder();
        JSONArray lines = (JSONArray) source;
        for (int i = 0; i < lines.length(); i++) text.append(lines.getString(i));
        return text.toString();
    }

    private JSONObject upload(String name, long size, InputStream input) throws Exception {
        JSONObject info = rpc(BLOBS + "StartBlobUpload", new JSONObject().put("type", "DATASET")
            .put("name", name).put("contentLength", size));
        HttpURLConnection connection = connect(downloadUrl(info.getString("createUrl")));
        try {
            connection.setRequestMethod("PUT");
            connection.setDoOutput(true);
            connection.setFixedLengthStreamingMode(size);
            try (OutputStream out = connection.getOutputStream()) {
                copy(input, out, size);
            }
            requireSuccess(connection);
        } finally {
            connection.disconnect();
        }
        return new JSONObject().put("token", info.getString("token"));
    }

    private void waitForDataset(String owner, String slug) throws Exception {
        JSONObject request = new JSONObject().put("ownerSlug", owner).put("datasetSlug", slug);
        long deadline = SystemClock.elapsedRealtime() + 180000;
        do {
            try {
                String state = rpc(DATASETS + "GetDatasetStatus", request).optString("status").toLowerCase(Locale.ROOT);
                if (state.contains("ready") || state.equals("complete")) return;
                if (state.contains("error") || state.contains("fail")) throw new IOException("Kaggle could not process the dataset.");
            } catch (EngineClient.HttpError exception) {
                if (exception.status != 404) throw exception;
            }
            Thread.sleep(4000);
        } while (SystemClock.elapsedRealtime() < deadline);
        throw new IOException("Kaggle is still processing the dataset.");
    }

    JSONObject status(String id) throws Exception {
        JSONObject version = version(id);
        JSONObject result = rpc(KERNELS + "GetKernelSessionStatus", version);
        String state = result.optString("status").toUpperCase(Locale.ROOT);
        if ("COMPLETE".equals(state)) {
            JSONObject done = new JSONObject().put("state", "complete");
            try {
                if (findOutput(version, true) != null) done.put("mesh_available", true);
            } catch (IOException ignored) {
                // Output metadata may arrive after the terminal execution state.
            }
            return done;
        }
        if (state.contains("ERROR") || state.contains("FAIL") || state.contains("CANCEL")) {
            return new JSONObject().put("state", "failed").put("error",
                result.optString("failureMessage", "The Kaggle run failed."));
        }
        JSONObject status = new JSONObject().put("state", "running").put("phase", "queued");
        if ("RUNNING".equals(state)) {
            status.put("phase", "preparing");
            try {
                String logs = rpc(KERNELS + "ListKernelSessionOutput", version).optString("log");
                JSONObject progress = latestProgress(logs);
                for (String field : new String[]{"phase", "progress_percent", "eta_seconds"}) {
                    if (progress.has(field)) status.put(field, progress.get(field));
                }
            } catch (IOException | org.json.JSONException ignored) {
                // Logs can arrive later than the job state.
            }
        }
        return status;
    }

    private static JSONObject latestProgress(String logs) {
        String[] lines = logs.split("\r?\n");
        for (int i = lines.length - 1; i >= 0; i--) {
            String line = lines[i].trim();
            if (!line.contains(PROGRESS)) continue;
            if (line.startsWith(",")) line = line.substring(1).trim();
            try {
                if (line.startsWith("{")) line = new JSONObject(line).optString("data", line);
                int start = line.lastIndexOf(PROGRESS);
                if (start >= 0) {
                    return new JSONObject(line.substring(start + PROGRESS.length()).split("\n", 2)[0].trim());
                }
            } catch (org.json.JSONException ignored) {
                // A partially written progress line can arrive with the current log.
            }
        }
        return new JSONObject();
    }

    void result(String id, boolean mesh, OutputStream output) throws IOException {
        try {
            JSONObject version = version(id);
            JSONObject item = findOutput(version, mesh);
            if (item != null) {
                download(downloadUrl(item.getString("url")), output);
                return;
            }
        } catch (IOException exception) {
            throw exception;
        } catch (Exception exception) {
            throw new IOException("Could not read the Kaggle output.", exception);
        }
        throw new EngineClient.HttpError(404);
    }

    private JSONObject findOutput(JSONObject version, boolean mesh) throws Exception {
        JSONObject files = rpc(KERNELS + "ListKernelSessionOutput", version.put("pageSize", 100));
        JSONArray items = files.optJSONArray("files");
        String expected = "lingbot-map/result/" + (mesh ? "mesh.ply" : "scene.ply");
        for (int i = 0; items != null && i < items.length(); i++) {
            JSONObject item = items.getJSONObject(i);
            String name = item.optString("fileName");
            if (expected.equals(name) || ("/kaggle/working/" + expected).equals(name)) return item;
        }
        return null;
    }

    private static void download(URL url, OutputStream output) throws IOException {
        for (int redirect = 0; redirect <= 3; redirect++) {
            HttpURLConnection connection = connect(url);
            try {
                int code = connection.getResponseCode();
                if (code >= 300 && code < 400) {
                    String location = connection.getHeaderField("Location");
                    if (location == null) throw new IOException("Incomplete Kaggle redirect.");
                    url = downloadUrl(new URL(url, location).toString());
                    continue;
                }
                requireSuccess(connection);
                long length = connection.getContentLengthLong();
                try (InputStream input = connection.getInputStream()) {
                    long written = copy(input, output, MAX_VIDEO);
                    if (length >= 0 && length != written) throw new IOException("Incomplete Kaggle download.");
                }
                return;
            } finally {
                connection.disconnect();
            }
        }
        throw new IOException("Too many Kaggle redirects.");
    }

    private JSONObject version(String id) throws Exception {
        String[] parts = id.split("_(?=[0-9a-f]{32}_[0-9]+$)", 2);
        if (parts.length != 2 || !parts[1].matches("[0-9a-f]{32}_[0-9]+")) throw new IOException("Invalid Kaggle job ID.");
        String user = owner(parts[0]);
        String number = parts[1].substring(33);
        return new JSONObject().put("userName", user).put("kernelSlug", NOTEBOOK).put("versionLabel", "v" + number);
    }

    private JSONObject rpc(String path, JSONObject body) throws Exception {
        HttpURLConnection connection = connect(new URL(API + path));
        try {
            connection.setRequestMethod("POST");
            connection.setRequestProperty("Authorization", "Bearer " + KaggleCredential.read(settings));
            connection.setRequestProperty("Content-Type", "application/json");
            connection.setDoOutput(true);
            byte[] data = body.toString().getBytes(StandardCharsets.UTF_8);
            connection.setFixedLengthStreamingMode(data.length);
            try (OutputStream out = connection.getOutputStream()) {
                out.write(data);
            }
            requireSuccess(connection);
            ByteArrayOutputStream result = new ByteArrayOutputStream();
            try (InputStream input = connection.getInputStream()) {
                copy(input, result, 4 * 1024 * 1024);
            }
            return new JSONObject(result.toString("UTF-8"));
        } finally {
            connection.disconnect();
        }
    }

    private static HttpURLConnection connect(URL url) throws IOException {
        HttpURLConnection connection = (HttpURLConnection) url.openConnection();
        connection.setInstanceFollowRedirects(false);
        connection.setConnectTimeout(12000);
        connection.setReadTimeout(60000);
        return connection;
    }

    private static URL downloadUrl(String address) throws IOException {
        URL url = new URL(address);
        String host = url.getHost().toLowerCase(Locale.ROOT);
        if (!"https".equals(url.getProtocol()) || url.getUserInfo() != null
            || !(host.equals("kaggle.com") || host.endsWith(".kaggle.com")
                || host.equals("www.googleapis.com") || host.equals("storage.googleapis.com")
                || host.endsWith(".storage.googleapis.com")
                || host.endsWith(".googleusercontent.com"))) {
            throw new IOException("Invalid Kaggle file URL.");
        }
        return url;
    }

    private static void requireAccepted(JSONObject response) throws IOException {
        if (response.isNull("error")) return;
        String message = response.optString("error");
        if (!message.isEmpty()) throw new IOException(message);
    }

    private static void requireSuccess(HttpURLConnection response) throws IOException {
        int status = response.getResponseCode();
        if (status < 200 || status >= 300) throw new EngineClient.HttpError(status);
    }

    private static long copy(InputStream input, OutputStream output, long limit) throws IOException {
        long total = 0;
        byte[] chunk = new byte[65536];
        for (int size; (size = input.read(chunk)) != -1;) {
            total += size;
            if (total > limit) throw new IOException("File is too large.");
            output.write(chunk, 0, size);
        }
        return total;
    }
}
