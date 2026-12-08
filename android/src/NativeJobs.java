package it.lingbot.map;

import android.content.ContentResolver;
import android.content.Context;
import android.net.Uri;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.StandardCopyOption;
import java.util.Arrays;
import java.util.HashSet;
import java.util.Set;
import java.util.UUID;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.zip.ZipEntry;
import java.util.zip.ZipInputStream;
import org.json.JSONObject;

final class NativeJobs {
    private static final ExecutorService PROCESSING = Executors.newSingleThreadExecutor();
    private static String active;
    private final File files;

    NativeJobs(Context context) {
        files = context.getApplicationContext().getFilesDir();
    }

    boolean ready() {
        try {
            File root = modelDirectory();
            JSONObject sizes = new JSONObject(new String(Files.readAllBytes(new File(root, "sizes.json").toPath()),
                StandardCharsets.UTF_8));
            for (String name : NativeReconstruction.ASSETS) {
                File asset = new File(root, name);
                if (!asset.isFile() || asset.length() != sizes.getLong(name) || asset.length() == 0) return false;
            }
            File manifest = new File(root, EmbeddedModelFormat.MANIFEST);
            if (manifest.isFile() != sizes.has(EmbeddedModelFormat.MANIFEST)
                || (manifest.isFile() && manifest.length() != sizes.getLong(EmbeddedModelFormat.MANIFEST))) return false;
            EmbeddedModelFormat.load(root);
            return true;
        } catch (Exception error) {
            return false;
        }
    }

    void importBundle(ContentResolver resolver, Uri source) throws IOException {
        File staged = new File(files, "models-" + UUID.randomUUID());
        if (!staged.mkdir()) throw new IOException("Could not create the model directory.");
        Set<String> entries = new HashSet<>(Arrays.asList(NativeReconstruction.ASSETS));
        boolean hasManifest = false;
        long remaining = 3L * 1024 * 1024 * 1024;
        try (ZipInputStream zip = new ZipInputStream(requireInput(resolver.openInputStream(source)))) {
            for (ZipEntry entry; (entry = zip.getNextEntry()) != null;) {
                if (EmbeddedModelFormat.MANIFEST.equals(entry.getName()) && !hasManifest && !entry.isDirectory()) {
                    hasManifest = true;
                } else if (!entries.remove(entry.getName()) || entry.isDirectory()) {
                    throw new IOException("Invalid model bundle.");
                }
                File path = new File(staged, entry.getName());
                try (OutputStream output = new FileOutputStream(path)) {
                    remaining -= copy(zip, output, hasManifest && EmbeddedModelFormat.MANIFEST.equals(entry.getName())
                        ? Math.min(4096, remaining) : remaining);
                }
                if (path.length() == 0) throw new IOException("The model bundle contains an empty asset.");
            }
            if (!entries.isEmpty()) throw new IOException("The model bundle is incomplete.");
            EmbeddedModelFormat.load(staged);
            JSONObject sizes = new JSONObject();
            try {
                for (String name : NativeReconstruction.ASSETS) sizes.put(name, new File(staged, name).length());
                if (hasManifest) sizes.put(EmbeddedModelFormat.MANIFEST, new File(staged, EmbeddedModelFormat.MANIFEST).length());
            } catch (org.json.JSONException exception) {
                throw new IOException("Could not register the imported models.", exception);
            }
            Files.write(new File(staged, "sizes.json").toPath(), sizes.toString().getBytes(StandardCharsets.UTF_8));
            synchronized (NativeJobs.class) {
                if (active != null) throw new IOException("A reconstruction is already in progress.");
                File root = modelDirectory();
                File prior = new File(files, "models-prior");
                discard(prior);
                if (root.exists() && !root.renameTo(prior)) throw new IOException("Could not update the models.");
                if (!staged.renameTo(root)) {
                    prior.renameTo(root);
                    throw new IOException("Could not activate the imported models.");
                }
                discard(prior);
            }
        } finally {
            discard(staged);
        }
    }

    String submit(ContentResolver resolver, Uri video, String objectRegion) throws Exception {
        String id = UUID.randomUUID().toString().replace("-", "");
        synchronized (NativeJobs.class) {
            if (active != null) throw new IOException("A reconstruction is already in progress.");
            if (!ready()) throw new IOException("Import the model bundle first.");
            active = id;
        }
        File folder = folder(id);
        try {
            Files.createDirectories(folder.toPath());
            File source = new File(folder, "video");
            try (InputStream input = requireInput(resolver.openInputStream(video));
                 OutputStream output = new FileOutputStream(source)) {
                copy(input, output, 1024L * 1024 * 1024);
            }
            write(folder, new JSONObject().put("state", "running").put("phase", "preparing"));
            PROCESSING.execute(() -> run(id, folder, source, objectRegion));
        } catch (Exception exception) {
            release();
            discard(folder);
            throw exception;
        }
        return id;
    }

    private void run(String id, File folder, File source, String objectRegion) {
        long started = System.nanoTime();
        try {
            NativeReconstruction.run(modelDirectory(), source, folder, objectRegion, (done, count) -> {
                JSONObject status = new JSONObject().put("id", id).put("state", "running")
                    .put("phase", done == count ? "exporting" : "reconstructing")
                    .put("frames_processed", done).put("frames_total", count)
                    .put("progress_percent", Math.min(99, 100 * done / count));
                if (done > 0 && done < count) {
                    status.put("eta_seconds", Math.round((System.nanoTime() - started) * (count - done) / (done * 1e9)));
                }
                write(folder, status);
            });
            write(folder, new JSONObject().put("id", id).put("state", "complete").put("progress_percent", 100)
                .put("mesh_available", new File(folder, "mesh.ply").isFile()));
        } catch (Exception | LinkageError error) {
            android.util.Log.w("LingBot", "Built-in reconstruction", error);
            try {
                write(folder, new JSONObject().put("state", "failed").put("error",
                    error instanceof IOException ? error.getMessage() : "The built-in Vulkan engine is unavailable."));
            } catch (Exception report) {
                android.util.Log.w("LingBot", "Reconstruction status", report);
            }
        } finally {
            source.delete();
            new File(folder, "vertices.tmp").delete();
            release();
        }
    }

    JSONObject status(String id) throws Exception {
        File path = new File(folder(id), "status.json");
        if (!path.isFile()) throw new EngineClient.HttpError(404);
        JSONObject status = new JSONObject(new String(Files.readAllBytes(path.toPath()), StandardCharsets.UTF_8));
        synchronized (NativeJobs.class) {
            if ("running".equals(status.optString("state")) && !id.equals(active)) status.put("state", "failed");
        }
        return status;
    }

    void result(String id, boolean mesh, OutputStream output) throws IOException {
        File path = new File(folder(id), mesh ? "mesh.ply" : "scene.ply");
        if (!path.isFile()) throw new EngineClient.HttpError(404);
        Files.copy(path.toPath(), output);
    }

    private File folder(String id) {
        if (!id.matches("[0-9a-f]{32}")) throw new IllegalArgumentException("Invalid job");
        return new File(files, "jobs/" + id);
    }

    private File modelDirectory() {
        return new File(files, "models");
    }

    private static void write(File root, JSONObject status) throws IOException {
        File temporary = new File(root, "status.tmp");
        Files.write(temporary.toPath(), status.toString().getBytes(StandardCharsets.UTF_8));
        Files.move(temporary.toPath(), new File(root, "status.json").toPath(), StandardCopyOption.REPLACE_EXISTING);
    }

    private static InputStream requireInput(InputStream input) throws IOException {
        if (input == null) throw new IOException("Could not read the file.");
        return input;
    }

    private static long copy(InputStream input, OutputStream output, long limit) throws IOException {
        byte[] chunk = new byte[65536];
        long copied = 0;
        for (int count; (count = input.read(chunk)) != -1;) {
            copied += count;
            if (copied > limit) throw new IOException("The file exceeds the supported size.");
            output.write(chunk, 0, count);
        }
        return copied;
    }

    private static synchronized void release() {
        active = null;
    }

    private static void discard(File folder) {
        File[] children = folder.listFiles();
        if (children != null) for (File child : children) child.delete();
        folder.delete();
    }
}
