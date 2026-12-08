package it.lingbot.map;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.ActivityNotFoundException;
import android.content.Intent;
import android.content.SharedPreferences;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.provider.MediaStore;
import android.provider.OpenableColumns;
import android.text.InputType;
import android.text.TextUtils;
import android.view.Gravity;
import android.view.View;
import android.widget.Button;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.PopupMenu;
import android.widget.ProgressBar;
import android.widget.ScrollView;
import android.widget.TextView;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.nio.file.Files;
import java.nio.file.StandardCopyOption;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import org.json.JSONObject;

public final class MainActivity extends Activity {
    private static final int CAPTURE = 1;
    private static final int PICK = 2;
    private static final int SAVE = 3;
    private static final int MODELS = 4;
    private static final int VIEW_RESULT = 5;
    private static final int BACKGROUND = Color.rgb(17, 24, 26);
    private static final int TEXT = Color.rgb(235, 242, 240);
    private static final int MUTED = Color.rgb(169, 190, 185);
    private static final int ACCENT = Color.rgb(159, 232, 199);
    private final ExecutorService worker = Executors.newSingleThreadExecutor();
    private final Handler timer = new Handler(Looper.getMainLooper());
    private final Runnable poll = this::pollJob;
    private SharedPreferences settings;
    private NativeJobs nativeJobs;
    private KaggleJobs kaggleJobs;
    private boolean visible;
    private boolean busy;
    private boolean checking;
    private boolean complete;
    private boolean saveMesh;
    private int percent = -1;
    private Uri video;
    private String videoName;
    private String message = "";
    private Button record;
    private Button gallery;
    private Button options;
    private Button run;
    private Button save;
    private Button remove;
    private TextView mode;
    private TextView selected;
    private TextView status;
    private ProgressBar progress;

    @Override public void onCreate(Bundle state) {
        super.onCreate(state);
        settings = getSharedPreferences("lingbot", MODE_PRIVATE);
        nativeJobs = new NativeJobs(this);
        kaggleJobs = new KaggleJobs(this, settings);
        complete = hasJob() && settings.getBoolean("job_complete", false);
        if (complete) message = "Reconstruction complete.";
        if (state != null) {
            saveMesh = state.getBoolean("save_mesh");
            video = state.getParcelable("video");
            videoName = state.getString("video_name");
        }
        getWindow().setStatusBarColor(BACKGROUND);
        getWindow().setNavigationBarColor(BACKGROUND);
        getWindow().getDecorView().setSystemUiVisibility(0);
        ScrollView scroll = new ScrollView(this);
        scroll.setFillViewport(true);
        scroll.setBackgroundColor(BACKGROUND);
        LinearLayout page = column();
        page.setPadding(dp(24), dp(12), dp(24), dp(24));
        if (Build.VERSION.SDK_INT >= 35) {
            page.setOnApplyWindowInsetsListener((view, insets) -> {
                android.graphics.Insets bars = insets.getInsets(
                    android.view.WindowInsets.Type.systemBars() | android.view.WindowInsets.Type.displayCutout());
                view.setPadding(dp(24) + bars.left, dp(12) + bars.top, dp(24) + bars.right, dp(24) + bars.bottom);
                return insets;
            });
        }
        scroll.addView(page);
        setContentView(scroll);

        LinearLayout header = new LinearLayout(this);
        header.setGravity(Gravity.CENTER_VERTICAL);
        TextView title = label(getApplicationInfo().loadLabel(getPackageManager()).toString(), 19, TEXT);
        title.setTypeface(Typeface.DEFAULT, Typeface.BOLD);
        header.addView(title, new LinearLayout.LayoutParams(0, dp(52), 1));
        title.setGravity(Gravity.CENTER_VERTICAL);
        options = button("⋮", TEXT, BACKGROUND);
        options.setTextSize(25);
        options.setContentDescription("Options");
        options.setOnClickListener(this::showOptions);
        header.addView(options, new LinearLayout.LayoutParams(dp(48), dp(48)));
        page.addView(header);

        LinearLayout content = column();
        content.setGravity(Gravity.CENTER_VERTICAL);
        page.addView(content, new LinearLayout.LayoutParams(-1, -2, 1));
        record = action(content, "Record video", BACKGROUND, ACCENT, 0,
            () -> launch(new Intent(MediaStore.ACTION_VIDEO_CAPTURE), CAPTURE));
        gallery = action(content, "Import from gallery", TEXT, Color.rgb(34, 47, 49), 10, this::pickVideo);
        selected = label("", 17, TEXT);
        selected.setSingleLine(true);
        selected.setEllipsize(TextUtils.TruncateAt.MIDDLE);
        add(content, selected, -2, 28);
        run = action(content, "Reconstruct", BACKGROUND, ACCENT, 12, this::runAction);
        save = action(content, "Save PLY file", TEXT, Color.rgb(34, 47, 49), 10, this::chooseDestination);
        remove = action(content, "Remove result", Color.rgb(238, 173, 168), BACKGROUND, 4,
            () -> confirmResultRemoval(this, this::clearResult));
        progress = new ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal);
        progress.setIndeterminate(true);
        progress.setIndeterminateTintList(android.content.res.ColorStateList.valueOf(ACCENT));
        progress.setProgressTintList(android.content.res.ColorStateList.valueOf(ACCENT));
        progress.setMax(100);
        add(content, progress, dp(5), 14);
        status = label("", 14, MUTED);
        status.setAccessibilityLiveRegion(View.ACCESSIBILITY_LIVE_REGION_POLITE);
        add(content, status, -2, 10);
        mode = label("", 13, MUTED);
        add(page, mode, -2, 14);
        render();
    }

    @Override protected void onSaveInstanceState(Bundle state) {
        state.putBoolean("save_mesh", saveMesh);
        state.putParcelable("video", video);
        state.putString("video_name", videoName);
        super.onSaveInstanceState(state);
    }

    @Override protected void onResume() {
        super.onResume();
        visible = true;
        if (hasJob()) pollJob();
    }

    @Override protected void onPause() {
        visible = false;
        timer.removeCallbacks(poll);
        super.onPause();
    }

    @Override protected void onDestroy() {
        timer.removeCallbacks(poll);
        worker.shutdown();
        super.onDestroy();
    }

    private LinearLayout column() {
        LinearLayout layout = new LinearLayout(this);
        layout.setOrientation(LinearLayout.VERTICAL);
        return layout;
    }

    private int dp(int size) {
        return Math.round(size * getResources().getDisplayMetrics().density);
    }

    private TextView label(String text, int size, int color) {
        TextView label = new TextView(this);
        label.setText(text);
        label.setTextSize(size);
        label.setTextColor(color);
        return label;
    }

    private Button button(String text, int color, int fill) {
        Button button = new Button(this);
        button.setText(text);
        button.setAllCaps(false);
        button.setTextSize(16);
        button.setTextColor(color);
        button.setStateListAnimator(null);
        GradientDrawable shape = new GradientDrawable();
        shape.setColor(fill);
        shape.setCornerRadius(dp(14));
        button.setBackground(new android.graphics.drawable.RippleDrawable(
            android.content.res.ColorStateList.valueOf(0x282f6b55), shape, null));
        return button;
    }

    private Button action(LinearLayout parent, String text, int color, int fill, int gap, Runnable handler) {
        Button button = button(text, color, fill);
        button.setOnClickListener(view -> handler.run());
        add(parent, button, dp(54), gap);
        return button;
    }

    private void add(LinearLayout parent, View view, int height, int gap) {
        LinearLayout.LayoutParams params = new LinearLayout.LayoutParams(-1, height);
        params.topMargin = dp(gap);
        parent.addView(view, params);
    }

    private void render() {
        boolean working = busy || (hasJob() && !complete);
        record.setEnabled(!working);
        gallery.setEnabled(!working);
        options.setEnabled(!working);
        record.setAlpha(working ? .45f : 1f);
        gallery.setAlpha(working ? .45f : 1f);
        mode.setText((objectMode() ? "Object" : "Scene")
            + (kaggleMode() ? " · Kaggle" : cloud() ? " · Cloud" : nativeMode() ? " · Built-in" : " · Termux"));
        selected.setText(videoName);
        selected.setVisibility(videoName != null ? View.VISIBLE : View.GONE);
        run.setText(complete ? "Open 3D result" : cloud() ? "Upload and reconstruct" : "Reconstruct");
        run.setVisibility(!working && (video != null || complete) ? View.VISIBLE : View.GONE);
        save.setVisibility(!working && complete ? View.VISIBLE : View.GONE);
        remove.setVisibility(!working && complete ? View.VISIBLE : View.GONE);
        progress.setVisibility(working ? View.VISIBLE : View.GONE);
        progress.setIndeterminate(percent < 0);
        if (percent >= 0) progress.setProgress(percent, true);
        status.setText(message);
        status.setVisibility(message.isEmpty() ? View.GONE : View.VISIBLE);
    }

    private boolean cloud() {
        return settings.getBoolean("cloud", false);
    }

    private boolean objectMode() {
        return settings.getBoolean("object_mode", false);
    }

    private boolean nativeMode() {
        return !cloud() && settings.getBoolean("native_mode", settings.getString("local_token", "").isEmpty());
    }

    private boolean kaggleMode() {
        return cloud() && settings.getBoolean("kaggle_mode", false);
    }

    private String job() {
        return settings.getString("job", "");
    }

    private boolean hasJob() {
        return !job().isEmpty();
    }

    private void showOptions(View anchor) {
        PopupMenu menu = new PopupMenu(this, anchor);
        menu.getMenu().add(1, 6, 0, "Built-in local");
        menu.getMenu().add(1, 1, 1, "Local (Termux)");
        menu.getMenu().add(1, 2, 2, "Cloud HTTPS");
        menu.getMenu().add(1, 7, 3, "Kaggle Direct");
        menu.getMenu().add(0, 3, 4, "Configure engine");
        menu.getMenu().add(2, 4, 5, "Scene");
        menu.getMenu().add(2, 5, 6, "Object");
        menu.getMenu().setGroupCheckable(1, true, true);
        menu.getMenu().setGroupCheckable(2, true, true);
        menu.getMenu().findItem(kaggleMode() ? 7 : cloud() ? 2 : nativeMode() ? 6 : 1).setChecked(true);
        menu.getMenu().findItem(objectMode() ? 5 : 4).setChecked(true);
        menu.setOnMenuItemClickListener(item -> {
            int choice = item.getItemId();
            if (choice == 3) {
                if (kaggleMode()) configureKaggle();
                else if (nativeMode()) pickModels();
                else configure(cloud());
            } else if (choice == 4 || choice == 5) {
                settings.edit().putBoolean("object_mode", choice == 5).apply();
                render();
            } else {
                settings.edit().putBoolean("cloud", choice == 2 || choice == 7)
                    .putBoolean("native_mode", choice == 6).putBoolean("kaggle_mode", choice == 7).apply();
                if (choice == 2 && settings.getString("cloud_url", "").isEmpty()) configure(true);
                if (choice == 6 && !nativeJobs.ready()) pickModels();
                if (choice == 7 && !kaggleJobs.configured()) configureKaggle();
                render();
            }
            return true;
        });
        menu.show();
    }

    private void configureKaggle() {
        LinearLayout inputs = column();
        inputs.setPadding(dp(24), dp(8), dp(24), 0);
        EditText account = new EditText(this);
        account.setSingleLine(true);
        account.setHint("Kaggle username");
        account.setText(settings.getString("kaggle_owner", ""));
        inputs.addView(account);
        EditText token = new EditText(this);
        token.setSingleLine(true);
        token.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_PASSWORD);
        token.setHint("Personal API token");
        inputs.addView(token);
        AlertDialog dialog = new AlertDialog.Builder(this).setTitle("Kaggle Direct").setView(inputs)
            .setNegativeButton("Cancel", null).setPositiveButton("Save", null).create();
        dialog.setOnShowListener(ignored -> dialog.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener(button -> {
            String owner = account.getText().toString().trim().toLowerCase(Locale.ROOT);
            String value = token.getText().toString().trim();
            if (!KaggleJobs.validOwner(owner)) {
                account.setError("Enter your Kaggle username");
                return;
            }
            if (value.length() < 12 || !value.matches("[A-Za-z0-9._~-]+")) {
                token.setError("Enter your personal API token");
                return;
            }
            try {
                KaggleCredential.save(settings, owner, value);
                dialog.dismiss();
            } catch (Exception exception) {
                token.setError("Could not save the token");
            }
        }));
        dialog.show();
    }

    private void configure(boolean remote) {
        LinearLayout inputs = column();
        inputs.setPadding(dp(24), dp(8), dp(24), 0);
        EditText url = new EditText(this);
        if (remote) {
            url.setSingleLine(true);
            url.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_URI);
            url.setHint("Engine HTTPS URL");
            url.setText(settings.getString("cloud_url", ""));
            inputs.addView(url);
        }
        String key = remote ? "cloud_token" : "local_token";
        EditText token = new EditText(this);
        token.setSingleLine(true);
        token.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_PASSWORD);
        token.setHint(remote ? "Engine token" : "Code shown in Termux");
        token.setText(settings.getString(key, ""));
        inputs.addView(token);
        AlertDialog dialog = new AlertDialog.Builder(this).setTitle(remote ? "Cloud engine" : "Local engine")
            .setView(inputs).setNegativeButton("Cancel", null).setPositiveButton("Save", null).create();
        dialog.setOnShowListener(ignored -> dialog.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener(button -> {
            String address = url.getText().toString().trim();
            if (remote && !EngineClient.validCloud(address)) {
                url.setError("Enter a valid HTTPS URL");
                return;
            }
            SharedPreferences.Editor change = settings.edit().putString(key, token.getText().toString().trim());
            if (remote) change.putString("cloud_url", address);
            change.apply();
            dialog.dismiss();
        }));
        dialog.show();
    }

    private void pickVideo() {
        if (Build.VERSION.SDK_INT >= 33) {
            try {
                startActivityForResult(new Intent(MediaStore.ACTION_PICK_IMAGES).setType("video/*"), PICK);
                return;
            } catch (ActivityNotFoundException ignored) {
                // Older gallery implementations expose videos through the document picker.
            }
        }
        launch(new Intent(Intent.ACTION_OPEN_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE).setType("video/*"), PICK);
    }

    private void launch(Intent intent, int request) {
        try {
            startActivityForResult(intent, request);
        } catch (ActivityNotFoundException exception) {
            message = "No app can handle this action.";
            render();
        }
    }

    private void pickModels() {
        launch(new Intent(Intent.ACTION_OPEN_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE)
            .setType("application/zip"), MODELS);
    }

    @Override protected void onActivityResult(int request, int result, Intent data) {
        super.onActivityResult(request, result, data);
        if (request == VIEW_RESULT) {
            if (result == RESULT_OK && data != null && complete && job().equals(data.getStringExtra("job"))) {
                clearResult();
            }
            return;
        }
        if (result != RESULT_OK || data == null || data.getData() == null) return;
        Uri uri = data.getData();
        if (request == SAVE) {
            saveResult(uri);
            return;
        }
        if (request == MODELS) {
            busy = true;
            message = "Importing models…";
            render();
            worker.execute(() -> {
                try {
                    nativeJobs.importBundle(getContentResolver(), uri);
                    runOnUiThread(() -> {
                        if (isDestroyed()) return;
                        busy = false;
                        message = "Local models ready.";
                        render();
                    });
                } catch (IOException error) {
                    showError(error.getMessage(), error);
                }
            });
            return;
        }
        video = uri;
        videoName = "Selected video";
        try (android.database.Cursor details = getContentResolver().query(
            uri, new String[]{OpenableColumns.DISPLAY_NAME}, null, null, null)) {
            if (details != null && details.moveToFirst() && !details.isNull(0)) videoName = details.getString(0);
        } catch (RuntimeException ignored) {
            // Some camera providers only grant access to the video stream.
        }
        try {
            getContentResolver().takePersistableUriPermission(uri, Intent.FLAG_GRANT_READ_URI_PERMISSION);
        } catch (SecurityException ignored) {
            // Camera apps may only grant access for this activity instance.
        }
        resetResult();
        message = "";
        render();
    }

    static void confirmResultRemoval(Activity activity, Runnable onConfirmed) {
        new AlertDialog.Builder(activity).setTitle("Remove this result?")
            .setMessage("This removes the active mesh and point cloud from the app. Exported PLY files remain available.")
            .setNegativeButton("Cancel", null).setPositiveButton("Remove", (dialog, button) -> onConfirmed.run())
            .show();
    }

    private void clearResult() {
        resetResult();
        message = "Result removed.";
        render();
    }

    private void resetResult() {
        timer.removeCallbacks(poll);
        String id = job();
        if (!id.isEmpty()) {
            resultFile(id, false).delete();
            resultFile(id, true).delete();
        }
        settings.edit().remove("job").remove("job_url").remove("job_cloud")
            .remove("job_complete").remove("job_mesh").apply();
        complete = false;
        percent = -1;
    }

    private void runAction() {
        if (complete) {
            openResult();
            return;
        }
        boolean remote = cloud();
        String address = kaggleMode() ? EngineClient.KAGGLE : remote ? settings.getString("cloud_url", "")
            : nativeMode() ? EngineClient.NATIVE : EngineClient.LOCAL;
        String token = settings.getString(remote ? "cloud_token" : "local_token", "");
        if (nativeMode() && !nativeJobs.ready()) {
            pickModels();
            return;
        }
        if (kaggleMode() && !kaggleJobs.configured()) {
            configureKaggle();
            return;
        }
        if ((!kaggleMode() && remote && !EngineClient.validCloud(address)) || (!remote && !nativeMode() && token.isEmpty())) {
            configure(remote);
            return;
        }
        if (objectMode()) {
            selectObject(video, address, token, remote);
        } else {
            submit(video, address, token, remote, null);
        }
    }

    private void selectObject(Uri source, String address, String token, boolean remote) {
        busy = true;
        message = "Opening the first frame…";
        render();
        worker.execute(() -> {
            try (android.media.MediaMetadataRetriever retriever = new android.media.MediaMetadataRetriever()) {
                retriever.setDataSource(this, source);
                android.graphics.Bitmap first = retriever.getScaledFrameAtTime(
                    0, android.media.MediaMetadataRetriever.OPTION_CLOSEST, 540, 540);
                if (first == null) throw new IOException("First frame unavailable");
                runOnUiThread(() -> {
                    if (isDestroyed() || isFinishing()) return;
                    busy = false;
                    message = "";
                    render();
                    ObjectRegionView region = new ObjectRegionView(this, first);
                    LinearLayout content = column();
                    add(content, region, dp(320), 0);
                    AlertDialog dialog = new AlertDialog.Builder(this).setTitle("Select the object")
                        .setView(content).setNegativeButton("Cancel", null)
                        .setPositiveButton("Reconstruct", null).create();
                    dialog.setOnShowListener(ignored -> dialog.getButton(AlertDialog.BUTTON_POSITIVE)
                        .setOnClickListener(button -> {
                            String selection = region.selection();
                            if (selection == null) {
                                android.widget.Toast.makeText(this, "Drag a box around the object.",
                                    android.widget.Toast.LENGTH_SHORT).show();
                                return;
                            }
                            dialog.dismiss();
                            submit(source, address, token, remote, selection);
                        }));
                    dialog.show();
                });
            } catch (Exception exception) {
                showError("Could not open the first frame.", exception);
            }
        });
    }

    private void submit(Uri source, String address, String token, boolean remote, String objectRegion) {
        busy = true;
        percent = -1;
        message = remote ? "Uploading video…" : "Preparing video…";
        render();
        worker.execute(() -> {
            try {
                String id = new EngineClient(address, token, nativeJobs, kaggleJobs)
                    .submit(getContentResolver(), source, objectRegion);
                settings.edit().putString("job", id).putString("job_url", address).putBoolean("job_complete", false)
                    .remove("job_mesh")
                    .putBoolean("job_cloud", remote).apply();
                runOnUiThread(() -> {
                    if (isDestroyed()) return;
                    busy = false;
                    message = "Loading the model…";
                    render();
                    pollJob();
                });
            } catch (Exception exception) {
                showError(EngineClient.KAGGLE.equals(address) ? "Kaggle upload failed. " + exception.getMessage()
                    : EngineClient.NATIVE.equals(address) ? exception.getMessage()
                    : remote ? "Upload failed." : "The local engine could not be reached. Check Termux.", exception);
            }
        });
    }

    private EngineClient jobClient() {
        boolean remote = settings.getBoolean("job_cloud", false);
        return new EngineClient(settings.getString("job_url", EngineClient.LOCAL),
            settings.getString(remote ? "cloud_token" : "local_token", ""), nativeJobs, kaggleJobs);
    }

    private void pollJob() {
        if (!visible || checking || !hasJob() || complete || isDestroyed()) return;
        checking = true;
        String id = job();
        EngineClient client = jobClient();
        worker.execute(() -> {
            try {
                JSONObject result = client.status(id);
                String state = result.getString("state");
                runOnUiThread(() -> {
                    if (isDestroyed()) return;
                    checking = false;
                    complete = "complete".equals(state);
                    if ("failed".equals(state)) {
                        settings.edit().remove("job").apply();
                        message = result.optString("error", "Reconstruction failed.");
                    } else if (complete) {
                        SharedPreferences.Editor change = settings.edit().putBoolean("job_complete", true);
                        if (result.has("mesh_available")) change.putBoolean("job_mesh", result.optBoolean("mesh_available"));
                        change.apply();
                        percent = -1;
                        message = "Reconstruction complete.";
                    } else {
                        updateProgress(result);
                    }
                    render();
                    if (visible && hasJob() && !complete) timer.postDelayed(poll,
                        EngineClient.KAGGLE.equals(settings.getString("job_url", "")) ? 5000 : 1800);
                });
            } catch (Exception exception) {
                runOnUiThread(() -> {
                    if (isDestroyed()) return;
                    checking = false;
                    if (exception instanceof EngineClient.HttpError) {
                        int code = ((EngineClient.HttpError) exception).status;
                        if (code == 401 || code == 403 || code == 404) {
                            settings.edit().remove("job").apply();
                            percent = -1;
                            message = code == 404 ? "The engine could not find this job." : "Check the engine credentials.";
                            render();
                            return;
                        }
                    }
                    message = "Connection lost. Retrying…";
                    render();
                    if (visible) timer.postDelayed(poll, 4000);
                });
            }
        });
    }

    private void updateProgress(JSONObject result) {
        int updated = result.optInt("progress_percent", -1);
        percent = updated >= 0 ? Math.min(99, updated) : -1;
        if ("preparing".equals(result.optString("phase"))) {
            message = "Loading the model…";
        } else if ("queued".equals(result.optString("phase"))) {
            message = "Waiting for the GPU notebook…";
        } else if ("exporting".equals(result.optString("phase"))) {
            message = "99% · Saving the result…";
        } else if (percent >= 0) {
            long seconds = result.optLong("eta_seconds", -1);
            message = percent + "% · " + (seconds >= 0 ? "About " + duration(seconds) + " remaining"
                : "Estimating time remaining…");
        } else {
            message = "Reconstructing…";
        }
    }

    private static String duration(long seconds) {
        if (seconds >= 3600) return String.format(Locale.ITALY, "%d h %02d min", seconds / 3600, seconds / 60 % 60);
        if (seconds >= 60) return String.format(Locale.ITALY, "%d min %02d s", seconds / 60, seconds % 60);
        return seconds + " s";
    }

    private File resultFile(String id, boolean mesh) {
        return new File(getCacheDir(), (mesh ? "mesh-" : "scene-") + id + ".ply");
    }

    private File cachedResult(String id, EngineClient client, boolean mesh) throws IOException {
        File cached = resultFile(id, mesh);
        if (cached.isFile()) return cached;
        File pending = File.createTempFile("lingbot-", ".ply", getCacheDir());
        try {
            try (FileOutputStream stream = new FileOutputStream(pending)) {
                client.result(id, mesh, stream);
            }
            Files.move(pending.toPath(), cached.toPath(), StandardCopyOption.REPLACE_EXISTING);
        } finally {
            pending.delete();
        }
        return cached;
    }

    private void openResult() {
        String id = job();
        EngineClient client = jobClient();
        busy = true;
        message = "Opening result…";
        render();
        worker.execute(() -> {
            try {
                cachedResult(id, client, false);
                if (settings.getBoolean("job_mesh", true)) {
                    try {
                        cachedResult(id, client, true);
                        settings.edit().putBoolean("job_mesh", true).apply();
                    } catch (EngineClient.HttpError exception) {
                        if (exception.status != 404) throw exception;
                        if (!EngineClient.KAGGLE.equals(settings.getString("job_url", ""))) {
                            settings.edit().putBoolean("job_mesh", false).apply();
                        }
                    }
                }
            } catch (IOException exception) {
                showError("Could not open the result.", exception);
                return;
            }
            runOnUiThread(() -> {
                if (isDestroyed()) return;
                busy = false;
                message = "Reconstruction complete.";
                render();
                if (visible) startActivityForResult(new Intent(this, ViewerActivity.class).putExtra("job", id), VIEW_RESULT);
            });
        });
    }

    private void chooseDestination() {
        if (settings.getBoolean("job_mesh", false) || resultFile(job(), true).isFile()) {
            new AlertDialog.Builder(this).setTitle("Save PLY file")
                .setItems(new String[]{"Mesh", "Point cloud"}, (dialog, selected) -> pickDestination(selected == 0))
                .show();
        } else {
            pickDestination(false);
        }
    }

    private void pickDestination(boolean mesh) {
        saveMesh = mesh;
        launch(new Intent(Intent.ACTION_CREATE_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE)
            .setType("application/octet-stream")
            .putExtra(Intent.EXTRA_TITLE, mesh ? "lingbot-mesh.ply" : "lingbot-scene.ply"), SAVE);
    }

    private void saveResult(Uri destination) {
        String id = job();
        EngineClient client = jobClient();
        boolean mesh = saveMesh;
        busy = true;
        message = "Saving…";
        render();
        worker.execute(() -> {
            try (OutputStream output = getContentResolver().openOutputStream(destination, "wt")) {
                if (output == null) throw new IOException("Could not open the destination file");
                Files.copy(cachedResult(id, client, mesh).toPath(), output);
            } catch (Exception exception) {
                showError("Save failed.", exception);
                return;
            }
            runOnUiThread(() -> {
                if (isDestroyed()) return;
                busy = false;
                message = mesh ? "Mesh saved." : "Point cloud saved.";
                render();
            });
        });
    }

    private void showError(String text, Exception exception) {
        android.util.Log.w("LingBot", exception.getClass().getSimpleName());
        runOnUiThread(() -> {
            if (isDestroyed()) return;
            busy = false;
            message = text;
            render();
        });
    }
}
