package it.lingbot.map;

import android.app.Activity;
import android.content.Intent;
import android.graphics.Color;
import android.opengl.GLES20;
import android.opengl.GLSurfaceView;
import android.opengl.Matrix;
import android.os.Build;
import android.os.Bundle;
import android.view.Gravity;
import android.view.MotionEvent;
import android.view.ScaleGestureDetector;
import android.view.WindowInsets;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.PopupMenu;
import android.widget.TextView;
import java.io.File;
import java.io.IOException;
import java.nio.FloatBuffer;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import javax.microedition.khronos.egl.EGLConfig;
import javax.microedition.khronos.opengles.GL10;

public final class ViewerActivity extends Activity {
    private static final int BACKGROUND = Color.rgb(17, 24, 26);
    private static final int TEXT = Color.rgb(235, 242, 240);
    private final ExecutorService worker = Executors.newSingleThreadExecutor();
    private GLSurfaceView surface;
    private boolean visible;
    private float lastX;
    private float lastY;

    @Override public void onCreate(Bundle state) {
        super.onCreate(state);
        getWindow().setStatusBarColor(BACKGROUND);
        getWindow().setNavigationBarColor(BACKGROUND);
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(BACKGROUND);
        if (Build.VERSION.SDK_INT >= 35) {
            root.setOnApplyWindowInsetsListener((view, insets) -> {
                android.graphics.Insets bars = insets.getInsets(
                    WindowInsets.Type.systemBars() | WindowInsets.Type.displayCutout());
                root.setPadding(bars.left, bars.top, bars.right, bars.bottom);
                return insets;
            });
        }
        LinearLayout bar = new LinearLayout(this);
        bar.setGravity(Gravity.CENTER_VERTICAL);
        Button back = new Button(this);
        back.setText("‹");
        back.setTextColor(TEXT);
        back.setTextSize(28);
        back.setContentDescription("Back");
        back.setBackgroundColor(BACKGROUND);
        back.setOnClickListener(view -> finish());
        bar.addView(back, new LinearLayout.LayoutParams(dp(54), dp(54)));
        TextView title = new TextView(this);
        title.setText("Reconstruction");
        title.setTextColor(TEXT);
        title.setTextSize(17);
        bar.addView(title, new LinearLayout.LayoutParams(0, -2, 1));
        Button mode = new Button(this);
        mode.setTextColor(TEXT);
        mode.setAllCaps(false);
        mode.setBackgroundColor(BACKGROUND);
        mode.setVisibility(android.view.View.GONE);
        bar.addView(mode, new LinearLayout.LayoutParams(-2, dp(54)));
        root.addView(bar);
        TextView status = new TextView(this);
        status.setTextColor(TEXT);
        status.setGravity(Gravity.CENTER);
        status.setText("Opening result…");
        LinearLayout.LayoutParams area = new LinearLayout.LayoutParams(-1, 0, 1);
        root.addView(status, area);
        setContentView(root);

        String id = getIntent().getStringExtra("job");
        if (id == null || !id.matches("[A-Za-z0-9_-]{1,96}")) {
            status.setText("Result unavailable.");
            return;
        }
        Button options = new Button(this);
        options.setText("⋮");
        options.setTextColor(TEXT);
        options.setTextSize(24);
        options.setContentDescription("Result options");
        options.setBackgroundColor(BACKGROUND);
        options.setOnClickListener(anchor -> {
            PopupMenu menu = new PopupMenu(this, anchor);
            menu.getMenu().add("Remove result");
            menu.setOnMenuItemClickListener(item -> {
                MainActivity.confirmResultRemoval(this, () -> {
                    setResult(RESULT_OK, new Intent().putExtra("job", id));
                    finish();
                });
                return true;
            });
            menu.show();
        });
        bar.addView(options, new LinearLayout.LayoutParams(dp(48), dp(54)));
        worker.execute(() -> {
            try {
                PointCloud points = PointCloud.read(new File(getCacheDir(), "scene-" + id + ".ply"));
                SurfaceMesh mesh = readMesh(id);
                runOnUiThread(() -> {
                    if (isFinishing() || isDestroyed()) return;
                    root.removeView(status);
                    title.setText(mesh == null ? "Point cloud" : "Mesh");
                    root.addView(createSurface(points, mesh, title, mode), area);
                    if (!visible) surface.onPause();
                });
            } catch (IOException error) {
                runOnUiThread(() -> status.setText("Could not display the result."));
            }
        });
    }

    @Override protected void onResume() {
        super.onResume();
        visible = true;
        if (surface != null) surface.onResume();
    }

    @Override protected void onPause() {
        visible = false;
        if (surface != null) surface.onPause();
        super.onPause();
    }

    @Override protected void onDestroy() {
        worker.shutdown();
        super.onDestroy();
    }

    private int dp(int size) {
        return Math.round(size * getResources().getDisplayMetrics().density);
    }

    private SurfaceMesh readMesh(String id) {
        File file = new File(getCacheDir(), "mesh-" + id + ".ply");
        if (!file.isFile()) return null;
        try {
            return SurfaceMesh.read(file);
        } catch (IOException error) {
            android.util.Log.w("LingBot", "Invalid mesh", error);
            return null;
        }
    }

    private GLSurfaceView createSurface(PointCloud points, SurfaceMesh mesh, TextView title, Button mode) {
        surface = new GLSurfaceView(this);
        surface.setContentDescription("3D model. Drag to rotate and pinch to zoom.");
        surface.setEGLContextClientVersion(2);
        CloudRenderer renderer = new CloudRenderer(points, mesh, dp(2));
        surface.setRenderer(renderer);
        surface.setRenderMode(GLSurfaceView.RENDERMODE_WHEN_DIRTY);
        if (mesh != null) {
            mode.setVisibility(android.view.View.VISIBLE);
            mode.setText("Points");
            mode.setOnClickListener(view -> {
                boolean showMesh = "Mesh".contentEquals(mode.getText());
                title.setText(showMesh ? "Mesh" : "Point cloud");
                mode.setText(showMesh ? "Points" : "Mesh");
                surface.queueEvent(() -> renderer.showMesh = showMesh);
                surface.requestRender();
            });
        }
        ScaleGestureDetector pinch = new ScaleGestureDetector(this, new ScaleGestureDetector.SimpleOnScaleGestureListener() {
            @Override public boolean onScale(ScaleGestureDetector detector) {
                float factor = detector.getScaleFactor();
                surface.queueEvent(() -> renderer.zoom(factor));
                surface.requestRender();
                return true;
            }
        });
        surface.setOnTouchListener((view, event) -> {
            pinch.onTouchEvent(event);
            int action = event.getActionMasked();
            float x = event.getX(), y = event.getY();
            if (action == MotionEvent.ACTION_MOVE && event.getPointerCount() == 1 && !pinch.isInProgress()) {
                float dx = (x - lastX) / dp(1), dy = (y - lastY) / dp(1);
                surface.queueEvent(() -> renderer.orbit(dx, dy));
                surface.requestRender();
            }
            if (action == MotionEvent.ACTION_POINTER_UP && event.getActionIndex() == 0) {
                x = event.getX(1);
                y = event.getY(1);
            }
            lastX = x;
            lastY = y;
            if (action == MotionEvent.ACTION_UP) view.performClick();
            return true;
        });
        return surface;
    }

    private static final class CloudRenderer implements GLSurfaceView.Renderer {
        private final PointCloud points;
        private final SurfaceMesh mesh;
        private final float pointSize;
        private final float[] projection = new float[16];
        private final float[] modelView = new float[16];
        private final float[] projectionModelView = new float[16];
        private int program;
        private final int[] buffers = new int[2];
        private boolean showMesh;
        private float yaw;
        private float pitch;
        private float distance = 3.8f;

        CloudRenderer(PointCloud points, SurfaceMesh mesh, float pointSize) {
            this.points = points;
            this.mesh = mesh;
            showMesh = mesh != null;
            this.pointSize = pointSize;
        }

        void orbit(float dx, float dy) {
            yaw = (yaw + dx * .45f) % 360f;
            pitch = Math.max(-89f, Math.min(89f, pitch + dy * .45f));
        }

        void zoom(float factor) {
            distance = Math.max(.25f, Math.min(16f, distance / factor));
        }

        @Override public void onSurfaceCreated(GL10 unused, EGLConfig config) {
            GLES20.glClearColor(17 / 255f, 24 / 255f, 26 / 255f, 1f);
            GLES20.glEnable(GLES20.GL_DEPTH_TEST);
            int vertex = shader(GLES20.GL_VERTEX_SHADER,
                "attribute vec3 p; attribute vec3 c; attribute vec3 n; uniform mat4 m; uniform mat4 model;"
                + "uniform float s; varying mediump vec3 v; varying mediump vec3 normal;"
                + "void main() { gl_Position=m*vec4(p,1.0); gl_PointSize=s; v=c; normal=(model*vec4(n,0.0)).xyz; }");
            int fragment = shader(GLES20.GL_FRAGMENT_SHADER,
                "precision mediump float; varying mediump vec3 v; varying mediump vec3 normal; uniform float solid;"
                + "void main() { if (solid>0.5) {"
                + "float light=0.46+0.54*abs(dot(normalize(normal),normalize(vec3(-0.4,0.75,0.65))));"
                + "gl_FragColor=vec4(v*light,1.0); } else { vec2 d=gl_PointCoord-vec2(0.5);"
                + "if(dot(d,d)>0.25) discard; gl_FragColor=vec4(v,1.0); } }");
            program = GLES20.glCreateProgram();
            GLES20.glAttachShader(program, vertex);
            GLES20.glAttachShader(program, fragment);
            GLES20.glLinkProgram(program);
            GLES20.glDeleteShader(vertex);
            GLES20.glDeleteShader(fragment);
            GLES20.glGenBuffers(mesh == null ? 1 : 2, buffers, 0);
            upload(buffers[0], points.vertices, points.count * 24);
            if (mesh != null) upload(buffers[1], mesh.vertices, mesh.count * 36);
        }

        private static void upload(int buffer, FloatBuffer vertices, int bytes) {
            GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, buffer);
            GLES20.glBufferData(GLES20.GL_ARRAY_BUFFER, bytes, vertices, GLES20.GL_STATIC_DRAW);
        }

        @Override public void onSurfaceChanged(GL10 unused, int width, int height) {
            GLES20.glViewport(0, 0, width, height);
            float aspect = (float) width / Math.max(1, height);
            float vertical = (float) Math.toDegrees(2 * Math.atan(0.4142 / Math.min(1, aspect)));
            Matrix.perspectiveM(projection, 0, vertical, aspect, .08f, 40f);
        }

        @Override public void onDrawFrame(GL10 unused) {
            GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT | GLES20.GL_DEPTH_BUFFER_BIT);
            Matrix.setIdentityM(modelView, 0);
            Matrix.translateM(modelView, 0, 0, 0, -distance);
            Matrix.rotateM(modelView, 0, pitch, 1, 0, 0);
            Matrix.rotateM(modelView, 0, yaw, 0, 1, 0);
            Matrix.multiplyMM(projectionModelView, 0, projection, 0, modelView, 0);
            GLES20.glUseProgram(program);
            GLES20.glUniformMatrix4fv(GLES20.glGetUniformLocation(program, "m"), 1, false, projectionModelView, 0);
            GLES20.glUniformMatrix4fv(GLES20.glGetUniformLocation(program, "model"), 1, false, modelView, 0);
            GLES20.glUniform1f(GLES20.glGetUniformLocation(program, "s"), pointSize);
            GLES20.glUniform1f(GLES20.glGetUniformLocation(program, "solid"), showMesh ? 1 : 0);
            GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, buffers[showMesh ? 1 : 0]);
            int position = GLES20.glGetAttribLocation(program, "p");
            int color = GLES20.glGetAttribLocation(program, "c");
            int normal = GLES20.glGetAttribLocation(program, "n");
            GLES20.glEnableVertexAttribArray(position);
            GLES20.glEnableVertexAttribArray(color);
            int stride = showMesh ? 36 : 24;
            GLES20.glVertexAttribPointer(position, 3, GLES20.GL_FLOAT, false, stride, 0);
            GLES20.glVertexAttribPointer(color, 3, GLES20.GL_FLOAT, false, stride, 12);
            if (showMesh) {
                GLES20.glEnableVertexAttribArray(normal);
                GLES20.glVertexAttribPointer(normal, 3, GLES20.GL_FLOAT, false, stride, 24);
            } else {
                GLES20.glDisableVertexAttribArray(normal);
                GLES20.glVertexAttrib3f(normal, 0, 0, 1);
            }
            GLES20.glDrawArrays(showMesh ? GLES20.GL_TRIANGLES : GLES20.GL_POINTS, 0,
                showMesh ? mesh.count : points.count);
        }

        private static int shader(int type, String source) {
            int shader = GLES20.glCreateShader(type);
            GLES20.glShaderSource(shader, source);
            GLES20.glCompileShader(shader);
            return shader;
        }
    }
}
