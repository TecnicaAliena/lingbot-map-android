package it.lingbot.map;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.RectF;
import android.view.MotionEvent;
import android.view.View;
import java.util.Locale;

final class ObjectRegionView extends View {
    private final Bitmap frame;
    private final RectF portrait = new RectF();
    private final RectF square = new RectF();
    private final RectF region = new RectF();
    private final Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG | Paint.FILTER_BITMAP_FLAG);
    private float startX, startY;

    ObjectRegionView(Context context, Bitmap frame) {
        super(context);
        this.frame = frame;
        setContentDescription("Drag a box around the object");
    }

    @Override protected void onSizeChanged(int width, int height, int oldWidth, int oldHeight) {
        int side = Math.min(width, height);
        square.set((width - side) / 2f, (height - side) / 2f, (width + side) / 2f, (height + side) / 2f);
        float factor = side / (float) Math.max(frame.getWidth(), frame.getHeight());
        float halfW = factor * frame.getWidth() / 2f;
        float halfH = factor * frame.getHeight() / 2f;
        portrait.set(width / 2f - halfW, height / 2f - halfH, width / 2f + halfW, height / 2f + halfH);
        region.setEmpty();
    }

    @Override protected void onDraw(Canvas canvas) {
        canvas.drawColor(Color.rgb(17, 24, 26));
        paint.setStyle(Paint.Style.FILL);
        canvas.drawBitmap(frame, null, portrait, paint);
        paint.setStyle(Paint.Style.STROKE);
        paint.setStrokeWidth(3 * getResources().getDisplayMetrics().density);
        paint.setColor(Color.rgb(159, 232, 199));
        canvas.drawRect(region, paint);
    }

    @Override public boolean onTouchEvent(MotionEvent event) {
        int action = event.getActionMasked();
        float x = Math.max(portrait.left, Math.min(event.getX(), portrait.right));
        float y = Math.max(portrait.top, Math.min(event.getY(), portrait.bottom));
        if (action == MotionEvent.ACTION_DOWN) {
            startX = x;
            startY = y;
        } else if (action != MotionEvent.ACTION_MOVE && action != MotionEvent.ACTION_UP) {
            return true;
        }
        region.set(Math.min(x, startX), Math.min(y, startY), Math.max(x, startX), Math.max(y, startY));
        invalidate();
        if (action == MotionEvent.ACTION_UP) performClick();
        return true;
    }

    @Override public boolean performClick() {
        return super.performClick();
    }

    String selection() {
        float size = square.width();
        if (size <= 0 || region.width() < .025f * size || region.height() < .025f * size) return null;
        return String.format(Locale.ROOT, "%.5f,%.5f,%.5f,%.5f",
            (region.left - square.left) / size, (region.top - square.top) / size,
            (region.right - square.left) / size, (region.bottom - square.top) / size);
    }
}
