package io.github.iamwilmar.mhriseport;

import android.app.Activity;
import android.app.Dialog;
import android.content.res.ColorStateList;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.ColorDrawable;
import android.graphics.drawable.GradientDrawable;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.KeyEvent;
import android.view.Window;
import android.view.WindowManager;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.TextView;

import java.io.File;
import java.nio.file.Files;

// The screen the game starts behind while its shaders are prepared (program.cpp, "The start-up hold"). The runtime holds
// the game's first program until the shader warm-up has gone through its list and writes "done total" to
// <data>/shader_prep.txt as it goes; this shows that as a progress bar, on top of everything, and goes away by itself when
// it's finished. "Skip" writes <data>/shader_prep_skip: the game starts, the rest carries on in the background. Nothing
// shows when there's nothing to prepare (the file says 0 0, or isn't there).
final class ShaderPrepDialog {
    private ShaderPrepDialog() {}

    static void watch(Activity activity, File data, boolean chinese) {
        final long since = System.currentTimeMillis() - 2000;  // (a file from an earlier start doesn't count)
        final File progress = new File(data, "shader_prep.txt");
        final File skip = new File(data, "shader_prep_skip");
        Thread t = new Thread(() -> {
            Dialog[] dialog = {null};
            TextView[] status = {null};
            TextView[] percent = {null};
            ProgressBar[] bar = {null};
            boolean shown = false;
            long idleUntil = since + 10 * 60_000L;  // (no progress file at all for ten minutes: nothing is coming)
            while (!activity.isFinishing() && !activity.isDestroyed()) {
                try {
                    Thread.sleep(shown ? 300 : 500);
                } catch (InterruptedException e) {
                    return;
                }
                if (!shown && System.currentTimeMillis() > idleUntil) return;
                long done = 0, total = 0;
                try {
                    if (!progress.exists() || progress.lastModified() < since) continue;
                    String[] f = new String(Files.readAllBytes(progress.toPath())).trim().split(" ");
                    if (f.length != 2) continue;
                    done = Long.parseLong(f[0]);
                    total = Long.parseLong(f[1]);
                } catch (java.io.IOException | RuntimeException e) {
                    continue;  // (being replaced)
                }
                if (total <= 0) continue;
                if (skip.exists()) {
                    activity.runOnUiThread(() -> close(dialog[0]));
                    return;
                }
                final long d = done, n = total;
                if (!shown) {
                    if (d >= n) return;  // (finished before it was ever worth showing)
                    shown = true;
                    activity.runOnUiThread(() -> {
                        dialog[0] = build(activity, chinese, skip, bar, status, percent);
                        if (dialog[0] != null) dialog[0].show();
                    });
                }
                final int p = (int) Math.min(100, d * 100 / n);
                activity.runOnUiThread(() -> {
                    if (bar[0] == null) return;
                    bar[0].setProgress(p);
                    percent[0].setText(p + "%");
                    status[0].setText(chinese ? d + " / " + n + " 个着色器" : d + " of " + n + " shaders");
                });
                if (d >= n) {
                    activity.runOnUiThread(() -> close(dialog[0]));
                    return;
                }
            }
            activity.runOnUiThread(() -> close(dialog[0]));
        }, "ShaderPrepWatch");
        t.setDaemon(true);
        t.start();
    }

    private static void close(Dialog dialog) {
        if (dialog == null) return;
        try {
            dialog.dismiss();
        } catch (RuntimeException ignored) {
            // (the activity went away)
        }
    }

    private static Dialog build(Activity activity, boolean chinese, File skip, ProgressBar[] barOut, TextView[] statusOut,
            TextView[] percentOut) {
        if (activity.isFinishing() || activity.isDestroyed()) return null;
        final float density = activity.getResources().getDisplayMetrics().density;
        java.util.function.IntUnaryOperator dp = v -> Math.round(v * density);

        Dialog dialog = new Dialog(activity);
        dialog.requestWindowFeature(Window.FEATURE_NO_TITLE);
        dialog.setCancelable(false);
        dialog.setCanceledOnTouchOutside(false);
        dialog.setOnKeyListener((d, key, event) -> key == KeyEvent.KEYCODE_BACK);

        LinearLayout box = new LinearLayout(activity);
        box.setOrientation(LinearLayout.VERTICAL);
        box.setPadding(dp.applyAsInt(22), dp.applyAsInt(18), dp.applyAsInt(22), dp.applyAsInt(16));
        GradientDrawable plate = new GradientDrawable();
        plate.setColor(0xF2201010);
        plate.setStroke(dp.applyAsInt(2), SettingsMenu.EDGE);
        plate.setCornerRadius(dp.applyAsInt(6));
        box.setBackground(plate);

        TextView title = new TextView(activity);
        title.setText(chinese ? "正在准备着色器" : "Preparing shaders");
        title.setTextColor(SettingsMenu.GOLD);
        title.setTextSize(TypedValue.COMPLEX_UNIT_SP, 19);
        title.setTypeface(Typeface.create(Typeface.SERIF, Typeface.BOLD));
        box.addView(title);

        TextView about = new TextView(activity);
        about.setText(chinese
                ? "游戏会在着色器准备好之后启动，这样新区域和特效首次出现时不再卡顿。进度会保留，下次从中断处继续；全部完成后不再显示此画面。"
                : "The game starts once its shaders are ready, so new areas and effects don't stutter the first time. "
                        + "Progress is kept: it carries on from here next time, and this screen goes away once everything is done.");
        about.setTextColor(SettingsMenu.CREAM);
        about.setTextSize(TypedValue.COMPLEX_UNIT_SP, 14);
        about.setPadding(0, dp.applyAsInt(6), 0, dp.applyAsInt(12));
        box.addView(about);

        ProgressBar bar = new ProgressBar(activity, null, android.R.attr.progressBarStyleHorizontal);
        bar.setMax(100);
        bar.setProgressTintList(ColorStateList.valueOf(SettingsMenu.GOLD));
        bar.setProgressBackgroundTintList(ColorStateList.valueOf(0xFF4A2A18));
        box.addView(bar, new LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, dp.applyAsInt(14)));

        LinearLayout row = new LinearLayout(activity);
        row.setGravity(Gravity.CENTER_VERTICAL);
        row.setPadding(0, dp.applyAsInt(6), 0, dp.applyAsInt(10));
        TextView status = new TextView(activity);
        status.setTextColor(0xFFB8A888);
        status.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13);
        row.addView(status, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1));
        TextView percent = new TextView(activity);
        percent.setTextColor(SettingsMenu.CREAM);
        percent.setTextSize(TypedValue.COMPLEX_UNIT_SP, 16);
        percent.setTypeface(Typeface.DEFAULT_BOLD);
        percent.setText("0%");
        row.addView(percent);
        box.addView(row);

        Button button = new Button(activity);
        button.setAllCaps(false);
        button.setText(chinese ? "跳过并开始游戏" : "Skip and start the game");
        button.setTextColor(SettingsMenu.CREAM);
        GradientDrawable look = new GradientDrawable();
        look.setColor(0xFF3E2616);
        look.setStroke(dp.applyAsInt(1), SettingsMenu.EDGE);
        look.setCornerRadius(dp.applyAsInt(6));
        button.setBackground(look);
        button.setMinHeight(dp.applyAsInt(48));
        LinearLayout.LayoutParams blp = new LinearLayout.LayoutParams(LinearLayout.LayoutParams.WRAP_CONTENT,
                LinearLayout.LayoutParams.WRAP_CONTENT);
        blp.gravity = Gravity.END;
        box.addView(button, blp);
        button.setOnClickListener(v -> {
            try {
                skip.createNewFile();
            } catch (java.io.IOException ignored) {
                // (the hold lets go on its own after three minutes without progress)
            }
            button.setEnabled(false);
            close(dialog);
        });

        dialog.setContentView(box);
        Window w = dialog.getWindow();
        if (w != null) {
            w.setBackgroundDrawable(new ColorDrawable(Color.TRANSPARENT));
            w.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
            int width = Math.min(activity.getResources().getDisplayMetrics().widthPixels - dp.applyAsInt(32), dp.applyAsInt(560));
            w.setLayout(width, WindowManager.LayoutParams.WRAP_CONTENT);
        }
        barOut[0] = bar;
        statusOut[0] = status;
        percentOut[0] = percent;
        return dialog;
    }
}
