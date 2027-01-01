package io.github.iamwilmar.mhriseport;

import android.app.ActivityManager;
import android.app.ApplicationExitInfo;
import android.app.NativeActivity;
import android.content.Context;
import android.content.Intent;
import android.net.Uri;
import android.net.wifi.WifiManager;
import android.widget.Toast;
import android.graphics.PixelFormat;
import android.os.Bundle;
import android.os.VibrationEffect;
import android.os.Build;
import android.os.Handler;
import android.os.Looper;
import android.hardware.input.InputManager;
import android.view.InputDevice;
import android.view.KeyEvent;
import android.view.Gravity;
import android.os.Vibrator;
import android.view.View;
import android.view.WindowInsets;
import android.view.WindowInsetsController;
import android.view.WindowManager;

import java.io.File;

// El juego: la NativeActivity de siempre (libnier.so, android_main.cpp), con los controles táctiles encima.
// La NativeActivity se queda con la superficie de su ventana y con su entrada, así que una vista suya no se vería: los
// controles van en una ventana propia, un panel transparente pegado a la del juego (TYPE_APPLICATION_PANEL). No toma el
// foco (FLAG_NOT_FOCUSABLE): las teclas y los ejes del mando siguen yendo al loader. Los toques sí son suyos; los que no
// caen en un control se los pasa al loader para el panel del HUD (nativeTouchPoint).
public final class GameActivity extends NativeActivity implements TouchPad.Host {
    static {
        // (la NativeActivity carga libnier.so por su cuenta; esto la registra también para los métodos native de aquí)
        System.loadLibrary("nier");
    }

    static native void nativeTouch(long buttons, int sticksOn, float lx, float ly, float rx, float ry);
    static native void nativeTouchPoint(int action, float x, float y, long timeNs, int viewWidth, int viewHeight);
    static native void nativeImportProgress(int percent, String stage);
    static native void nativePad(float deadzone, float trigger, int rightAxes, long[] combos, long[] mapping);
    static native void nativeTextAnswer(int serial, String text);
    // What Android's Back does (1: opens the settings, 0: it is "-" for the game), to the loader
    static native void nativeTurbo(boolean on);
    // Load after the NativeActivity has configured the game paths and driver environment.
    private static final class RuntimeLifecycle {
        static { System.loadLibrary("nnsdk"); }
        static native void update(boolean resumed, boolean releasingSurface);
    }
    private boolean resumed;

    private Controls controls;
    private TouchPad pad;
    private ModUi modUi;
    void showModUi() {
        if (modUi != null && modUiReady()) modUi.setMenu(true);
    }

    // The MOD UI draws the Lua scripts' windows: with no script running there's nothing to draw, and the button seemed
    // to do nothing. Says why instead.
    // ---- Mods changed while the game runs ----
    // Scripts reload in place: the Lua runtime reads the mods folder again (a request file it looks for each frame).
    // Game files only load when the game starts, so those wait for a restart, offered by the settings menu. Returns
    // whether this change needs one.
    boolean restartPending;
    boolean modsChanged(boolean gameFiles, boolean scripts) {
        if (scripts && !reloadScripts()) gameFiles = true;
        if (gameFiles) restartPending = true;
        if (pad != null) pad.setModsAvailable(luaScripts());
        return gameFiles;
    }

    boolean reloadScripts() {
        if (!luaBuild(this) || ModUi.runtime() == 0) return false;  // (no runtime: only a start loads them)
        File dir = new File(getFilesDir(), "reframework");
        try {
            if (!dir.isDirectory() && !dir.mkdirs()) return false;
            File request = new File(dir, "reload.request");
            return request.exists() || request.createNewFile();
        } catch (java.io.IOException e) {
            return false;
        }
    }

    // Closes the game and opens it again (the launcher's activity, in a new task, started as this process ends)
    void restartGame() {
        Intent launch = getPackageManager().getLaunchIntentForPackage(getPackageName());
        if (launch != null && launch.getComponent() != null)
            startActivity(Intent.makeRestartActivityTask(launch.getComponent()));
        finishAffinity();
        android.os.Process.killProcess(android.os.Process.myPid());
    }

    private boolean luaAtLaunch;  // (the runtime only reads the scripts when the game starts)
    private boolean modUiReady() {
        String why;
        switch (ModUi.runtime()) {
            case 2: return true;
            case 1:
                why = "The scripts start once you're in the village or a quest (not on the title screen). Open the MOD UI then.";
                break;
            default:
                if (luaAtLaunch) {
                    why = "The Lua runtime didn't start. Settings → Debug → Lua / TDB shows why.";
                    break;
                }
                if (luaScripts()) {
                    why = "Lua mods added since the game started load the next time it starts: close the game fully "
                            + "and open it again.";
                    break;
                }
                why = "No Lua scripts are installed, so the MOD UI has nothing to show. Add a REFramework script mod in "
                        + "Settings → Mods & cheats, or turn on Debug → Object Explorer, and restart the game.";
        }
        Toast.makeText(this, why, Toast.LENGTH_LONG).show();
        return false;
    }

    // How often a moving stick redraws the touch controls (Settings → Display: touch_fps, 15 when not set)
    static final int[] TOUCH_FPS = {15, 30, 60};
    static int touchFps(Ini ini) {
        String v = ini.get("touch_fps");
        for (int fps : TOUCH_FPS)
            if (Integer.toString(fps).equals(v != null ? v.trim() : null)) return fps;
        return TOUCH_FPS[0];
    }
    private int touchFps() {
        File folder = SettingsMenu.gameFolder(this);
        return folder != null ? touchFps(new Ini(folder)) : TOUCH_FPS[0];
    }
    // The controller hotkey (android_main.cpp, from a thread of its own) and the floating button
    public void toggleModUi() {
        runOnUiThread(() -> {
            if (modUi == null) return;
            if (modUi.menuOpen()) modUi.setMenu(false);
            else if (modUiReady()) modUi.setMenu(true);
        });
    }

    // A build with the Lua runtime (tools/build_apk.sh LUA_LAB=1, the releases): it ships assets/lua_build. The script
    // menus and the mod UI only exist there.
    private static Boolean lua;
    static boolean luaBuild(android.content.Context c) {
        if (lua == null) {
            try (java.io.InputStream in = c.getAssets().open("lua_build")) {
                lua = true;
            } catch (java.io.IOException e) {
                lua = false;
            }
        }
        return lua;
    }
    private boolean shown;
    private LanDiagnostics lanDiagnostics;
    private Vibrator vibrator;
    private Rumble rumbler;  // the controller's motors (Rumble.java)
    private InputManager inputs;
    // Controllers plugged in or out: the touch controls hide while there is one (Settings → Controller)
    private final InputManager.InputDeviceListener padListener = new InputManager.InputDeviceListener() {
        @Override public void onInputDeviceAdded(int id) { checkPad(); }
        @Override public void onInputDeviceRemoved(int id) { checkPad(); }
        @Override public void onInputDeviceChanged(int id) { checkPad(); }
    };

    // The name of a connected controller, or null. Only a real one counts: the phone's own buttons, fingerprint reader
    // and keyboards show up as joysticks or gamepads on some phones (why this was taken out on 27-11: the touch controls
    // hid with nothing connected), so it has to be external, not virtual, have a gamepad's face buttons or a stick, and
    // not be named like one of those.
    static String controllerConnected() {
        try {
            for (int id : InputDevice.getDeviceIds()) {
                InputDevice d = InputDevice.getDevice(id);
                if (d == null || d.isVirtual() || (Build.VERSION.SDK_INT >= 29 && !d.isExternal())) continue;
                int sources = d.getSources();
                boolean stick = (sources & InputDevice.SOURCE_JOYSTICK) == InputDevice.SOURCE_JOYSTICK;
                if ((sources & InputDevice.SOURCE_GAMEPAD) != InputDevice.SOURCE_GAMEPAD && !stick) continue;
                String name = d.getName() == null ? "" : d.getName();
                String lower = name.toLowerCase(java.util.Locale.ROOT);
                boolean notPad = false;
                for (String word : new String[] {"virtual", "uinput", "gpio", "keypad", "consumer control", "qwerty", "fingerprint", "-fpc"})
                    notPad |= lower.contains(word);
                if (notPad) continue;
                boolean[] has = d.hasKeys(KeyEvent.KEYCODE_BUTTON_A, KeyEvent.KEYCODE_BUTTON_B);
                if (has[0] || has[1] || stick) return name;  // (some controllers don't list their face buttons)
            }
        } catch (RuntimeException ignored) {
            // (a device gone while listed)
        }
        return null;
    }

    private void checkPad() {
        if (pad != null) pad.setPadConnected(controllerConnected() != null);
    }
    private CaptureButton capture;  // the floating capture button, while Debug → Capture button is on
    private WindowManager.LayoutParams captureLp;

    private android.net.wifi.WifiManager.MulticastLock lanLock;

    // This phone's addresses on its local networks (Wi-Fi, its hotspot, Ethernet), for the Multiplayer settings
    static java.util.List<String> localAddresses() {
        java.util.List<String> out = new java.util.ArrayList<>();
        try {
            for (java.net.NetworkInterface i : java.util.Collections.list(java.net.NetworkInterface.getNetworkInterfaces())) {
                if (!i.isUp() || i.isLoopback()) continue;
                for (java.net.InetAddress a : java.util.Collections.list(i.getInetAddresses()))
                    if (a instanceof java.net.Inet4Address && a.isSiteLocalAddress()) out.add(a.getHostAddress());
            }
        } catch (java.net.SocketException | RuntimeException ignored) {
            // (none to show)
        }
        return out;
    }

    @Override
    protected void onCreate(Bundle state) {
        ShaderPack.init(this);  // (where the SPIR-V cache is: the app's storage)
        BuiltInLua.install(this);  // (yun_modules and the like, before the Lua runtime starts)
        noteLastExit();  // (before the game starts and opens its log)
        File editorFolder = SettingsMenu.gameFolder(this);  // (an editor left open by a crash: not editing any more)
        if (editorFolder != null) new HudLayout(new Ini(editorFolder), editorFolder).setEditing(false);
        // Switch LAN (ldn_mitm, ldn_lan.cpp): its diagnostics log, when asked for. The Wi-Fi multicast lock both kinds
        // of Local Play need is taken below (lanLock).
        File data = editorFolder;
        boolean lanDiagnosticsEnabled = data != null && new Ini(data).on("ldn_mitm") && new Ini(data).on("ldn_diagnostics");
        super.onCreate(state);
        if (data != null) ShaderPrepDialog.watch(this, data, SettingsMenu.usesChinese(this));  // (the game waits for its shaders: program.cpp)
        if (lanDiagnosticsEnabled) lanDiagnostics = new LanDiagnostics(this, data);
        // Expand into the cutout (Settings → Display): the game's window over the strip beside the camera too
        File cutoutFolder = SettingsMenu.gameFolder(this);
        if (cutoutFolder != null && new Ini(cutoutFolder).on("cutout")) {
            WindowManager.LayoutParams attrs = getWindow().getAttributes();
            attrs.layoutInDisplayCutoutMode = WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_ALWAYS;
            getWindow().setAttributes(attrs);
        }
        controls = new Controls(this);
        vibrator = (Vibrator) getSystemService(Context.VIBRATOR_SERVICE);
        rumbler = new Rumble(this);
        applyPad();
        pad = new TouchPad(this, controls, this);
        pad.setPadConnected(controllerConnected() != null);
        inputs = (InputManager) getSystemService(Context.INPUT_SERVICE);
        if (inputs != null) inputs.registerInputDeviceListener(padListener, new Handler(Looper.getMainLooper()));
        // Local Play on the same Wi-Fi: phones find each other's hubs with a broadcast (ldn.cpp), which some phones' Wi-Fi
        // drops to save power unless an app holds this while it needs them
        try {
            android.net.wifi.WifiManager wifi = (android.net.wifi.WifiManager) getApplicationContext().getSystemService(WIFI_SERVICE);
            if (wifi != null) {
                lanLock = wifi.createMulticastLock("mhriseport-local-play");
                lanLock.setReferenceCounted(false);
                lanLock.acquire();
            }
        } catch (RuntimeException e) {
            lanLock = null;  // (without it the search still asks the addresses typed in)
        }
        pad.setRedrawFps(touchFps());
        luaAtLaunch = luaScripts();
        pad.setModsAvailable(luaAtLaunch);
        // La ventana del juego tiene que estar puesta para colgarle el panel: después del primer paso por la cola.
        getWindow().getDecorView().post(this::showPad);
        showSaveMessage();
    }

    private static final String[] EXIT_REASONS = {"unknown", "the game closed itself", "killed by a signal",
        "killed by Android's low memory killer", "a Java crash", "a native crash", "not responding (ANR)",
        "failed to start", "a permission change", "too much CPU or memory use", "closed by the user (recent apps)",
        "force-stopped", "a process it depends on died", "other", "frozen", "a package change", "the app was updated"};

    // Why the last run ended, as Android recorded it, for the game to put in its log (<data>/last_exit.txt): a run killed
    // by the low memory killer or swiped away from recent apps gets no chance to write a line of its own.
    private void noteLastExit() {
        File folder = SettingsMenu.gameFolder(this);
        if (folder == null) return;
        try {
            ActivityManager am = (ActivityManager) getSystemService(Context.ACTIVITY_SERVICE);
            java.util.List<ApplicationExitInfo> exits = am.getHistoricalProcessExitReasons(getPackageName(), 0, 1);
            if (exits.isEmpty()) return;
            ApplicationExitInfo e = exits.get(0);
            int reason = e.getReason();
            String line = String.format(java.util.Locale.ROOT, "last run ended %tF %<tT: %s%s (memory %d MB, %d MB resident)\n",
                    e.getTimestamp(), reason >= 0 && reason < EXIT_REASONS.length ? EXIT_REASONS[reason] : "reason " + reason,
                    e.getDescription() != null ? " (" + e.getDescription() + ")" : "", e.getPss() / 1024, e.getRss() / 1024);
            try (java.io.FileOutputStream out = new java.io.FileOutputStream(new File(folder, "last_exit.txt"))) {
                out.write(line.getBytes(java.nio.charset.StandardCharsets.UTF_8));
            }
        } catch (java.io.IOException | RuntimeException ignored) {
        }
    }

    // Full screen for real: the Fullscreen theme only drops the status bar, so with three-button navigation (or a visible
    // gesture bar) the bottom bar sat over the game. Both bars hidden every time the window gets the focus (start-up and
    // coming back from another app); a swipe in from the edge shows them for a moment. Settings → Display → Show Android's
    // bars (system_bars) keeps them.
    @Override
    public void onWindowFocusChanged(boolean focused) {
        super.onWindowFocusChanged(focused);
        if (focused) hideSystemBars();
    }

    private void hideSystemBars() {
        File folder = SettingsMenu.gameFolder(this);
        if (folder != null && new Ini(folder).on("system_bars")) return;
        getWindow().setDecorFitsSystemWindows(false);
        WindowInsetsController bars = getWindow().getInsetsController();
        if (bars == null) return;
        bars.hide(WindowInsets.Type.systemBars());
        bars.setSystemBarsBehavior(WindowInsetsController.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE);
    }

    private void showPad() {
        if (shown || isFinishing()) return;
        View decor = getWindow().getDecorView();
        if (decor.getWindowToken() == null) {  // (aún no: otra vuelta)
            decor.postDelayed(this::showPad, 50);
            return;
        }
        WindowManager.LayoutParams lp = new WindowManager.LayoutParams(WindowManager.LayoutParams.MATCH_PARENT,
                WindowManager.LayoutParams.MATCH_PARENT, WindowManager.LayoutParams.TYPE_APPLICATION_PANEL,
                WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE | WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN
                        | WindowManager.LayoutParams.FLAG_LAYOUT_NO_LIMITS | overlayAcceleration(),
                PixelFormat.TRANSLUCENT);
        lp.token = decor.getWindowToken();
        lp.layoutInDisplayCutoutMode = WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_ALWAYS;
        lp.setTitle("controles");
        try {
            getWindowManager().addView(pad, lp);
            shown = true;
            if (luaBuild(this)) {
                modUi = new ModUi(this);
                if (resumed) modUi.onResume();
            }
            showCapture();
        } catch (RuntimeException e) {
            // (sin panel el juego sigue con el mando físico y el panel del HUD, como antes)
            System.err.println("[controles] no se pudo poner la ventana de los controles: " + e);
        }
    }

    // Settings → Display → Draw controls with the GPU (touch_gpu): the touch controls' windows drawn by Android's
    // RenderThread through the GLES driver, or by the CPU. Mali's GLES driver crashed on that thread mid-hunt (a
    // Mali-G615 on a MediaTek, the game itself fine on Vulkan), so it's off by default on MediaTek and Exynos chips. The
    // controls only change when touched, so the CPU has little to do. Read when the windows are made.
    static boolean touchOnGpu(Ini ini) {
        String v = ini.get("touch_gpu");
        if (v != null) return ini.on("touch_gpu");
        return !maliSoc();
    }

    // A MediaTek or Exynos chip, from the SoC names Android gives
    static boolean maliSoc() {
        String soc = android.os.Build.VERSION.SDK_INT >= 31 ? android.os.Build.SOC_MANUFACTURER + " " + android.os.Build.SOC_MODEL : "";
        String all = (soc + " " + android.os.Build.HARDWARE + " " + android.os.Build.BOARD).toLowerCase(java.util.Locale.ROOT);
        return all.contains("mediatek") || all.matches(".*\\bmt\\d{4}.*") || all.contains("exynos") || all.matches(".*\\bs5e\\d.*");
    }

    private int overlayAcceleration() {
        File folder = SettingsMenu.gameFolder(this);
        boolean gpu = folder != null ? touchOnGpu(new Ini(folder)) : !maliSoc();
        return gpu ? WindowManager.LayoutParams.FLAG_HARDWARE_ACCELERATED : 0;
    }

    // GPU boost (Performance): on while the game is in front, if the switch is on and the GPU is an Adreno
    private void applyTurbo(boolean front) {
        File folder = SettingsMenu.gameFolder(this);
        boolean on = front && folder != null && new Ini(folder).on("adreno_turbo") && GpuInfo.read(folder).adreno();
        try {
            nativeTurbo(on);
        } catch (UnsatisfiedLinkError ignored) {
        }
    }

    @Override
    protected void onResume() {
        super.onResume();
        if (lanDiagnostics != null) lanDiagnostics.activity("resumed");
        resumed = true;
        RuntimeLifecycle.update(true, false);
        if (modUi != null) modUi.onResume();
        applyTurbo(true);
    }

    @Override
    protected void onPause() {
        if (lanDiagnostics != null) lanDiagnostics.activity("paused");
        if (modUi != null) modUi.onPause();
        applyTurbo(false);
        if (pad != null) pad.releaseAll();  // (un dedo que se queda en un botón al irse la app no lo deja pulsado)
        if (rumbler != null) rumbler.stop();  // (a controller left buzzing in the background)
        if (controls != null) controls.saveNow();  // (the app may not come back: swiped away from recents, killed for memory)
        resumed = false;
        RuntimeLifecycle.update(false, false);
        super.onPause();
    }

    @Override
    public void surfaceDestroyed(android.view.SurfaceHolder holder) {
        // NativeActivity waits for the frame consumer to release its old swapchain.
        RuntimeLifecycle.update(resumed, true);
        try {
            super.surfaceDestroyed(holder);
        } finally {
            RuntimeLifecycle.update(resumed, false);
        }
    }

    // The capture button goes in its own small window above the controls' one, only as big as the button, so touches
    // anywhere else go on to the controls and the game. It follows the switch: on and off from the menu, live.
    private void showCapture() {
        if (!shown) return;
        File folder = SettingsMenu.gameFolder(this);
        boolean want = folder != null && new Ini(folder).on(CaptureButton.SWITCH);
        if (want == (capture != null)) return;
        if (!want) {
            try {
                getWindowManager().removeViewImmediate(capture);
            } catch (RuntimeException ignored) {
            }
            capture = null;
            return;
        }
        CaptureButton b = new CaptureButton(this, new CaptureButton.Host() {
            @Override public File folder() { return SettingsMenu.gameFolder(GameActivity.this); }
            @Override public void moved(int x, int y) { placeCapture(x, y); }
            @Override public void tick() { GameActivity.this.tick(); }
        });
        WindowManager.LayoutParams lp = new WindowManager.LayoutParams(b.size(), b.size(),
                WindowManager.LayoutParams.TYPE_APPLICATION_PANEL,
                WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE | WindowManager.LayoutParams.FLAG_NOT_TOUCH_MODAL
                        | WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN | WindowManager.LayoutParams.FLAG_LAYOUT_NO_LIMITS
                        | overlayAcceleration(),
                PixelFormat.TRANSLUCENT);
        lp.token = getWindow().getDecorView().getWindowToken();
        lp.layoutInDisplayCutoutMode = WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_ALWAYS;
        lp.gravity = Gravity.TOP | Gravity.LEFT;
        lp.setTitle("capture");
        try {
            getWindowManager().addView(b, lp);
            capture = b;
            captureLp = lp;
            placeCapture(b.x, b.y);
        } catch (RuntimeException e) {
            System.err.println("[controles] couldn't add the capture button: " + e);
        }
    }

    // Kept on the screen, even if it was left near an edge on a bigger screen or in the other orientation.
    private void placeCapture(int x, int y) {
        if (capture == null) return;
        View decor = getWindow().getDecorView();
        int size = capture.size();
        captureLp.x = capture.x = Math.max(0, Math.min(x, decor.getWidth() - size));
        captureLp.y = capture.y = Math.max(0, Math.min(y, decor.getHeight() - size));
        try {
            getWindowManager().updateViewLayout(capture, captureLp);
        } catch (RuntimeException ignored) {
        }
    }

    @Override
    protected void onDestroy() {
        if (lanDiagnostics != null) lanDiagnostics.close();
        // NativeActivity will tear down the runtime. Let parked threads finish cleanup with audio paused.
        RuntimeLifecycle.update(false, true);
        if (inputs != null) inputs.unregisterInputDeviceListener(padListener);
        if (lanLock != null && lanLock.isHeld()) lanLock.release();
        if (modUi != null) modUi.dispose();
        if (capture != null) {
            try {
                getWindowManager().removeViewImmediate(capture);
            } catch (RuntimeException ignored) {
            }
            capture = null;
        }
        if (shown) {
            try {
                getWindowManager().removeViewImmediate(pad);
            } catch (RuntimeException ignored) {
            }
            shown = false;
        }
        super.onDestroy();
    }

    // Los ajustes del mando físico, al loader
    void applyPad() {
        try {
            nativePad(controls.padDeadzone / 100f, controls.trigger / 100f, controls.rightAxes, controls.padCombos(),
                    controls.padMapping());
        } catch (UnsatisfiedLinkError e) {
            System.err.println("[controles] el loader no tiene nativePad: " + e);
        }
    }

    // Android's Back (the button, or the swipe from the left edge) opens the settings: the loader (android_main.cpp, from a thread of its own) asks for the menu, as other emulators do
    public void backToSettings() {
        runOnUiThread(() -> {
            if (pad == null || isFinishing() || pad.editing || (modUi != null && modUi.menuOpen())) return;
            openMenu();
        });
    }

    void refresh() {
        controls.save();
        applyPad();
        pad.setRedrawFps(touchFps());
        pad.invalidate();
        showCapture();
        pad.setModsAvailable(luaScripts());
        applyTurbo(true);
    }

    // The HUD layout's drag editor (HudEditor.java), over everything else until Done
    private HudEditor hudEditor;
    void editHud() {
        if (hudEditor != null || isFinishing()) return;
        View decor = getWindow().getDecorView();
        if (decor.getWindowToken() == null) return;
        if (pad != null) pad.releaseAll();
        File folder = SettingsMenu.gameFolder(this);
        hudEditor = new HudEditor(this, new Ini(folder), folder, SettingsMenu.usesChinese(this), new HudEditor.Host() {
            @Override
            public void hudEditorClosed() {
                closeHudEditor();
            }

            @Override
            public android.graphics.Rect gameArea() {
                View content = getWindow().getDecorView();
                int[] at = new int[2];
                content.getLocationOnScreen(at);
                return new android.graphics.Rect(at[0], at[1], at[0] + content.getWidth(), at[1] + content.getHeight());
            }
        });
        WindowManager.LayoutParams lp = new WindowManager.LayoutParams(WindowManager.LayoutParams.MATCH_PARENT,
                WindowManager.LayoutParams.MATCH_PARENT, WindowManager.LayoutParams.TYPE_APPLICATION_PANEL,
                WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE | WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN
                        | WindowManager.LayoutParams.FLAG_LAYOUT_NO_LIMITS, PixelFormat.TRANSLUCENT);
        lp.token = decor.getWindowToken();
        lp.layoutInDisplayCutoutMode = WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_ALWAYS;
        lp.setTitle("hud editor");
        try {
            getWindowManager().addView(hudEditor, lp);
        } catch (RuntimeException e) {
            System.err.println("[hud] couldn't open the HUD editor: " + e);
            hudEditor = null;
        }
    }

    private void closeHudEditor() {
        if (hudEditor == null) return;
        hudEditor.close();
        try {
            getWindowManager().removeView(hudEditor);
        } catch (RuntimeException ignored) {
            // (already gone with the window)
        }
        hudEditor = null;
    }

    void startEditing() {
        pad.releaseAll();
        pad.editing = true;
        pad.invalidate();
    }

    // ---- TouchPad.Host ----

    @Override
    public void send(long buttons, int sticksOn, float lx, float ly, float rx, float ry) {
        try {
            nativeTouch(buttons, sticksOn, lx, ly, rx, ry);
        } catch (UnsatisfiedLinkError ignored) {
        }
    }

    @Override
    public boolean modTouch(int action, int id, float screenX, float screenY) {
        return modUi != null && modUi.routeTouch(action, id, screenX, screenY);
    }

    @Override
    public void touchPoint(int action, float x, float y, long timeNs, int width, int height) {
        try {
            nativeTouchPoint(action, x, y, timeNs, width, height);
        } catch (UnsatisfiedLinkError ignored) {
        }
    }

    // Un golpe corto del vibrador al pulsar: suave, medio o fuerte. Con un vibrador sin control de fuerza, solo cambia
    // lo que dura.
    @Override
    public void tick() {
        int level = controls.vibration;
        if (level <= 0 || vibrator == null || !vibrator.hasVibrator()) return;
        long ms = level == 1 ? 8 : level == 2 ? 14 : 22;
        int amplitude = level == 1 ? 60 : level == 2 ? 140 : 255;
        vibrator.vibrate(VibrationEffect.createOneShot(ms, vibrator.hasAmplitudeControl() ? amplitude
                                                                                          : VibrationEffect.DEFAULT_AMPLITUDE));
    }

    // The GPU's device was lost (android_main.cpp, gpu_watch): the driver reset the GPU, the game can't draw anymore and
    // would stay on its loading screen for good. Said once, with a report saved on the way (the log has what led to it).
    void gpuLost() {
        runOnUiThread(() -> {
            if (isFinishing()) return;
            File data = SettingsMenu.gameFolder(this);
            if (data != null) BugReport.save(data, false, done -> { });
            new android.app.AlertDialog.Builder(this)
                    .setTitle("The GPU stopped")
                    .setMessage("The phone's graphics driver reset the GPU (Vulkan device lost), so the game can't draw "
                            + "anymore and would stay on this screen. Close it and open it again.\n\nA bug report was "
                            + "saved to your Download folder. If it keeps happening: Settings → Restore default settings "
                            + "(experimental options can cause this), and turn on Debug → GPU breadcrumbs before sending "
                            + "the next report.")
                    .setCancelable(false)
                    .setPositiveButton("Close the game", (d, w) -> {
                        finishAffinity();
                        android.os.Process.killProcess(android.os.Process.myPid());
                    })
                    .setNegativeButton("Keep it open", null)
                    .show();
        });
    }

    // Controller haptics, from the loader's own thread (android_main.cpp, rumble_pusher): the game's vibration as amplitudes
    // of its low and high bands, 0..1, at the strength Settings → Controller → Haptic strength gives (0: off)
    void rumble(float low, float high) {
        Rumble r = rumbler;
        Controls c = controls;
        if (r != null && c != null) r.set(low, high, c.rumble, c.rumblePhone);
    }

    // Settings' Test button: a short pulse at the chosen strength. False: no controller with a motor is connected.
    boolean rumbleTest() {
        Rumble r = rumbler;
        if (r == null || !r.available(controls.rumblePhone)) return false;
        r.test(controls.rumble, controls.rumblePhone);
        return true;
    }

    // Software keyboard (swkbd.cpp, TextPrompt). The loader calls this from its own thread; the answer goes back with the
    // request's serial (null: cancelled). Touch buttons are released first, since the game waits on the text with
    // whatever was held down.
    void askText(int serial, String header, String guide, String initial, String error, int minLength, int maxLength,
                 boolean password, boolean multiline) {
        runOnUiThread(() -> {
            if (pad != null) pad.releaseAll();
            new TextPrompt(this).show(header, guide, initial, error, minLength, maxLength, password, multiline, text -> {
                try {
                    nativeTextAnswer(serial, text);
                } catch (UnsatisfiedLinkError e) {
                    System.err.println("[keyboard] loader has no nativeTextAnswer: " + e);
                }
            });
        });
    }

    @Override
    public void openMenu() {
        pad.releaseAll();
        new SettingsMenu(this, controls).show();
    }

    @Override
    public void editDone() {
        controls.saveNow();
        pad.invalidate();
    }

    @Override
    public void layoutChanged() {
        controls.save();
    }

    @Override
    public void buttonRemoved() {
        controls.save();
        applyPad();  // (its controller buttons go with it)
    }

    // Lua scripts the MOD UI can show: an enabled mod with REFramework scripts, or the Object Explorer. The MOD control
    // is only on the screen then.
    private boolean luaScripts() {
        if (!luaBuild(this)) return false;
        File folder = SettingsMenu.gameFolder(this);
        if (folder == null) return false;
        Ini ini = new Ini(folder);
        if (ini.on("object_explorer")) return true;
        if (!ini.on("no_quest_loader_ui") && QuestPacks.any(folder)) return true;
        try {
            for (ModFiles.Mod m : ModFiles.list(folder))
                if (m.on && new File(m.dir, "reframework/autorun").isDirectory()) return true;
        } catch (RuntimeException ignored) {
        }
        return false;
    }

    // ---- pictures for buttons, and layout files (the system's file picker answers in onActivityResult) ----------------

    private static final int PICK_IMAGE = 41, EXPORT_LAYOUT = 42, IMPORT_LAYOUT = 43, IMPORT_MOD = 44, IMPORT_CHEATS = 45, IMPORT_DRIVER = 46, IMPORT_DLL = 47, IMPORT_SHADERS = 55, EXPORT_SHADERS = 58;
    private static final int SAVE_ZIP = 48, SAVE_FOLDER = 49, CONVERT_ZIP = 50, CONVERT_FOLDER = 51, SAVE_OUT = 52, LEARN_ZIP = 53, LEARN_FOLDER = 54;
    private static final int QUEST_FILES = 56, QUEST_FOLDER = 57;
    private Controls.Ctl imageFor;      // the control a picked image goes to
    private Runnable afterPick;         // the menu or the editor's dialog, shown again

    void pickImage(Controls.Ctl c, Runnable after) {
        imageFor = c;
        afterPick = after;
        Intent i = new Intent(Intent.ACTION_OPEN_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE).setType("image/*");
        start(i, PICK_IMAGE);
    }

    void exportLayout() {
        Intent i = new Intent(Intent.ACTION_CREATE_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE).setType("application/zip")
                .putExtra(Intent.EXTRA_TITLE, "mhrise-touch-layout.zip");
        start(i, EXPORT_LAYOUT);
    }

    void importLayout() {
        Intent i = new Intent(Intent.ACTION_OPEN_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE).setType("*/*")
                .putExtra(Intent.EXTRA_MIME_TYPES, new String[] {"application/zip", "application/x-zip-compressed",
                        "application/octet-stream"});
        start(i, IMPORT_LAYOUT);
    }

    // Settings → Mods & cheats: a mod's zip or a cheat file, copied into the mods folder (ModFiles), then the menu again
    void importMod() {
        // SAF providers disagree on MIME types for RAR and 7z. Detect the format from the contents.
        start(new Intent(Intent.ACTION_OPEN_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE).setType("*/*"), IMPORT_MOD);
    }

    void importCheats() {
        start(new Intent(Intent.ACTION_OPEN_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE).setType("*/*")
                .putExtra(Intent.EXTRA_MIME_TYPES, new String[] {"text/plain", "application/octet-stream"}), IMPORT_CHEATS);
    }

    // Settings → GPU driver and Frame generation
    void importDriver() {
        start(new Intent(Intent.ACTION_OPEN_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE).setType("*/*")
                .putExtra(Intent.EXTRA_MIME_TYPES, new String[] {"application/zip", "application/x-zip-compressed",
                        "application/octet-stream"}), IMPORT_DRIVER);
    }

    void importLosslessDll() {
        start(new Intent(Intent.ACTION_OPEN_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE).setType("*/*"), IMPORT_DLL);
    }

    // Settings → Memory and shaders (ShaderPack): a .pack or a zip in, the pack and its caches out as a zip
    void importShaders() {
        start(new Intent(Intent.ACTION_OPEN_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE).setType("*/*"), IMPORT_SHADERS);
    }

    void exportShaders() {
        start(new Intent(Intent.ACTION_CREATE_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE).setType("application/zip")
                .putExtra(Intent.EXTRA_TITLE, "rise-shaders.zip"), EXPORT_SHADERS);
    }

    private void shadersExported(Uri uri) {
        File data = SettingsMenu.gameFolder(this);
        if (uri == null || data == null) {
            new SettingsMenu(this, controls).show();
            return;
        }
        Toast.makeText(this, "Exporting shaders…", Toast.LENGTH_SHORT).show();
        new Thread(() -> {
            String done;
            try {
                done = "Shaders: " + ShaderPack.export(getContentResolver(), uri, data);
            } catch (java.io.IOException | RuntimeException e) {
                done = "Couldn't export them: " + e.getMessage();
            }
            final String msg = done;
            runOnUiThread(() -> {
                Toast.makeText(this, msg, Toast.LENGTH_LONG).show();
                if (!isFinishing()) new SettingsMenu(this, controls).show();
            });
        }, "ShaderPack").start();
    }

    // Settings → Memory and shaders → Make the shader pack from the game files: with a progress bar over the game,
    // nothing else pressable until it's done or cancelled (ShaderPackDialog); then back to the settings. (The first time,
    // the start screen makes it before the game starts: SetupActivity.)
    private boolean buildingShaders;

    void buildShaderPack() {
        File data = SettingsMenu.gameFolder(this);
        if (data == null || buildingShaders) return;
        buildingShaders = true;
        ShaderPackDialog.show(this, data, SettingsMenu.usesChinese(this), false, said -> {
            buildingShaders = false;
            if (isFinishing()) return;
            Toast.makeText(this, said == null ? "Shader pack: cancelled"
                    : said.startsWith("Couldn't") ? said : "Shader pack: " + said + ". Prepared from the next start.",
                    Toast.LENGTH_LONG).show();
            new SettingsMenu(this, controls).show();
        });
    }

    // Settings → Mods & cheats → Custom quests: quest files or archives (one or several), or a folder (QuestPacks)
    void importQuests(boolean folder) {
        if (folder) start(new Intent(Intent.ACTION_OPEN_DOCUMENT_TREE), QUEST_FOLDER);
        else start(new Intent(Intent.ACTION_OPEN_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE).setType("*/*")
                .putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true), QUEST_FILES);
    }

    private void questsPicked(int request, Intent result) {
        File data = SettingsMenu.gameFolder(this);
        java.util.List<Uri> uris = new java.util.ArrayList<>();
        if (result != null) {
            if (result.getClipData() != null)
                for (int i = 0; i < result.getClipData().getItemCount(); i++) uris.add(result.getClipData().getItemAt(i).getUri());
            else if (result.getData() != null) uris.add(result.getData());
        }
        if (uris.isEmpty() || data == null) {
            new SettingsMenu(this, controls).show();
            return;
        }
        Toast.makeText(this, "Adding the quests…", Toast.LENGTH_SHORT).show();
        new Thread(() -> {
            String done;
            try {
                done = "Quests added: " + (request == QUEST_FOLDER
                        ? QuestPacks.importFolder(getContentResolver(), uris.get(0), data)
                        : QuestPacks.importFiles(getContentResolver(), uris, data)) + "";
            } catch (java.io.IOException | RuntimeException e) {
                done = "Couldn't add them: " + e.getMessage();
            }
            final String msg = done;
            final boolean added = done.startsWith("Quests added");
            runOnUiThread(() -> {
                if (added) modsChanged(false, true);  // (the scripts reload with them, when they're running)
                Toast.makeText(this, msg + ".", Toast.LENGTH_LONG).show();
                if (!isFinishing()) new SettingsMenu(this, controls).show();
            });
        }, "QuestImport").start();
    }

    private void importInto(int request, Uri uri) {
        importInto(request, uri, null);
    }

    // A mod again, now that the person has said whether its .pak is for PC or Switch ("pc" or "switch")
    void importModAs(Uri uri, String kind) {
        importInto(IMPORT_MOD, uri, kind);
    }

    private void importInto(int request, Uri uri, String kind) {
        File data = SettingsMenu.gameFolder(this);
        if (uri == null || data == null) {
            new SettingsMenu(this, controls).show();
            return;
        }
        Toast.makeText(this, "Adding it…", Toast.LENGTH_SHORT).show();
        ModFiles.done();
        if (request == IMPORT_MOD) ModFiles.step(null, 0, "STARTING");
        final boolean[] running = {true};
        // (how far a big mod is: the overlay's MOD line, hud.cpp, not a toast every few seconds)
        new Thread(() -> {
            String done;
            try {
                if (request == IMPORT_MOD) {
                    ModFiles.lastImported = null;
                    done = "Mod added: " + ModFiles.importArchive(getContentResolver(), uri, data, kind);
                }
                else if (request == IMPORT_CHEATS) done = "Cheats added: " + ModFiles.importCheats(getContentResolver(), uri, data);
                else if (request == IMPORT_SHADERS) done = "Shader pack: " + ShaderPack.install(getContentResolver(), uri, data);
                else if (request == IMPORT_DRIVER) done = "Driver added: " + Drivers.unpack(this, uri) + ". Choose it in the list to use it.";
                else done = "Lossless.dll imported (" + Drivers.importDll(this, uri, data) + "). It's used from the next start.";
            } catch (PcPak.Unknown e) {
                runOnUiThread(() -> {
                    if (!isFinishing()) new SettingsMenu(this, controls).askPakKind(uri);
                });
                return;
            } catch (ModFiles.NothingToAdd e) {
                done = "Nothing to add: " + e.getMessage();
            } catch (java.io.IOException | RuntimeException e) {
                done = "Couldn't add it: " + e.getMessage();
            } finally {
                running[0] = false;
                ModFiles.done();
            }
            final File made = ModFiles.lastImported;
            final File added = request == IMPORT_MOD && made != null && made.isDirectory() ? made : null;
            final String msg = done;
            runOnUiThread(() -> {
                boolean restart = added != null && modsChanged(ModFiles.gameFiles(added), ModFiles.scripts(added));
                Toast.makeText(this, msg + (added != null && ModFiles.scripts(added) && !restart ? ". Its scripts load without a restart." : "."),
                        Toast.LENGTH_LONG).show();
                if (isFinishing()) return;
                SettingsMenu menu = new SettingsMenu(this, controls);
                menu.show();
                if (restart) menu.askRestart();
            });
        }, "ModImport").start();
    }

    // ---- Settings → Saves (SaveFiles): pick a zip or a folder, maybe ask for the Steam ID, then where a zip goes --------

    private SaveFiles.Zip outgoing;  // a zip made, waiting for the picker to say where it goes

    // mode: 0 import, 1 convert, 2 only learn the Steam account
    void pickSave(boolean folder, int mode) {
        if (folder) start(new Intent(Intent.ACTION_OPEN_DOCUMENT_TREE),
                mode == 1 ? CONVERT_FOLDER : mode == 2 ? LEARN_FOLDER : SAVE_FOLDER);
        else start(new Intent(Intent.ACTION_OPEN_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE).setType("*/*")
                .putExtra(Intent.EXTRA_MIME_TYPES, new String[] {"application/zip", "application/x-zip-compressed",
                        "application/octet-stream"}), mode == 1 ? CONVERT_ZIP : mode == 2 ? LEARN_ZIP : SAVE_ZIP);
    }

    void exportSave(boolean steam) {
        File data = SettingsMenu.gameFolder(this);
        if (data == null) return;
        Toast.makeText(this, steam ? "Converting…" : "Packing…", Toast.LENGTH_SHORT).show();
        new Thread(() -> {
            try {
                SaveFiles.Zip z = steam ? SaveFiles.exportSteam(this, data) : SaveFiles.exportSwitch(data);
                runOnUiThread(() -> saveZip(z));
            } catch (java.io.IOException | RuntimeException e) {
                saveDone("Couldn't export it: " + e.getMessage());
            }
        }, "SaveExport").start();
    }

    private void saveZip(SaveFiles.Zip z) {
        outgoing = z;
        start(new Intent(Intent.ACTION_CREATE_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE).setType("application/zip")
                .putExtra(Intent.EXTRA_TITLE, z.name), SAVE_OUT);
    }

    private void savePicked(int request, Uri uri) {
        File data = SettingsMenu.gameFolder(this);
        if (uri == null || data == null) {
            new SettingsMenu(this, controls).show();
            return;
        }
        Toast.makeText(this, "Reading the save…", Toast.LENGTH_SHORT).show();
        new Thread(() -> {
            try {
                SaveFiles.Incoming in = request == SAVE_FOLDER || request == CONVERT_FOLDER || request == LEARN_FOLDER
                        ? SaveFiles.readFolder(getContentResolver(), uri) : SaveFiles.readZip(getContentResolver(), uri);
                saveWork(in, request == CONVERT_ZIP || request == CONVERT_FOLDER ? 1
                        : request == LEARN_ZIP || request == LEARN_FOLDER ? 2 : 0, 0);
            } catch (java.io.IOException | RuntimeException e) {
                saveDone("Couldn't read it: " + e.getMessage());
            }
        }, "SaveImport").start();
    }

    // On a background thread. A Steam save whose ID isn't known asks for it, and comes back here with it.
    private void saveWork(SaveFiles.Incoming in, int mode, long typed) {
        File data = SettingsMenu.gameFolder(this);
        try {
            if (mode == 1) {
                SaveFiles.Zip z = SaveFiles.convert(this, in, data, typed);
                runOnUiThread(() -> saveZip(z));
            } else if (mode == 2) {
                saveDone(SaveFiles.learnSteam(this, in, data, typed));
            } else {
                String done = SaveFiles.install(this, in, data, typed);
                runOnUiThread(() -> saveOver(done));
            }
        } catch (SaveData.Citrus.NeedId e) {
            runOnUiThread(() -> askSteamId(in, mode, typed != 0
                    ? "That Steam ID doesn't open this save. It's the account the save was made on." : ""));
        } catch (java.io.IOException | RuntimeException e) {
            saveDone((mode == 1 ? "Couldn't convert it: " : mode == 2 ? "Couldn't read it: " : "Couldn't import it: ")
                    + e.getMessage());
        }
    }

    // The ID wasn't in the save (only its SS1_* files and an emulator's settings have it): asked for
    private void askSteamId(SaveFiles.Incoming in, int mode, String error) {
        new TextPrompt(this).show("Steam ID of the save's account", "17 digits, starting with 7656", "", error, 0, 24, false,
                false, text -> {
                    if (text == null) {
                        saveDone(null);
                        return;
                    }
                    long id = SaveData.steamId(text);
                    if (id == 0) {
                        askSteamId(in, mode, "That isn't a Steam ID. It's the 17-digit number on your Steam profile's "
                                + "page (steamid.io finds it from the profile's link).");
                        return;
                    }
                    Toast.makeText(this, "Decrypting…", Toast.LENGTH_SHORT).show();
                    new Thread(() -> saveWork(in, mode, id), "SaveImport").start();
                });
    }

    // The menu again, on Saves, with what happened
    private void saveDone(String message) {
        runOnUiThread(() -> {
            if (message != null) SettingsMenu.saveMessage = message;
            if (!isFinishing()) new SettingsMenu(this, controls).show();
        });
    }

    // A save was put in place of the one the game has loaded. The game would write its own back the next time it saves
    // (an autosave is enough), so it closes now, without saving; the message is shown on the next start.
    void saveOver(String message) {
        File data = SettingsMenu.gameFolder(this);
        try {
            if (data != null) java.nio.file.Files.write(SaveFiles.pendingMessage(data).toPath(),
                    message.getBytes(java.nio.charset.StandardCharsets.UTF_8));
        } catch (java.io.IOException ignored) {
            // (only the message is lost)
        }
        Toast.makeText(this, "Save in place. The game closes now; open it again to play it.", Toast.LENGTH_LONG).show();
        getWindow().getDecorView().postDelayed(() -> {
            finishAffinity();
            android.os.Process.killProcess(android.os.Process.myPid());
        }, 2500);
    }

    // What the last import or restore said, once
    private void showSaveMessage() {
        File data = SettingsMenu.gameFolder(this);
        if (data == null) return;
        File f = SaveFiles.pendingMessage(data);
        try {
            String m = new String(java.nio.file.Files.readAllBytes(f.toPath()), java.nio.charset.StandardCharsets.UTF_8);
            f.delete();
            Toast.makeText(this, m, Toast.LENGTH_LONG).show();
        } catch (java.io.IOException ignored) {
            // (nothing imported)
        }
    }

    private void start(Intent i, int request) {
        pad.releaseAll();
        try {
            startActivityForResult(i, request);
        } catch (android.content.ActivityNotFoundException e) {
            Toast.makeText(this, "No file picker on this phone", Toast.LENGTH_LONG).show();
        }
    }

    @Override
    protected void onActivityResult(int request, int result, Intent data) {
        super.onActivityResult(request, result, data);
        Uri uri = result == RESULT_OK && data != null ? data.getData() : null;
        if (request == IMPORT_MOD || request == IMPORT_CHEATS || request == IMPORT_DRIVER || request == IMPORT_DLL
                || request == IMPORT_SHADERS) {
            importInto(request, uri);
        } else if (request == EXPORT_SHADERS) {
            shadersExported(uri);
        } else if (request == QUEST_FILES || request == QUEST_FOLDER) {
            questsPicked(request, result == RESULT_OK ? data : null);
        } else if (request == SAVE_ZIP || request == SAVE_FOLDER || request == CONVERT_ZIP || request == CONVERT_FOLDER
                || request == LEARN_ZIP || request == LEARN_FOLDER) {
            savePicked(request, uri);
        } else if (request == SAVE_OUT) {
            SaveFiles.Zip z = outgoing;
            outgoing = null;
            if (uri == null || z == null) {
                saveDone(null);
                return;
            }
            new Thread(() -> {
                try {
                    SaveFiles.write(getContentResolver(), uri, z.bytes);
                    saveDone(z.message);
                } catch (java.io.IOException | RuntimeException e) {
                    saveDone("Couldn't write the zip: " + e.getMessage());
                }
            }, "SaveExport").start();
        } else if (request == PICK_IMAGE) {
            if (uri != null && imageFor != null) {
                try {
                    controls.setImage(imageFor, LayoutFiles.readImage(getContentResolver(), uri));
                } catch (java.io.IOException | RuntimeException e) {
                    Toast.makeText(this, "Couldn't use that image: " + e.getMessage(), Toast.LENGTH_LONG).show();
                }
                refresh();
            }
            Runnable after = afterPick;
            imageFor = null;
            afterPick = null;
            if (after != null) after.run();
        } else if ((request == EXPORT_LAYOUT || request == IMPORT_LAYOUT) && uri != null) {
            try {
                if (request == EXPORT_LAYOUT) {
                    LayoutFiles.export(controls, getContentResolver(), uri);
                    Toast.makeText(this, "Layout exported", Toast.LENGTH_SHORT).show();
                } else {
                    LayoutFiles.importFrom(controls, getContentResolver(), uri);
                    controls.saveNow();
                    refresh();
                    Toast.makeText(this, "Layout imported", Toast.LENGTH_SHORT).show();
                }
            } catch (java.io.IOException | RuntimeException e) {
                Toast.makeText(this, (request == EXPORT_LAYOUT ? "Export failed: " : "Import failed: ") + e.getMessage(),
                        Toast.LENGTH_LONG).show();
            }
        }
    }

    @Override
    public void editControl(Controls.Ctl c) {
        new SettingsMenu(this, controls).editControl(c);
    }

    @Override
    public void addButton(int k) {
        new SettingsMenu(this, controls).editCombo(k);
    }
}
