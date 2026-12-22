package io.github.iamwilmar.mhriseport;

import android.content.Context;
import android.content.res.AssetManager;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.util.Arrays;

// Lua libraries that PC mods need and that come with the app (assets/lua, a Lua build only): yun-wulian's yun_modules
// (github.com/yun-wulian/yun_modules), which Valor Long Sword and other moveset mods require as
// "yunwulian.yun_modules". They're copied into <app files>/reframework/lib, which the Lua runtime searches after every
// mod's own reframework/autorun (tdb_lua.cpp): a newer copy a mod brings is used instead. Each start, only what
// changed is written.
final class BuiltInLua {
    private BuiltInLua() {}

    static void install(Context c) {
        if (!GameActivity.luaBuild(c)) return;
        File lib = new File(new File(c.getFilesDir(), "reframework"), "lib");
        try {
            copy(c.getAssets(), "lua", lib);
        } catch (IOException e) {
            android.util.Log.w("MHRisePort", "built-in Lua libraries: " + e);
        }
    }

    private static void copy(AssetManager assets, String from, File to) throws IOException {
        String[] names = assets.list(from);
        if (names == null || names.length == 0) {  // a file
            byte[] bytes;
            try (InputStream in = assets.open(from)) {
                ByteArrayOutputStream out = new ByteArrayOutputStream();
                byte[] buf = new byte[16384];
                for (int n; (n = in.read(buf)) > 0; ) out.write(buf, 0, n);
                bytes = out.toByteArray();
            }
            if (to.isFile() && to.length() == bytes.length && Arrays.equals(Files.readAllBytes(to.toPath()), bytes)) return;
            File parent = to.getParentFile();
            if (parent != null && !parent.isDirectory() && !parent.mkdirs()) throw new IOException("can't make " + parent);
            File part = new File(to.getPath() + ".part");
            try (FileOutputStream out = new FileOutputStream(part)) {
                out.write(bytes);
            }
            if (!part.renameTo(to)) throw new IOException("can't write " + to);
            return;
        }
        for (String n : names) copy(assets, from + "/" + n, new File(to, n));
    }
}
