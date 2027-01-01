package io.github.iamwilmar.mhriseport;

import android.content.ContentResolver;
import android.net.Uri;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.io.RandomAccessFile;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.StandardCopyOption;
import java.util.HashSet;
import java.util.Locale;
import java.util.Set;
import java.util.zip.ZipEntry;
import java.util.zip.ZipInputStream;
import java.util.zip.ZipOutputStream;

// The shader packs and the caches they go with (runtime/src/nnsdk/nvn/program.cpp, record_shader and warmup_loop):
// <data>/rise_shaders.pack is the game's shaders in the "RSPK" format (version 1 and the count, then per shader its print
// (8 bytes), stage (4: 5 is compute), code size (4), the 0x880-byte control section and the code), one per variant (the
// print, its constants and control section: variantAt). The runtime adds each
// shader the game uses; tools/rise_shader_pack.py makes one from the game's files on a PC, and ShaderPackBuilder makes
// rise_shaders_game.pack with every one of them on the phone. Settings → Memory and shaders:
//  - import a .pack, or a zip with one (merged into the one here, each shader once) and, in a zip this exported, the
//    translated shaders (spirv.bin) and the pipeline lists (pipelines_estado.bin, pipelines_recent.bin), which replace
//    these. A spirv.bin from another build of the runtime is emptied by it at the next start (the packs then build it
//    again in the background); the pipeline lists work with any.
//  - export all of that as one zip, to keep or give to another phone.
final class ShaderPack {
    private ShaderPack() {}

    static final String NAME = "rise_shaders.pack", DONE = "spirv_warm.done";
    // Every shader of the game, made on the phone from its files (ShaderPackBuilder); the warm-up reads it after NAME
    static final String GAME = "rise_shaders_game.pack";
    // What an export carries besides the pack. Not pipelines.bin: that is the driver's own cache, of no use to another.
    static final String[] CACHES = {"spirv.bin", "pipelines_estado.bin", "pipelines_recent.bin"};
    private static final int CONTROL = 0x880, WARM_MIN = 8 << 10;  // (as the warm-up: computes from 8 KB)

    // spirv.bin and spirv_warm.done live in the app's own storage (<files>/shader_cache, as the runtime's spirv_cache_dir in
    // program.cpp), not in the shared data folder, unless <data>/spirv_cache_in_data_folder says otherwise. Set once by the
    // activities (init); without it everything is in the data folder, where earlier builds kept them.
    private static File appFiles;
    static final String IN_DATA = "spirv_cache_in_data_folder";

    static void init(android.content.Context c) {
        appFiles = c.getFilesDir();
    }

    static File privateCacheDir() {
        return appFiles != null ? new File(appFiles, "shader_cache") : null;
    }

    private static boolean inPrivate(File data) {
        return appFiles != null && !new File(data, IN_DATA).exists();
    }

    // Where `name` (spirv.bin or spirv_warm.done) is: the app's storage, or the data folder if it is still only there (before
    // the first start of a build that moves it) or that is where it is kept
    static File cacheFile(File data, String name) {
        if (!inPrivate(data)) return new File(data, name);
        File mine = new File(privateCacheDir(), name), old = new File(data, name);
        return !mine.exists() && old.exists() ? old : mine;
    }

    // A file to write: where the runtime will look for it
    private static File cacheTarget(File data, String name) {
        File dir = inPrivate(data) ? privateCacheDir() : data;
        dir.mkdirs();
        return new File(dir, name);
    }

    static long cacheBytes(File data) {
        long bytes = 0;
        for (File dir : new File[] {privateCacheDir(), data}) {
            if (dir == null) continue;
            for (String name : new String[] {"spirv.bin", "spirv.bin.prev"}) {  // (.prev: the previous translator's, kept
                File f = new File(dir, name);                                     // until this one has redone it)
                if (f.isFile()) bytes += f.length();
            }
        }
        return bytes;
    }

    // Settings → Clear the SPIR-V cache: the translations and the list of what the warm-up put in them, wherever they are.
    // They are made again as the shaders are used, or by the shader preparation at the next start.
    static void clearCache(File data) {
        for (File dir : new File[] {privateCacheDir(), data}) {
            if (dir == null) continue;
            new File(dir, "spirv.bin").delete();
            new File(dir, "spirv.bin.moving").delete();
            new File(dir, "spirv.bin.prev").delete();
            new File(dir, DONE).delete();
            for (String warm : new String[] {"spirv_warm.bad", "spirv_warm.inflight", "spirv_warm.suspect", "spirv_warm.kills",
                                             "spirv_warm.translator"})
                new File(dir, warm).delete();
        }
    }

    static final class Info {
        int shaders, computes, warm;  // warm: the computes the warm-up builds by default
        long bytes;
    }

    // What a pack holds; null if it isn't a whole pack this runtime reads
    static Info read(File pack) {
        try (RandomAccessFile f = new RandomAccessFile(pack, "r")) {
            long length = f.length();
            byte[] head = new byte[16];
            if (length < 12) return null;
            f.readFully(head, 0, 12);
            ByteBuffer b = ByteBuffer.wrap(head).order(ByteOrder.LITTLE_ENDIAN);
            if (!new String(head, 0, 4, StandardCharsets.US_ASCII).equals("RSPK") || b.getInt(4) != 1) return null;
            long count = b.getInt(8) & 0xFFFFFFFFL;
            Info info = new Info();
            long at = 12;
            for (long k = 0; k < count; k++) {
                if (at + 16 > length) return null;
                f.seek(at);
                f.readFully(head);
                int stage = b.getInt(8);
                long size = b.getInt(12) & 0xFFFFFFFFL;
                at += 16 + CONTROL + size;
                if (stage < 0 || stage > 5 || at > length) return null;
                info.shaders++;
                if (stage == 5) {
                    info.computes++;
                    if (size >= WARM_MIN) info.warm++;
                }
            }
            info.bytes = length;
            // (the runtime may be appending one right now: what's past the count is that one)
            return info;
        } catch (IOException e) {
            return null;
        }
    }

    static Info installed(File data) {
        File pack = new File(data, NAME);
        return pack.isFile() ? read(pack) : null;
    }

    // How many of the pack's shaders earlier sessions already built
    static long done(File data) {
        return Math.max(0, cacheFile(data, DONE).length() / 8 - 1);  // (its first 8 bytes: the header, program.cpp's kDoneMagic)
    }

    static String describe(Info i) {
        return String.format(Locale.ROOT, "%d shaders (%.1f MB)", i.shaders, i.bytes / 1048576.0);
    }

    // The variant of the entry at `at` (its 16-byte header, control section and code): one per pack, as the runtime keeps
    // them (program.cpp's pack_variant, ShaderPackBuilder.variant)
    private static long variantAt(RandomAccessFile f, long at, long print, long size) throws IOException {
        byte[] control = new byte[CONTROL];
        f.seek(at + 16);
        f.readFully(control);
        ByteBuffer c = ByteBuffer.wrap(control).order(ByteOrder.LITTLE_ENDIAN);
        long begin = c.getInt(0x700) & 0xFFFFFFFFL, end = Math.min(c.getInt(0x704) & 0xFFFFFFFFL, size);
        byte[] constants = new byte[0];
        if (end > begin) {
            constants = new byte[(int) (end - begin)];
            f.seek(at + 16 + CONTROL + begin);
            f.readFully(constants);
        }
        long h = print;
        for (byte x : constants) h = (h ^ (x & 0xFF)) * 0x100000001b3L;
        for (byte x : control) h = (h ^ (x & 0xFF)) * 0x100000001b3L;
        return h;
    }

    // The variants in a pack
    private static Set<Long> variants(File pack) throws IOException {
        Set<Long> out = new HashSet<>();
        try (RandomAccessFile f = new RandomAccessFile(pack, "r")) {
            byte[] head = new byte[16];
            ByteBuffer b = ByteBuffer.wrap(head).order(ByteOrder.LITTLE_ENDIAN);
            f.readFully(head, 0, 12);
            long count = b.getInt(8) & 0xFFFFFFFFL, at = 12;
            for (long k = 0; k < count; k++) {
                f.seek(at);
                f.readFully(head);
                long size = b.getInt(12) & 0xFFFFFFFFL;
                out.add(variantAt(f, at, b.getLong(0), size));
                at += 16 + CONTROL + size;
            }
        }
        return out;
    }

    // `from`'s shaders that `into` lacks, added to it (the count in its header goes up); how many
    private static int merge(File from, File into) throws IOException {
        if (!into.isFile()) {
            Files.copy(from.toPath(), into.toPath(), StandardCopyOption.REPLACE_EXISTING);
            Info i = read(into);
            return i != null ? i.shaders : 0;
        }
        Set<Long> have = variants(into);
        int added = 0;
        try (RandomAccessFile in = new RandomAccessFile(from, "r"); RandomAccessFile out = new RandomAccessFile(into, "rw")) {
            byte[] head = new byte[16];
            ByteBuffer b = ByteBuffer.wrap(head).order(ByteOrder.LITTLE_ENDIAN);
            in.readFully(head, 0, 12);
            long count = b.getInt(8) & 0xFFFFFFFFL, at = 12;
            byte[] countBytes = new byte[4];
            out.seek(8);
            out.readFully(countBytes);
            long total = ByteBuffer.wrap(countBytes).order(ByteOrder.LITTLE_ENDIAN).getInt(0) & 0xFFFFFFFFL;
            long end = 12;  // the end of `into`'s own shaders
            for (long k = 0; k < total; k++) {
                out.seek(end + 12);
                out.readFully(countBytes);
                end += 16 + CONTROL + (ByteBuffer.wrap(countBytes).order(ByteOrder.LITTLE_ENDIAN).getInt(0) & 0xFFFFFFFFL);
            }
            out.setLength(end);
            for (long k = 0; k < count; k++) {
                in.seek(at);
                in.readFully(head);
                long size = b.getInt(12) & 0xFFFFFFFFL;
                int length = (int) (16 + CONTROL + size);
                if (have.add(variantAt(in, at, b.getLong(0), size))) {
                    byte[] entry = new byte[length];
                    in.seek(at);
                    in.readFully(entry);
                    out.seek(end);
                    out.write(entry);
                    end += length;
                    added++;
                    total++;
                }
                at += length;
            }
            ByteBuffer c = ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putInt(0, (int) total);
            out.seek(8);
            out.write(c.array());
        }
        return added;
    }

    // The picked file: a .pack, or a zip with one and maybe the caches
    static String install(ContentResolver cr, Uri uri, File data) throws IOException {
        File temp = new File(data, NAME + ".import");
        int caches = 0;
        boolean havePack = false;
        try (InputStream raw = cr.openInputStream(uri)) {
            if (raw == null) throw new IOException("can't open the file");
            InputStream in = new BufferedInputStream(raw);
            in.mark(4);
            byte[] magic = new byte[4];
            int n = in.read(magic);
            in.reset();
            if (n == 4 && magic[0] == 'P' && magic[1] == 'K') {
                ZipInputStream zip = new ZipInputStream(in);
                ZipEntry e;
                while ((e = zip.getNextEntry()) != null) {
                    if (e.isDirectory()) continue;
                    String name = new File(e.getName()).getName();
                    if (name.toLowerCase(Locale.ROOT).endsWith(".pack")) {
                        Files.copy(zip, temp.toPath(), StandardCopyOption.REPLACE_EXISTING);
                        havePack = true;
                        continue;
                    }
                    for (String cache : CACHES) {
                        if (!cache.equals(name)) continue;
                        boolean spirv = cache.equals("spirv.bin");
                        File target = spirv ? cacheTarget(data, cache) : new File(data, cache);
                        File part = new File(target.getParentFile(), cache + ".import");
                        Files.copy(zip, part.toPath(), StandardCopyOption.REPLACE_EXISTING);
                        Files.move(part.toPath(), target.toPath(), StandardCopyOption.REPLACE_EXISTING);
                        if (spirv) {  // (the replaced one is the one the runtime will use; a copy left in the other place would be moved over it)
                            File other = new File(data, cache);
                            if (!other.equals(target)) other.delete();
                            cacheFile(data, DONE).delete();  // (what the warm-up did went with the old one)
                        }
                        caches++;
                    }
                }
            } else {
                Files.copy(in, temp.toPath(), StandardCopyOption.REPLACE_EXISTING);
                havePack = true;
            }
        }
        String out = "";
        if (havePack) {
            Info info = read(temp);
            if (info == null) {
                temp.delete();
                if (caches == 0) throw new IOException("not a shader pack (make one with tools/rise_shader_pack.py, or Make it from the game files)");
            } else {
                int added = merge(temp, new File(data, NAME));
                temp.delete();
                if (added > 0) cacheFile(data, DONE).delete();  // (the warm-up looks at the pack again)
                out = String.format(Locale.ROOT, "%d new shaders in the pack", added);
            }
        }
        if (caches > 0) out += (out.isEmpty() ? "" : ", ") + caches + " caches replaced";
        if (out.isEmpty()) throw new IOException("nothing for the shader pack in that zip");
        return out + ". Used from the next start.";
    }

    // The pack and the caches, as one zip
    static String export(ContentResolver cr, Uri uri, File data) throws IOException {
        int files = 0;
        long bytes = 0;
        try (OutputStream raw = cr.openOutputStream(uri)) {
            if (raw == null) throw new IOException("can't write there");
            ZipOutputStream zip = new ZipOutputStream(new BufferedOutputStream(raw));
            String[] names = new String[CACHES.length + 1];
            names[0] = NAME;
            System.arraycopy(CACHES, 0, names, 1, CACHES.length);
            byte[] buf = new byte[1 << 16];
            for (String name : names) {
                File f = name.equals("spirv.bin") ? cacheFile(data, name) : new File(data, name);
                if (!f.isFile()) continue;
                zip.putNextEntry(new ZipEntry(name));
                try (InputStream in = new FileInputStream(f)) {
                    for (int n; (n = in.read(buf)) > 0; ) zip.write(buf, 0, n);
                }
                zip.closeEntry();
                files++;
                bytes += f.length();
            }
            zip.finish();
            zip.flush();
        }
        if (files == 0) throw new IOException("nothing to export yet: play a little first");
        return String.format(Locale.ROOT, "%d files exported (%.1f MB)", files, bytes / 1048576.0);
    }

    static boolean remove(File data) {
        cacheFile(data, DONE).delete();
        boolean game = new File(data, GAME).delete();
        return new File(data, NAME).delete() || game;
    }
}
