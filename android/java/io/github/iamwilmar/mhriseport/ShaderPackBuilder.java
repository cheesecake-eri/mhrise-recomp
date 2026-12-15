package io.github.iamwilmar.mhriseport;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.RandomAccessFile;
import java.lang.reflect.Method;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.zip.DataFormatException;
import java.util.zip.Inflater;

import me.zhanghai.android.libarchive.Archive;

// The whole shader pack made on the phone from the game's own files (from GOD EATER 3's port), as
// tools/rise_shader_pack.py does on a PC. Rise's files are in re_chunk_000.pak, its patch paks and each DLC's paks
// (Sunbreak's shaders are in its own), stored by name hash and compressed (deflate or zstd). The shaders are found by
// content: a file that starts with "SDF\0" holds NVN programs nearly back to back, each its control section size
// (0x880), its code size, the control section (magic 0x98761234; the stage at +0x714, where its constants start at
// +0x700) and the code. A shader's print is FNV-1a over its code up to its constants, as the runtime prints it. Each
// variant is kept once (variant(): the print carried on over the constants and the control section, as program.cpp's
// pack_variant): RE Engine bakes a material's values into the constants, so one print is many shaders, each its own
// translation. Keeping one per print (~19,000 of the game's ~63,000) left the rest to be translated mid-hunt. They go to <data>/rise_shaders_game.pack, a file of its own: the runtime appends what the game uses to
// rise_shaders.pack while it runs, so two writers never share a file. The warm-up reads rise_shaders.pack first (what
// this player has seen), then this one (program.cpp, warmup_loop).
//
// Only the start of each file is unpacked to look for "SDF\0" (zstd and deflate both give it from their first block);
// an SDF is unpacked whole. zstd through the APK's libarchive, from memory where its build has readOpenMemory, else
// through a small file in the data folder (slower).
final class ShaderPackBuilder {
    private ShaderPackBuilder() {}

    // What the last build did (and that it ran: once by itself). _2: the packs by variant, so the start screen makes the
    // game's pack again once, over the one by print
    static final String MARKER = "shader_pack_built_2.txt";
    private static final int CONTROL = 0x880, CONTROL_MAGIC = 0x98761234, PAK_MAGIC = 0x414B504B /* KPKA */,
            MAX_FILE = 96 << 20, FIRST = 64 << 10;

    interface Progress {
        void at(String what, int percent);

        default boolean cancelled() {
            return false;
        }
    }

    static final class Cancelled extends IOException {
        Cancelled() {
            super("cancelled");
        }
    }

    static final class Entry {
        File pak;
        long offset, packed, size, flags;
    }

    // The paks, in the order they apply (a later one replaces a file an earlier one has): the game's, then its patches,
    // then each DLC's
    static List<File> paks(File data) {
        List<File> out = new ArrayList<>();
        DumpScanner.Result r = DumpScanner.load(data);
        List<File> folders = new ArrayList<>();
        File romfs = r != null && r.romfs != null ? new File(r.romfs) : new File(data, "romfs");
        if (new File(romfs, "re_chunk_000.pak").isFile()) folders.add(romfs);
        if (r != null) for (String dlc : r.dlc.values()) folders.add(new File(dlc));
        for (File folder : folders) {
            String[] names = folder.list((d, n) -> n.toLowerCase(Locale.ROOT).endsWith(".pak"));
            if (names == null) continue;
            Arrays.sort(names);
            List<String> ordered = new ArrayList<>(Arrays.asList(names));
            if (ordered.remove("re_chunk_000.pak")) ordered.add(0, "re_chunk_000.pak");
            for (String n : ordered) out.add(new File(folder, n));
        }
        return out;
    }

    // Once by itself (the start screen): when the game files are found and it never ran
    static boolean wanted(File data) {
        if (new File(data, MARKER).exists()) return false;
        for (File p : paks(data))
            if (p.getName().equals("re_chunk_000.pak")) return true;
        return false;
    }

    /** Builds the game's pack; returns what it did, in words (also written to the marker, as a skip or a failure is:
     *  the start screen asks once) */
    static String build(File data, Progress progress) throws IOException {
        try {
            return make(data, progress);
        } catch (Cancelled e) {
            writeMarker(data, "skipped (make it in Settings -> Memory and shaders)");
            throw e;
        } catch (IOException | RuntimeException e) {
            writeMarker(data, "failed: " + e.getMessage());
            throw e instanceof IOException ? (IOException) e : new IOException(e.toString(), e);
        }
    }

    private static String make(File data, Progress progress) throws IOException {
        List<File> paks = paks(data);
        boolean game = false;
        for (File p : paks) game |= p.getName().equals("re_chunk_000.pak");
        if (!game) throw new IOException("the game files (re_chunk_000.pak) aren't set yet");
        long start = System.currentTimeMillis();
        progress.at("Reading the archives' lists", 0);
        Map<Long, Entry> files = new LinkedHashMap<>();
        for (File pak : paks) {
            if (progress.cancelled()) throw new Cancelled();
            try {
                read(pak, files);
            } catch (IOException e) {
                // (an encrypted or unknown pak: its files are left out)
            }
        }
        List<Entry> todo = new ArrayList<>();
        for (Entry e : files.values())
            if (e.size >= 8 + CONTROL && e.size <= MAX_FILE && e.packed <= MAX_FILE && (e.flags & 0x00ff0070L) == 0
                    && (e.flags & 15) <= 2)
                todo.add(e);
        todo.sort((a, b) -> a.pak != b.pak ? a.pak.getPath().compareTo(b.pak.getPath()) : Long.compare(a.offset, b.offset));
        File pack = new File(data, ShaderPack.GAME + ".build");
        File temp = new File(data, ShaderPack.GAME + ".part");
        Set<Long> seen = new HashSet<>(), prints = new HashSet<>();
        int count = 0, sdf = 0, programs = 0, computes = 0, unreadable = 0;
        int[] byStage = new int[6];  // the control section's stage (+0x714): 0 vertex, 1 pixel, 2-3 tessellation, 4 geometry, 5 compute
        Set<Long> controls = new HashSet<>();  // distinct control sections: how Peanuts counts (it keys on the control's hash)
        Inflater inflater = new Inflater(true);
        ByteBuffer packed = null;
        RandomAccessFile in = null;
        File open = null;
        int lastPercent = -1;
        try (RandomAccessFile out = new RandomAccessFile(pack, "rw")) {
            out.setLength(0);
            out.write(new byte[] {'R', 'S', 'P', 'K', 1, 0, 0, 0, 0, 0, 0, 0});
            for (int i = 0; i < todo.size(); i++) {
                Entry e = todo.get(i);
                int percent = (int) ((long) i * 100 / Math.max(1, todo.size()));
                if (percent != lastPercent || (i & 1023) == 0) {
                    if (progress.cancelled()) throw new Cancelled();
                    lastPercent = percent;
                    progress.at(String.format(Locale.ROOT, "%s: %d shaders in %d SDF files", e.pak.getName(), count, sdf),
                            percent);
                }
                if (e.pak != open) {
                    if (in != null) in.close();
                    in = new RandomAccessFile(e.pak, "r");
                    open = e.pak;
                }
                byte[] head;
                try {
                    head = unpack(in, e, 4, inflater, temp);
                } catch (IOException | RuntimeException err) {
                    unreadable++;
                    continue;
                }
                if (head.length < 4 || head[0] != 'S' || head[1] != 'D' || head[2] != 'F' || head[3] != 0) continue;
                byte[] whole;
                try {
                    whole = unpack(in, e, (int) e.size, inflater, temp);
                } catch (IOException | RuntimeException | OutOfMemoryError err) {
                    unreadable++;
                    continue;
                }
                sdf++;
                ByteBuffer b = ByteBuffer.wrap(whole).order(ByteOrder.LITTLE_ENDIAN);
                for (int at = 8; at + CONTROL <= whole.length; at += 4) {
                    if (b.getInt(at) != CONTROL_MAGIC || b.getInt(at - 8) != CONTROL) continue;
                    long codeSize = b.getInt(at - 4) & 0xFFFFFFFFL;
                    long end = at + CONTROL + codeSize;
                    if (end > whole.length) continue;
                    programs++;
                    {
                        long c = 0xcbf29ce484222325L;
                        for (int k = 0; k < CONTROL; k++) c = (c ^ (whole[at + k] & 0xFF)) * 0x100000001b3L;
                        controls.add(c);
                    }
                    int stage = b.getInt(at + 0x714);
                    long begin = b.getInt(at + 0x700) & 0xFFFFFFFFL;
                    if (begin == 0 || begin > codeSize || stage < 0 || stage > 5) continue;
                    long h = 0xcbf29ce484222325L;
                    int code = at + CONTROL;
                    for (int k = 0; k < begin; k++) h = (h ^ (whole[code + k] & 0xFF)) * 0x100000001b3L;
                    if (h == 0) continue;
                    prints.add(h);
                    if (!seen.add(variant(h, whole, at, code, (int) codeSize))) continue;
                    ByteBuffer entry = ByteBuffer.allocate(16).order(ByteOrder.LITTLE_ENDIAN);
                    entry.putLong(h).putInt(stage).putInt((int) codeSize);
                    out.write(entry.array());
                    out.write(whole, at, (int) (CONTROL + codeSize));
                    count++;
                    byStage[stage]++;
                    if (stage == 5) computes++;
                }
            }
            ByteBuffer c = ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putInt(0, count);
            out.seek(8);
            out.write(c.array());
        } catch (IOException | RuntimeException e) {
            pack.delete();
            throw e;
        } finally {
            inflater.end();
            if (in != null) in.close();
            temp.delete();
        }
        if (count == 0) {
            pack.delete();
            throw new IOException("no shaders found in the game files" + (unreadable > 0 ? " (" + unreadable + " files couldn't be read)" : ""));
        }
        Files.move(pack.toPath(), new File(data, ShaderPack.GAME).toPath(), StandardCopyOption.REPLACE_EXISTING);
        ShaderPack.cacheFile(data, ShaderPack.DONE).delete();  // (the warm-up looks at the packs again)
        // (To check it found them all: the game's own count is about 2,685 SDF files, and ~63,000 shaders by control and
        // code: 30,233 vertex, 21,475 pixel and 11,271 compute)
        String said = String.format(Locale.ROOT, "%d shaders (%d vertex, %d pixel, %d compute, %d geometry, %d tessellation) "
                        + "of %d different codes, from %d SDF files in %d paks (%d programs read, %d distinct control sections), %.0f s",
                count, byStage[0], byStage[1], byStage[5], byStage[4], byStage[2] + byStage[3], prints.size(), sdf, paks.size(),
                programs, controls.size(), (System.currentTimeMillis() - start) / 1000.0)
                + (unreadable > 0 ? ", " + unreadable + " files that couldn't be read" : "");
        writeMarker(data, said);
        return said;
    }

    // A shader's variant (program.cpp's pack_variant): FNV-1a from its print over its constants (code[begin, end), the
    // control section's +0x700 and +0x704) and then the control section. `control`: where it starts in `b`, its code right
    // after it, `codeSize` long.
    static long variant(long print, byte[] b, int control, int codeStart, int codeSize) {
        ByteBuffer c = ByteBuffer.wrap(b).order(ByteOrder.LITTLE_ENDIAN);
        long begin = c.getInt(control + 0x700) & 0xFFFFFFFFL, end = c.getInt(control + 0x704) & 0xFFFFFFFFL;
        long h = print;
        if (end > begin && begin < codeSize)
            for (long k = begin, stop = Math.min(end, codeSize); k < stop; k++) h = (h ^ (b[codeStart + (int) k] & 0xFF)) * 0x100000001b3L;
        for (int k = 0; k < CONTROL; k++) h = (h ^ (b[control + k] & 0xFF)) * 0x100000001b3L;
        return h;
    }

    private static void writeMarker(File data, String text) {
        try (FileOutputStream f = new FileOutputStream(new File(data, MARKER))) {
            f.write((text + "\n").getBytes(java.nio.charset.StandardCharsets.UTF_8));
        } catch (IOException ignored) {
        }
    }

    // One pak's index (RE Engine KPKA: version 4 with 48-byte rows, version 2 with 24-byte ones)
    static void read(File pak, Map<Long, Entry> into) throws IOException {
        try (RandomAccessFile f = new RandomAccessFile(pak, "r")) {
            byte[] head = new byte[16];
            f.readFully(head);
            ByteBuffer h = ByteBuffer.wrap(head).order(ByteOrder.LITTLE_ENDIAN);
            if (h.getInt(0) != PAK_MAGIC) throw new IOException(pak.getName() + " isn't a pak");
            int major = head[4] & 0xFF, features = h.getShort(6) & 0xFFFF;
            long count = h.getInt(8) & 0xFFFFFFFFL;
            if ((features & 8) != 0) throw new IOException(pak.getName() + ": encrypted index");
            int row = major == 4 ? 48 : major == 2 ? 24 : 0;
            if (row == 0 || 16 + row * count > f.length()) throw new IOException(pak.getName() + ": unknown pak");
            byte[] table = new byte[(int) (row * count)];
            f.readFully(table);
            ByteBuffer t = ByteBuffer.wrap(table).order(ByteOrder.LITTLE_ENDIAN);
            long length = f.length();
            for (int k = 0; k < count; k++) {
                int at = k * row;
                Entry e = new Entry();
                e.pak = pak;
                long hash;
                if (major == 4) {
                    hash = (t.getInt(at) & 0xFFFFFFFFL) | ((long) t.getInt(at + 4) << 32);
                    e.offset = t.getLong(at + 8);
                    e.packed = t.getLong(at + 16);
                    e.size = t.getLong(at + 24);
                    e.flags = t.getLong(at + 32);
                } else {
                    e.offset = t.getLong(at);
                    e.size = e.packed = t.getLong(at + 8);
                    hash = (t.getInt(at + 16) & 0xFFFFFFFFL) | ((long) t.getInt(at + 20) << 32);
                }
                if (e.offset < 0 || e.packed < 0 || e.offset + e.packed > length) continue;
                into.put(hash, e);
            }
        }
    }

    // The first `want` bytes of an entry, unpacked (fewer if it's shorter)
    private static byte[] unpack(RandomAccessFile in, Entry e, int want, Inflater inflater, File temp) throws IOException {
        int method = (int) (e.flags & 15);
        want = (int) Math.min(want, e.size);
        if (method == 0) {
            byte[] out = new byte[want];
            in.seek(e.offset);
            in.readFully(out);
            return out;
        }
        // Only the start of the packed bytes for the start of the file (a texture is megabytes); all if that isn't enough
        long[] tries = want < e.size ? new long[] {Math.min(FIRST, e.packed), Math.min(1 << 20, e.packed), e.packed}
                                     : new long[] {e.packed};
        byte[] last = new byte[0];
        for (long n : tries) {
            byte[] src = new byte[(int) n];
            in.seek(e.offset);
            in.readFully(src);
            byte[] out = method == 1 ? inflate(src, want, inflater) : zstd(src, want, temp);
            if (out.length >= want) return out;
            last = out;
            if (n == e.packed) break;
        }
        if (want < e.size) return last;
        throw new IOException("damaged entry");
    }

    private static byte[] inflate(byte[] src, int want, Inflater inflater) {
        inflater.reset();
        inflater.setInput(src);
        byte[] out = new byte[want];
        int got = 0;
        try {
            while (got < want) {
                int n = inflater.inflate(out, got, want - got);
                if (n == 0 && (inflater.finished() || inflater.needsInput() || inflater.needsDictionary())) break;
                got += n;
            }
        } catch (DataFormatException ignored) {
            // (what came before the bad part)
        }
        return got == want ? out : Arrays.copyOf(out, got);
    }

    // libarchive's Archive.readOpenMemory, where the APK's build has it (null: through a file instead)
    private static final Method OPEN_MEMORY;

    static {
        Method m = null;
        try {
            m = Archive.class.getMethod("readOpenMemory", long.class, ByteBuffer.class);
        } catch (NoSuchMethodException | RuntimeException | LinkageError ignored) {
        }
        OPEN_MEMORY = m;
    }

    private static byte[] zstd(byte[] src, int want, File temp) throws IOException {
        if (OPEN_MEMORY == null) {
            try (FileOutputStream f = new FileOutputStream(temp)) {
                f.write(src);
            }
            try {
                return ModArchive.zstdPrefix(temp, want);
            } catch (IOException | RuntimeException e) {
                return new byte[0];  // (a frame cut short before `want` bytes)
            }
        }
        ByteBuffer input = ByteBuffer.allocateDirect(src.length);
        input.put(src).flip();
        ByteBuffer out = ByteBuffer.allocateDirect(want);
        long a = Archive.readNew();
        try {
            Archive.readSupportFormatRaw(a);
            Archive.readSupportFilterAll(a);
            try {
                OPEN_MEMORY.invoke(null, a, input);
            } catch (ReflectiveOperationException e) {
                throw new IOException("zstd: " + e.getCause());
            }
            if (Archive.readNextHeader(a) == 0) return new byte[0];
            while (out.hasRemaining()) {
                int before = out.position();
                try {
                    Archive.readData(a, out);
                } catch (Exception err) {
                    break;  // (a frame cut short: what came before it)
                }
                if (out.position() == before) break;
            }
        } catch (IOException err) {
            throw err;
        } catch (Exception err) {
            // (libarchive's own exception type: what was read so far)
        } finally {
            Archive.free(a);
        }
        out.flip();
        byte[] bytes = new byte[out.remaining()];
        out.get(bytes);
        return bytes;
    }
}
