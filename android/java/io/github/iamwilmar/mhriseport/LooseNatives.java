package io.github.iamwilmar.mhriseport;

import java.io.File;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.TreeMap;

// A loose natives folder, as FirstNatives gives the PC game: <data folder>/natives, with files dropped in as they come,
// Switch ones (natives/NSW/...) and PC ones (natives/STM/...) alike, picked up each time the game starts (SetupActivity).
// The idea is from a modified 1.0.138 APK that mirrored the Switch files only; here both kinds work:
//   - Switch files are mirrored into the mod "00 Loose natives (Switch)" (romfs/natives/NSW/...), only what changed is
//     copied and what was removed goes, by a manifest of sizes and dates.
//   - PC files go through the same conversion as a PC mod added in Settings (PcLooseMod), into "00 Loose natives (PC)",
//     redone only when the set of files changed (one conversion of a big tree takes a while: the overlay of the
//     start-up dialog says how far it is).
// A file with neither NSW nor STM above it (natives/enemy/...) is taken as a Switch one. Either mod can be turned off in
// Settings → Mods like any other ('#'); then it's left alone.
final class LooseNatives {
    static final String SWITCH_MOD = "00 Loose natives (Switch)";
    static final String PC_MOD = "00 Loose natives (PC)";
    private static final String MANIFEST = ".loose-natives.manifest";
    private static final String PC_SIGNATURE = ".loose-natives-pc.sig";

    private LooseNatives() {}

    // The natives folder in the data folder, whatever its capitals; null when there's none
    static File source(File data) {
        for (String n : new String[] {"natives", "Natives", "NATIVES", "NativeS", "nativeS"}) {
            File f = new File(data, n);
            if (f.isDirectory()) return f;
        }
        File[] all = data.listFiles(File::isDirectory);
        if (all != null)
            for (File f : all)
                if (f.getName().equalsIgnoreCase("natives")) return f;
        return null;
    }

    // What it did, for a toast (null: nothing to say). Throws only on a real failure; the game still starts then.
    static String sync(File data) throws IOException {
        File source = source(data);
        File mods = ModFiles.modsDir(data);
        Map<String, File> nsw = new TreeMap<>(), stm = new TreeMap<>();
        if (source != null) collect(source, "", nsw, stm);
        List<String> said = new ArrayList<>();
        String a = syncSwitch(mods, nsw);
        if (a != null) said.add(a);
        String b = syncPc(data, mods, stm);
        if (b != null) said.add(b);
        return said.isEmpty() ? null : "Loose natives: " + String.join("; ", said);
    }

    // Every file under dir, by its path from the natives folder, sorted into Switch (path under natives/NSW) and PC
    // (the path under natives/STM)
    private static void collect(File dir, String prefix, Map<String, File> nsw, Map<String, File> stm) {
        File[] files = dir.listFiles();
        if (files == null) return;
        Arrays.sort(files, (x, y) -> x.getName().compareToIgnoreCase(y.getName()));
        for (File f : files) {
            String name = f.getName();
            if (name.startsWith(".") || name.equalsIgnoreCase("desktop.ini") || name.equalsIgnoreCase("Thumbs.db")) continue;
            String rel = prefix + name;
            if (f.isDirectory()) {
                collect(f, rel + "/", nsw, stm);
                continue;
            }
            if (!f.isFile()) continue;
            String lower = rel.toLowerCase(Locale.ROOT);
            if (lower.startsWith("stm/")) stm.put(rel.substring(4), f);
            else if (lower.startsWith("nsw/")) nsw.put(rel.substring(4), f);
            else nsw.put(rel, f);
        }
    }

    // The mod folder of that name, on ("X") or turned off ("#X"); null when neither is there
    private static File existing(File mods, String name) {
        File on = new File(mods, name), off = new File(mods, "#" + name);
        return on.isDirectory() ? on : off.isDirectory() ? off : null;
    }

    private static String syncSwitch(File mods, Map<String, File> files) throws IOException {
        File mod = existing(mods, SWITCH_MOD);
        if (files.isEmpty()) {
            if (mod == null) return null;
            if (mod.getName().startsWith("#")) return null;  // (off: left as it is)
            ModFiles.deleteTree(mod);
            return "Switch files gone, their mod removed";
        }
        if (mod != null && mod.getName().startsWith("#")) return null;
        if (mod == null) mod = new File(mods, SWITCH_MOD);
        File root = new File(mod, "romfs/natives/NSW");
        Files.createDirectories(root.toPath());
        File manifestFile = new File(mod, MANIFEST);
        Map<String, String> before = readManifest(manifestFile), after = new LinkedHashMap<>();
        int copied = 0, kept = 0, removed = 0;
        for (Map.Entry<String, File> e : files.entrySet()) {
            File src = e.getValue();
            String stamp = src.length() + ":" + src.lastModified();
            after.put(e.getKey(), stamp);
            File dest = new File(root, e.getKey());
            if (stamp.equals(before.get(e.getKey())) && dest.isFile() && dest.length() == src.length()) {
                kept++;
                continue;
            }
            Files.createDirectories(dest.getParentFile().toPath());
            Files.copy(src.toPath(), dest.toPath(), StandardCopyOption.REPLACE_EXISTING);
            copied++;
        }
        for (String old : before.keySet()) {
            if (after.containsKey(old)) continue;
            File gone = new File(root, old);
            if (gone.isFile() && gone.delete()) removed++;
            prune(gone.getParentFile(), root);
        }
        writeManifest(manifestFile, after);
        if (copied == 0 && removed == 0) return null;
        return copied + " Switch file" + (copied == 1 ? "" : "s") + " copied" + (removed > 0 ? ", " + removed + " removed" : "")
                + " (" + (kept + copied) + " in all)";
    }

    private static String syncPc(File data, File mods, Map<String, File> files) throws IOException {
        File mod = existing(mods, PC_MOD);
        if (mod != null && mod.getName().startsWith("#")) return null;  // (off: left as it is)
        File signatureFile = new File(mods, PC_SIGNATURE);
        StringBuilder sig = new StringBuilder();
        for (Map.Entry<String, File> e : files.entrySet())
            sig.append(e.getKey()).append('\t').append(e.getValue().length()).append(':')
                    .append(e.getValue().lastModified()).append('\n');
        String now = sig.toString();
        String was = signatureFile.isFile() ? new String(Files.readAllBytes(signatureFile.toPath()), StandardCharsets.UTF_8) : null;
        if (now.equals(was) && (files.isEmpty() || mod != null)) return null;
        if (mod != null) ModFiles.deleteTree(mod);
        if (files.isEmpty()) {
            Files.deleteIfExists(signatureFile.toPath());
            return mod != null ? "PC files gone, their mod removed" : null;
        }
        // (copies, under the mods folder: the conversion may rename or move what it's given)
        File work = Files.createTempDirectory(mods.toPath(), ".loose-").toFile();
        try {
            Map<String, File> input = new LinkedHashMap<>();
            int n = 0;
            for (Map.Entry<String, File> e : files.entrySet()) {
                if (n % 50 == 0)
                    ModFiles.step("Copying the loose PC files: " + n + " of " + files.size(), 2 + 10 * n / files.size(),
                            "LOOSE PC " + n + "/" + files.size());
                File copy = new File(work, "in/" + (n++));
                Files.createDirectories(copy.getParentFile().toPath());
                Files.copy(e.getValue().toPath(), copy.toPath());
                input.put("natives/STM/" + e.getKey(), copy);
            }
            File own = new File(work, "convert");
            Files.createDirectories(own.toPath());
            String result;
            try {
                result = ModFiles.installUnpacked(input, PC_MOD, data, own, null);
            } catch (IOException e) {
                Files.deleteIfExists(signatureFile.toPath());  // (tried again at the next start)
                throw new IOException("the PC files couldn't be converted: " + e.getMessage(), e);
            }
            Files.write(signatureFile.toPath(), now.getBytes(StandardCharsets.UTF_8));
            return "PC files converted, " + result;
        } finally {
            ModFiles.deleteTree(work);
        }
    }

    private static void prune(File dir, File root) {
        while (dir != null && !dir.equals(root)) {
            String[] left = dir.list();
            if (left == null || left.length > 0 || !dir.delete()) return;
            dir = dir.getParentFile();
        }
    }

    private static Map<String, String> readManifest(File f) {
        Map<String, String> out = new LinkedHashMap<>();
        if (!f.isFile()) return out;
        try {
            for (String line : Files.readAllLines(f.toPath(), StandardCharsets.UTF_8)) {
                int tab = line.lastIndexOf('\t');
                if (tab > 0) out.put(line.substring(0, tab), line.substring(tab + 1));
            }
        } catch (IOException ignored) {
            out.clear();  // (all copied again)
        }
        return out;
    }

    private static void writeManifest(File f, Map<String, String> entries) throws IOException {
        StringBuilder b = new StringBuilder();
        for (Map.Entry<String, String> e : entries.entrySet()) b.append(e.getKey()).append('\t').append(e.getValue()).append('\n');
        File tmp = new File(f.getParentFile(), f.getName() + ".tmp");
        Files.write(tmp.toPath(), b.toString().getBytes(StandardCharsets.UTF_8));
        Files.move(tmp.toPath(), f.toPath(), StandardCopyOption.REPLACE_EXISTING);
    }
}
