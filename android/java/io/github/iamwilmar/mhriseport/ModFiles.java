package io.github.iamwilmar.mhriseport;

import android.content.ContentResolver;
import android.database.Cursor;
import android.net.Uri;
import android.provider.OpenableColumns;

import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.io.RandomAccessFile;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collection;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

// The mods folder, as Eden lays out a game's add-ons: <data>/mods/<name>/romfs/... (files that replace the game's,
// fs.cpp) and <data>/mods/<name>/cheats/<build id>.txt (Atmosphere cheats, cheats.cpp). A folder whose name starts with
// '#' is turned off. What the settings menu's Mods section reads and changes.
final class ModFiles {
    private ModFiles() {}

    static final class Mod {
        String name;      // without the '#'
        File dir;
        boolean on;
        boolean romfs, cheats;
    }

    static final class Cheat {
        String name;
        boolean master;
        String key;  // its switch in mhr.ini (cheat_<hash>), the same one cheats.cpp reads
    }

    static File modsDir(File data) {
        return new File(data, "mods");
    }

    static List<Mod> list(File data) {
        List<Mod> out = new ArrayList<>();
        File[] dirs = modsDir(data).listFiles(File::isDirectory);
        if (dirs == null) return out;
        Arrays.sort(dirs, (a, b) -> bare(a.getName()).compareToIgnoreCase(bare(b.getName())));
        for (File d : dirs) {
            if (d.getName().startsWith(".")) continue;
            Mod m = new Mod();
            m.dir = d;
            m.on = !d.getName().startsWith("#");
            m.name = bare(d.getName());
            m.romfs = new File(d, "romfs").isDirectory();
            m.cheats = new File(d, "cheats").isDirectory();
            out.add(m);
        }
        return out;
    }

    private static String bare(String name) {
        return name.startsWith("#") ? name.substring(1) : name;
    }

    // On or off: the folder gets or loses its '#'
    static synchronized boolean setOn(Mod m, boolean on) {
        File to = new File(m.dir.getParentFile(), (on ? "" : "#") + m.name);
        if (to.equals(m.dir)) return true;
        if (to.exists() || !m.dir.renameTo(to)) return false;
        m.dir = to;
        m.on = on;
        return true;
    }

    // What a change to this mod needs: game files only load when the game starts; scripts reload in place
    static boolean gameFiles(File dir) {
        return new File(dir, "romfs").isDirectory() || new File(dir, "exefs").isDirectory();
    }

    static boolean scripts(File dir) {
        return new File(dir, "reframework").isDirectory();
    }

    static synchronized boolean delete(Mod m) {
        return deleteTree(m.dir);
    }

    static boolean deleteTree(File f) {
        File[] kids = f.listFiles();
        if (kids != null)
            for (File k : kids) deleteTree(k);
        return f.delete();
    }

    // main's build ID (the first 8 bytes of the module ID in its NSO header, +0x40), the name cheat files go by.
    // null if the game's exefs isn't where rutas.txt says.
    static String buildId(File data) {
        DumpScanner.Result r = DumpScanner.load(data);
        File main = new File(r != null && r.exefs != null ? r.exefs : new File(data, "exefs").getPath(), "main");
        try (RandomAccessFile f = new RandomAccessFile(main, "r")) {
            byte[] id = new byte[8];
            f.seek(0x40);
            f.readFully(id);
            StringBuilder b = new StringBuilder();
            for (byte x : id) b.append(String.format(Locale.ROOT, "%02X", x & 0xFF));
            return b.toString();
        } catch (IOException e) {
            return null;
        }
    }

    // The cheat files of a mod for this build (the others are for another game version and don't run)
    static List<File> cheatFiles(Mod m, String buildId) {
        List<File> out = new ArrayList<>();
        File[] files = new File(m.dir, "cheats").listFiles();
        if (files == null || buildId == null) return out;
        Arrays.sort(files);
        for (File f : files) {
            String n = f.getName();
            if (n.toLowerCase(Locale.ROOT).endsWith(".txt") && n.length() >= 20 && n.substring(0, 16).equalsIgnoreCase(buildId))
                out.add(f);
        }
        return out;
    }

    // The mod's cheat files that are for another build
    static int otherBuilds(Mod m, String buildId) {
        File[] files = new File(m.dir, "cheats").listFiles((d, n) -> n.toLowerCase(Locale.ROOT).endsWith(".txt"));
        return files == null ? 0 : files.length - cheatFiles(m, buildId).size();
    }

    static List<Cheat> cheats(Mod m, File file) {
        List<Cheat> out = new ArrayList<>();
        try {
            for (String line : Files.readAllLines(file.toPath(), StandardCharsets.UTF_8)) {
                String l = line.trim();
                if (l.isEmpty() || (l.charAt(0) != '[' && l.charAt(0) != '{')) continue;
                int end = l.indexOf(l.charAt(0) == '[' ? ']' : '}');
                Cheat c = new Cheat();
                c.name = (end < 0 ? l.substring(1) : l.substring(1, end)).trim();
                c.master = l.charAt(0) == '{';
                c.key = key(m.name, c.name);
                out.add(c);
            }
        } catch (IOException ignored) {
            // (unreadable: no cheats)
        }
        return out;
    }

    // FNV-1a of "mod/name" in UTF-8, as cheats.cpp does
    static String key(String mod, String cheat) {
        int h = 0x811c9dc5;
        for (byte b : (mod + "/" + cheat).getBytes(StandardCharsets.UTF_8)) {
            h ^= b & 0xFF;
            h *= 0x01000193;
        }
        return String.format(Locale.ROOT, "cheat_%08x", h);
    }

    // ---- importing ------------------------------------------------------------------------------------------------------

    static String displayName(ContentResolver cr, Uri uri) {
        try (Cursor c = cr.query(uri, new String[] {OpenableColumns.DISPLAY_NAME}, null, null, null)) {
            if (c != null && c.moveToFirst()) return c.getString(0);
        } catch (RuntimeException ignored) {
            // (no name: the caller makes one up)
        }
        return null;
    }

    private static String folderName(String file, String fallback) {
        String n = file != null ? file : fallback;
        int dot = n.lastIndexOf('.');
        if (dot > 0) n = n.substring(0, dot);
        if (n.toLowerCase(Locale.ROOT).endsWith(".tar")) n = n.substring(0, n.length() - 4);
        n = n.replaceAll("[\\\\/:*?\"<>|]", "_").trim();
        while (n.startsWith("#") || n.startsWith(".")) n = n.substring(1);
        return n.isEmpty() ? fallback : n;
    }

    private static File freeDir(File data, String name) {
        File d = new File(modsDir(data), name);
        for (int i = 2; d.exists() || new File(modsDir(data), "#" + d.getName()).exists(); i++)
            d = new File(modsDir(data), name + " (" + i + ")");
        return d;
    }

    static synchronized void prepareForLaunch(File data) throws IOException {
        PcLooseMod.prepareSlots(data);
    }

    // kind: how a bare .pak is taken, "pc" or "switch" as the person said, or null to tell by its files
    static String importArchive(ContentResolver cr, Uri uri, File data, String kind) throws IOException {
        try (InputStream in = cr.openInputStream(uri)) {
            if (in == null) throw new IOException("Cannot open archive");
            return importArchive(in, displayName(cr, uri), data, kind);
        }
    }

    static synchronized String importArchive(InputStream source, String filename, File data, String kind)
            throws IOException {
        File mods = modsDir(data);
        Files.createDirectories(mods.toPath());
        File work = Files.createTempDirectory(mods.toPath(), ".import-").toFile();
        try {
            File archive = new File(work, "archive");
            step("Copying " + filename, 1, "COPYING");
            Files.copy(source, archive.toPath());
            step("Unpacking " + filename, 5, "UNPACKING");
            Map<String, File> files = ModArchive.unpack(archive, work);
            // A pack of mods (an archive of archives, as a Nexus collection or a shared folder comes, or several PC .pak
            // mods in folders of their own): each one its own
            List<String> inner = new ArrayList<>(), paks = new ArrayList<>();
            for (String n : files.keySet())
                if (n.toLowerCase(Locale.ROOT).matches(".+\\.(?:zip|7z|rar)")) inner.add(n);
                else if (PcPak.isBare(n)) paks.add(n);
            if (inner.size() + paks.size() == files.size() && (!inner.isEmpty() || paks.size() > 1)) {
                List<String> added = new ArrayList<>(), failed = new ArrayList<>();
                File last = null;
                for (String n : inner) {
                    String name = n.substring(n.lastIndexOf('/') + 1);
                    try (InputStream in = Files.newInputStream(files.get(n).toPath())) {
                        added.add(importArchive(in, name, data, kind));
                        last = lastImported;
                    } catch (IOException e) {
                        failed.add(name + ": " + e.getMessage());
                    }
                }
                for (String n : paks) {
                    int slash = n.lastIndexOf('/');
                    String name = slash > 0 ? n.substring(n.lastIndexOf('/', slash - 1) + 1, slash) : filename;
                    Map<String, File> one = new LinkedHashMap<>();
                    one.put(n, files.get(n));
                    try {
                        File own = Files.createTempDirectory(work.toPath(), "pak-").toFile();
                        added.add(installUnpacked(one, name + ".pak", data, own, kind));
                        last = lastImported;
                    } catch (PcPak.Unknown e) {
                        failed.add(name + ": " + e.getMessage() + " (add it on its own to say which)");
                    } catch (IOException e) {
                        failed.add(name + ": " + e.getMessage());
                    }
                }
                lastImported = last;
                if (added.isEmpty()) throw new IOException(String.join("; ", failed));
                return String.join("; ", added) + (failed.isEmpty() ? "" : ". Not added: " + String.join("; ", failed));
            }
            return installUnpacked(files, filename, data, work, kind);
        } finally {
            deleteTree(work);
        }
    }

    // REFramework plugins the port does the work of itself: Quest Loader (quest_loader.cpp; quest icon mappings too) and
    // FirstNatives (it lets the PC game read a mod's new files from loose natives folders; here they're packed into the
    // patch .pak instead)
    static final Set<String> BUILT_IN_PLUGINS =
            new HashSet<>(Arrays.asList("risequestloader.dll", "firstnatives.dll", "valor_file_manager.dll"));

    // Mods whose own plugin copies their game files into natives/ while the game runs (Valor Long Sword's
    // valor_file_manager.dll copies valor/natives_backup/ there when the mod is on, for FirstNatives to read): the port
    // can't run the plugin, so those files go in as the mod's natives/ from the start, converted like any PC files.
    // Turning the mod off in the port's Mods menu takes them out, as turning it off in the mod's menu did on PC.
    static final Map<String, String> FILE_MANAGER_FOLDERS = java.util.Collections.singletonMap("valor_file_manager.dll", "valor/natives_backup/");

    static Map<String, File> fileManagerNatives(Map<String, File> files) {
        String folder = null;
        for (String n : files.keySet()) {
            String l = n.toLowerCase(Locale.ROOT);
            String f = FILE_MANAGER_FOLDERS.get(l.substring(l.lastIndexOf('/') + 1));
            if (f != null) folder = f;
        }
        if (folder == null) return files;
        boolean hasNatives = files.keySet().stream().anyMatch(n -> n.matches("(?i)(?:.*/)?natives/(?:stm|nsw)/.+"));
        Map<String, File> out = new LinkedHashMap<>();
        int moved = 0;
        for (Map.Entry<String, File> e : files.entrySet()) {
            String n = e.getKey(), l = n.toLowerCase(Locale.ROOT);
            int at = l.indexOf(folder);
            if (at >= 0 && (at == 0 || l.charAt(at - 1) == '/') && !hasNatives) {
                out.put(n.substring(0, at) + "natives/" + n.substring(at + folder.length()), e.getValue());
                moved++;
            } else out.put(n, e.getValue());
        }
        if (moved > 0) android.util.Log.i("MHRisePort", "mod: " + moved + " files of " + folder + " taken as its natives/");
        return out;
    }

    // An archive with only FirstNatives in it: nothing goes wrong, there's just nothing the port needs from it
    static final class NothingToAdd extends IOException {
        NothingToAdd() {
            super("FirstNatives is built into the port: the files a mod adds go into the game's patch .pak when the mod "
                    + "is added, where the game finds them. Add the mods that need it as they come");
        }
    }

    static boolean onlyBuiltInPlugins(Collection<String> names) {
        boolean any = false;
        for (String n : names) {
            String l = n.toLowerCase(Locale.ROOT);
            if (!l.endsWith(".dll")) continue;
            any = true;
            if (!BUILT_IN_PLUGINS.contains(l.substring(l.lastIndexOf('/') + 1))) return false;
        }
        return any;
    }

    // The REFramework plugins (.dll) a mod brings, said in what the import tells: the built-in ones are done by the port,
    // the others (Windows code) are left out
    static String pluginNote(Collection<String> names) {
        List<String> builtIn = new ArrayList<>(), other = new ArrayList<>();
        for (String n : names) {
            String l = n.toLowerCase(Locale.ROOT);
            if (!l.endsWith(".dll")) continue;
            String base = n.substring(n.lastIndexOf('/') + 1);
            (BUILT_IN_PLUGINS.contains(base.toLowerCase(Locale.ROOT)) ? builtIn : other).add(base);
        }
        String note = "";
        if (!builtIn.isEmpty()) note += " (" + String.join(", ", builtIn) + ": built into the port)";
        if (!other.isEmpty()) note += " (" + String.join(", ", other) + " left out: Windows plugins can't run here)";
        return note;
    }

    static volatile File lastImported;
    // What a mod's import is doing now, for the screen while it runs (a big PC .pak takes minutes): null when idle;
    // and how far along it is, 0..100, also drawn on the overlay as a bar (hud.cpp: import_progress)
    static volatile String progress;
    static volatile int percent = -1;

    // A stage of the import: the words for the toast, how far along (0..100) and a short line for the overlay (its font
    // has capitals and digits only)
    static void step(String text, int at, String stage) {
        progress = text;
        if (at < percent && at >= 0 && percent >= 0 && text != null) at = percent;  // (never backwards)
        percent = at;
        try {
            GameActivity.nativeImportProgress(at, stage == null ? "" : stage);
        } catch (UnsatisfiedLinkError ignored) {
        }
    }

    static void done() {
        progress = null;
        percent = -1;
        try {
            GameActivity.nativeImportProgress(-1, "");
        } catch (UnsatisfiedLinkError ignored) {
        }
    }  // (what the last import made: GameActivity says whether it needs a restart)

    static String installUnpacked(Map<String, File> files, String filename, File data, File work, String kind)
            throws IOException {
        File dest = freeDir(data, folderName(filename, "Mod"));
        lastImported = dest;
        files = fileManagerNatives(files);
        File staged = new File(work, "ready");
        Files.createDirectory(staged.toPath());
        // A .pak on its own (not in a romfs folder) is told apart by what's in it. A Switch one holds the Switch game's
        // files and goes in as it is; a PC one (made for Fluffy Mod Manager) is unpacked into the natives/STM files a
        // loose version would have, and converted below. Either way it ends up with one .pak the app numbers.
        List<String> paks = new ArrayList<>();
        for (String n : files.keySet()) if (PcPak.isBare(n)) paks.add(n);
        PcPak.unnamed = 0;
        RiseTexture.bigger = 0;
        File switchPak = null;
        if (!paks.isEmpty() && files.keySet().stream().noneMatch(n -> n.matches("(?i)(?:.*/)?(?:natives|romfs)/.+"))) {
            File game = PcLooseMod.romfs(data);
            List<File> pcPaks = new ArrayList<>(), switchPaks = new ArrayList<>();
            files = new LinkedHashMap<>(files);
            for (String n : paks) {
                File pak = files.remove(n);
                boolean nsw = kind != null ? kind.equals("switch") : PcPak.isSwitch(pak, game);
                (nsw ? switchPaks : pcPaks).add(pak);
            }
            if (switchPaks.size() > 1 || (!switchPaks.isEmpty() && !pcPaks.isEmpty()))
                throw new IOException("more than one .pak, not all PC ones. Add each Switch .pak as a mod of its own");
            if (!pcPaks.isEmpty())
                try {
                    step("Reading the PC .pak", 15, "READING PAK");
                    files.putAll(PcPak.unpack(pcPaks, data, work));
                } catch (PcPak.Unknown e) {
                    if (kind == null) throw e;
                    throw new IOException("none of its files are in the PC game's file list, so none can be converted");
                }
            else switchPak = switchPaks.get(0);
        }
        Map<String, File> pc = PcLooseMod.select(files);
        int scripts = stageFramework(files, staged);
        int quests = stageQuests(files, staged);
        String description;
        if (switchPak != null) {
            File romfs = new File(staged, "romfs");
            Files.createDirectory(romfs.toPath());
            int slot = PcLooseMod.nextSlot(data, PcLooseMod.romfs(data));
            Files.move(switchPak.toPath(), new File(romfs, PcLooseMod.name(slot)).toPath());
            Files.write(new File(staged, PcLooseMod.MARKER).toPath(),
                    Long.toString(PcLooseMod.nextOrder(data)).getBytes(StandardCharsets.UTF_8));
            description = "Switch .pak";
        } else if (!pc.isEmpty()) {
            File game = PcLooseMod.romfs(data);
            int slot = PcLooseMod.nextSlot(data, game);
            File romfs = new File(staged, "romfs");
            Files.createDirectory(romfs.toPath());
            int count = PcLooseMod.convert(pc, game, data, work, new File(romfs, PcLooseMod.name(slot)));
            Files.write(new File(staged, PcLooseMod.MARKER).toPath(),
                    Long.toString(PcLooseMod.nextOrder(data)).getBytes(StandardCharsets.UTF_8));
            description = count + " PC resources converted";
            if (PcLooseMod.updated > 0)
                description += " (" + PcLooseMod.updated + " brought up to the Switch game's class versions)";
            if (RiseTexture.bigger > 0)
                description += " (" + RiseTexture.bigger + " textures kept at their PC size: no smaller copy in them)";
            if (PcPak.unnamed > 0)
                description += " (" + PcPak.unnamed + " of the .pak's files left out: no known name)";
            if (PcPrefabs.dropped > 0)
                description += " (" + PcPrefabs.dropped + " PC prefab" + (PcPrefabs.dropped == 1 ? "" : "s")
                        + " left out: they don't work on the Switch" + (PcPrefabs.moved > 0 ? "; " + PcPrefabs.moved
                        + " model files moved to the folder the prefab named" : "") + ")";
            description += PcLooseMod.unconvertedNote();
            if (!PcLooseMod.failed.isEmpty() || !PcLooseMod.unconverted.isEmpty()) {
                // (all of them, in the mod's folder: the toast only has room for one)
                StringBuilder left = new StringBuilder("Files of this mod left out when it was added:\n\n");
                for (Map.Entry<String, Integer> k : PcLooseMod.unconverted.entrySet())
                    left.append("no converter yet: ").append(k.getKey()).append(" x").append(k.getValue()).append('\n');
                for (String f : PcLooseMod.failed) left.append("failed: ").append(f).append('\n');
                Files.write(new File(staged, "left out.txt").toPath(), left.toString().getBytes(StandardCharsets.UTF_8));
            }
            if (PcLooseMod.unmatched > 0)
                description += " (" + PcLooseMod.unmatched + " class versions not found in the Switch game: a weapon "
                        + "or prefab may not load)";
            long inactive =
                    files.keySet().stream().filter(n -> n.matches("(?i)(?:.*/)?natives/stm/.+")).count() - pc.size();
            if (inactive > 0)
                description += ", " + inactive + " inactive or metadata files skipped";
        } else if (scripts + quests == 0
                || files.keySet().stream().anyMatch(
                        n -> n.matches("(?i)(?:.*/)?(?:natives|romfs|cheats|exefs)/.+"))) {
            description = installSwitch(files, staged);
        } else {
            description = "";
        }
        if (scripts > 0) {
            if (pc.isEmpty())
                Files.write(new File(staged, PcLooseMod.LUA_ORDER).toPath(),
                        Long.toString(PcLooseMod.nextOrder(data)).getBytes(StandardCharsets.UTF_8));
            description += (description.isEmpty() ? "" : ", ") + scripts + " Lua/data files";
        }
        if (quests > 0) description += (description.isEmpty() ? "" : ", ") + quests + " quest files";
        description += pluginNote(files.keySet());
        Files.move(staged.toPath(), dest.toPath());
        return "\"" + dest.getName() + "\": " + description;
    }

    private static int stageFramework(Map<String, File> files, File staged) throws IOException {
        boolean explicit =
                files.keySet().stream().anyMatch(p -> p.matches("(?i)(?:.*/)?reframework/(autorun|data|images|fonts|quests)/.+"));
        String wrapper = null;
        if (!explicit) {
            java.util.regex.Pattern autorun = java.util.regex.Pattern.compile("(?i)^((?:.*/)?)autorun/.+");
            for (String path : files.keySet()) {
                java.util.regex.Matcher m = autorun.matcher(path);
                if (!m.matches())
                    continue;
                if (wrapper != null && !wrapper.equalsIgnoreCase(m.group(1)))
                    throw new IOException("Multiple autorun folders. Select one mod variant.");
                wrapper = m.group(1);
            }
        }
        boolean bare = !explicit && wrapper == null;
        if (bare) {
            for (String path : files.keySet()) {
                if (!path.toLowerCase(Locale.ROOT).endsWith(".lua"))
                    continue;
                String prefix = path.substring(0, path.lastIndexOf('/') + 1);
                if (wrapper == null)
                    wrapper = prefix;
                while (!prefix.startsWith(wrapper))
                    wrapper = wrapper.substring(0, wrapper.lastIndexOf('/', wrapper.length() - 2) + 1);
            }
            if (wrapper == null)
                return 0;
        }
        String prefixPattern = explicit ? "(?:(.*)/)?reframework/" : java.util.regex.Pattern.quote(wrapper);
        java.util.regex.Pattern layout =
                java.util.regex.Pattern.compile("(?i)^" + prefixPattern + "(autorun|data|images|fonts|quests)/(.+)$");
        java.util.Set<String> paths = new java.util.HashSet<>();
        String root = null;
        for (Map.Entry<String, File> entry : files.entrySet()) {
            java.util.regex.Matcher m = layout.matcher(entry.getKey());
            String relative;
            if (m.matches()) {
                int group = explicit ? 2 : 1;
                String prefix = explicit && m.group(1) != null ? m.group(1) : "";
                if (root != null && !root.equalsIgnoreCase(prefix))
                    throw new IOException("Multiple REFramework variants in archive");
                root = prefix;
                relative = m.group(group).toLowerCase(Locale.ROOT) + "/" + m.group(group + 1);
            } else if (bare && entry.getKey().startsWith(wrapper)
                    && entry.getKey().toLowerCase(Locale.ROOT).endsWith(".lua")) {
                relative = "autorun/" + entry.getKey().substring(wrapper.length());
            } else
                continue;
            if (!paths.add(relative.toLowerCase(Locale.ROOT)))
                throw new IOException("Duplicate REFramework file: " + relative);
            File dest = new File(new File(staged, "reframework"), relative);
            Files.createDirectories(dest.getParentFile().toPath());
            Files.copy(entry.getValue().toPath(), dest.toPath());
        }
        return paths.size();
    }

    // Quest Loader quests packed without the reframework folder around them (<mod>/quests/*.json, as monster mods ship
    // theirs): into reframework/quests, where the port's Quest Loader reads them. Quest mods on their own go to Custom
    // quests (QuestPacks) instead.
    private static int stageQuests(Map<String, File> files, File staged) throws IOException {
        java.util.regex.Pattern quest =
                java.util.regex.Pattern.compile("(?i)^(?:.*/)?quests/((?:spawn/stage/)?[^/]+\\.json)$");
        int count = 0;
        for (Map.Entry<String, File> e : files.entrySet()) {
            java.util.regex.Matcher m = quest.matcher(e.getKey());
            if (!m.matches() || e.getKey().toLowerCase(Locale.ROOT).contains("reframework/")) continue;
            String name = m.group(1);
            File dest = new File(new File(new File(staged, "reframework"), "quests"), name);
            if (dest.exists()) throw new IOException("Duplicate quest file: " + name);
            Files.createDirectories(dest.getParentFile().toPath());
            Files.copy(e.getValue().toPath(), dest.toPath());
            count++;
        }
        return count;
    }

    private static String installSwitch(Map<String, File> files, File staged) throws IOException {
        String prefix = null;
        boolean loose = false;
        for (String marker : new String[]{"romfs|exefs|cheats", "natives"}) {
            java.util.regex.Pattern pattern = java.util.regex.Pattern.compile(
                    "^((?:.*/)?)(" + marker + ")/.+$", java.util.regex.Pattern.CASE_INSENSITIVE);
            for (String n : files.keySet()) {
                java.util.regex.Matcher m = pattern.matcher(n);
                if (m.matches() && (prefix == null || m.group(1).length() < prefix.length())) prefix = m.group(1);
            }
            if (prefix != null) break;
            loose = true;
        }
        if (prefix == null) {
            // What a PC mod made for a mod manager has instead, said plainly
            boolean pak = false, plugin = false, questLoader = false, json = false;
            for (String n : files.keySet()) {
                String l = n.toLowerCase(Locale.ROOT);
                pak |= l.endsWith(".pak");
                plugin |= l.endsWith(".dll");
                questLoader |= l.endsWith("risequestloader.dll");
                json |= l.endsWith(".json");
            }
            if (pak) throw new IOException("a .pak next to other mod folders. Add the .pak mod and the rest separately");
            if (questLoader) throw new IOException("Quest Loader, which the port has built in: add the quest mods themselves "
                    + "in Mods & cheats → Custom quests");
            if (plugin && onlyBuiltInPlugins(files.keySet())) throw new NothingToAdd();
            if (json) throw new IOException("no mod folders, only .json files. Quests? Add them in Mods & cheats → Custom quests");
            if (plugin) throw new IOException("a REFramework plugin (.dll): Windows code, which can't run on Android");
            throw new IOException("No natives/STM, romfs, exefs, cheats or natives folder");
        }
        int count = 0;
        boolean exefs = false;
        for (Map.Entry<String, File> e : files.entrySet()) {
            if (!e.getKey().startsWith(prefix)) continue;
            String rest = e.getKey().substring(prefix.length());
            int slash = rest.indexOf('/');
            String first = slash > 0 ? rest.substring(0, slash).toLowerCase(Locale.ROOT) : "";
            if (loose && first.equals("reframework")) continue;
            if (!loose && !Arrays.asList("romfs","exefs","cheats").contains(first)) continue;
            String relative = loose ? "romfs/" + rest : first + rest.substring(slash);
            File out = new File(staged, relative);
            Files.createDirectories(out.getParentFile().toPath());
            Files.move(e.getValue().toPath(), out.toPath());
            count++;
            exefs |= first.equals("exefs");
        }
        return count + " file(s)" + (exefs ? " (exefs patches aren't used by this port)" : "");
    }

    // One cheat file (.txt), into a mod of its own name: mods/<name>/cheats/<build id>.txt. A file named after another
    // build ID is for another version of the game, and isn't taken.
    static String importCheats(ContentResolver cr, Uri uri, File data) throws IOException {
        String buildId = buildId(data);
        if (buildId == null) throw new IOException("can't read the game's build ID (is the exefs still there?)");
        String file = displayName(cr, uri);
        String base = file != null ? file.replaceAll("(?i)\\.txt$", "") : "";
        if (base.matches("[0-9A-Fa-f]{16,64}") && !base.substring(0, 16).equalsIgnoreCase(buildId))
            throw new IOException("that file is for another game version (build " + base.substring(0, 16).toUpperCase(Locale.ROOT)
                    + "; this one is " + buildId + ")");
        byte[] text;
        try (InputStream in = cr.openInputStream(uri)) {
            if (in == null) throw new IOException("can't open it");
            java.io.ByteArrayOutputStream b = new java.io.ByteArrayOutputStream();
            byte[] buf = new byte[8192];
            for (int k; (k = in.read(buf)) > 0; ) b.write(buf, 0, k);
            text = b.toByteArray();
        }
        String s = new String(text, StandardCharsets.UTF_8);
        if (!s.contains("[") && !s.contains("{")) throw new IOException("no [cheat] in it");
        File dir = freeDir(data, folderName(base.matches("[0-9A-Fa-f]{16,64}") ? null : file, "Cheats"));
        File cheats = new File(dir, "cheats");
        if (!cheats.mkdirs()) throw new IOException("can't write " + cheats);
        Files.write(new File(cheats, buildId + ".txt").toPath(), text);
        return "\"" + dir.getName() + "\"";
    }
}
