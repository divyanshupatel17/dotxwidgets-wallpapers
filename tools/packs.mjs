/**
 * Splits the images into packs small enough for the CDN. jsDelivr refuses files at random from any
 * tag over 50 MB, so images are served from their own `pack-NN` tags and never from a release tag.
 *
 *   npm run packs            gives new wallpapers a pack, updates catalog.source.json + catalog.json
 *   npm run packs -- --tag   after the commit: creates the missing pack tags from HEAD
 *
 * A pack tag is a commit with no parent that holds only that pack's images. It is never changed
 * once pushed: new wallpapers always go into new packs.
 */

import { execFileSync } from "node:child_process";
import { mkdtempSync, rmSync, statSync } from "node:fs";
import { readFile, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { PACK_MAX_BYTES, TIERS, imagePath } from "./layout.mjs";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const git = (args, options = {}) => execFileSync("git", args, { cwd: ROOT, encoding: "utf8", maxBuffer: 1 << 28, ...options }).trim();
const readJson = async (name) => JSON.parse(await readFile(path.join(ROOT, name), "utf8"));
const writeJson = (name, value) => writeFile(path.join(ROOT, name), `${JSON.stringify(value, null, 2)}\n`, "utf8");

const sizeOf = (id) => TIERS.reduce((sum, tier) => sum + statSync(path.join(ROOT, "wallpapers", tier, `${id}.webp`)).size, 0);

async function assign() {
  const source = await readJson("catalog.source.json");
  const waiting = source.wallpapers.filter((w) => !w.pack).sort((a, b) => a.addedAt.localeCompare(b.addedAt));
  let number = Math.max(0, ...source.wallpapers.map((w) => Number(w.pack?.replace("pack-", "") ?? 0)));
  let room = 0;
  for (const entry of waiting) {
    const size = sizeOf(entry.id);
    if (size > room) {
      number += 1;
      room = PACK_MAX_BYTES;
    }
    entry.pack = `pack-${String(number).padStart(2, "0")}`;
    room -= size;
  }
  await writeJson("catalog.source.json", source);

  const catalog = await readJson("catalog.json");
  const packs = new Map(source.wallpapers.map((w) => [w.id, w.pack]));
  catalog.version = source.version;
  catalog.cdnBase = source.cdnBase;
  for (const w of catalog.wallpapers) for (const tier of TIERS) w[tier] = imagePath(packs.get(w.id), tier, w.id);
  await writeJson("catalog.json", catalog);
  console.log(`${waiting.length} wallpapers given a pack, ${number} packs in total`);
}

async function tag() {
  const { wallpapers } = await readJson("catalog.json");
  const blobs = new Map(
    git(["ls-tree", "-r", "HEAD", "wallpapers/"]).split("\n").map((line) => {
      const [meta, file] = line.split("\t");
      return [file, meta.split(" ")[2]];
    }),
  );
  const packs = Map.groupBy(wallpapers, (w) => w.thumb.match(/@(pack-\d+)\//)[1]);
  const temp = mkdtempSync(path.join(tmpdir(), "packs-"));
  for (const [name, entries] of [...packs].sort()) {
    const env = { ...process.env, GIT_INDEX_FILE: path.join(temp, name) };
    const lines = entries.flatMap((w) => TIERS.map((tier) => {
      const file = `wallpapers/${tier}/${w.id}.webp`;
      if (!blobs.has(file)) throw new Error(`${file} is not committed`);
      return `100644 ${blobs.get(file)}\t${file}`;
    }));
    git(["update-index", "--add", "--index-info"], { env, input: `${lines.join("\n")}\n` });
    const tree = git(["write-tree"], { env });
    const existing = git(["tag", "-l", name]);
    if (existing) {
      if (git(["rev-parse", `${name}^{tree}`]) !== tree) throw new Error(`${name} is already published with other images: put the change in a new pack`);
      console.log(`${name}  unchanged`);
      continue;
    }
    const commit = git(["commit-tree", tree, "-m", `content: images of ${name}, ${entries.length} wallpapers`]);
    git(["tag", "-a", name, commit, "-m", `${name}: ${entries.length} wallpapers, served by the CDN`]);
    console.log(`${name}  ${entries.length} wallpapers, tagged`);
  }
  rmSync(temp, { recursive: true });
}

await (process.argv.includes("--tag") ? tag() : assign());
