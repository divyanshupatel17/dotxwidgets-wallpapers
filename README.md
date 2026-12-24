# dotxwidgets-wallpapers

Wallpaper content for **DotX Widgets Pro** (`com.divyanshupatel.dotxwidgets`) — the images plus
`catalog.json`, the manifest the app reads. No backend, no database: the app fetches these static
files straight from GitHub and the jsDelivr CDN.

Adding a wallpaper is a push and a tag here. It never needs an app release.

**Style:** the DotX black, white and red, plus liquid, 3D, aurora and space art, and illustrated sets from landscapes to pixel art. All of it is drawn by `tools/generate.py`. Masters are **1440 x 3200 (9:20)**.

## Contents

Current manifest: **version 6**, tag **`v6`**, 167 wallpapers across 23 categories. Some wallpapers sit in two categories (dot type is in Motivation and Dot Matrix), so the column sums to more than the total.

| Category | Id | Wallpapers | Added in | Last changed |
|---|---|---:|---|---|
| Horizons | `horizons` | 6 | `v5` · 2026-12-24 | `v5` · 2026-12-24 |
| Dot Art | `dot_art` | 6 | `v5` · 2026-12-24 | `v5` · 2026-12-24 |
| City Nights | `city` | 6 | `v5` · 2026-12-24 | `v5` · 2026-12-24 |
| Motivation | `motivation` | 18 | `v4` · 2026-10-08 | `v4` · 2026-10-08 |
| AMOLED | `amoled` | 10 | `v4` · 2026-10-08 | `v4` · 2026-10-08 |
| Zen | `zen` | 5 | `v5` · 2026-12-24 | `v5` · 2026-12-24 |
| Botanical | `botanical` | 7 | `v5` · 2026-12-24 | `v5` · 2026-12-24 |
| Cozy | `cozy` | 7 | `v5` · 2026-12-24 | `v5` · 2026-12-24 |
| Paper Cut | `paper` | 7 | `v5` · 2026-12-24 | `v5` · 2026-12-24 |
| 3D | `3d` | 8 | `v4` · 2026-10-08 | `v4` · 2026-10-08 |
| Retro | `retro` | 7 | `v5` · 2026-12-24 | `v5` · 2026-12-24 |
| Space | `space` | 4 | `v4` · 2026-10-08 | `v4` · 2026-10-08 |
| Pixel | `pixel` | 6 | `v5` · 2026-12-24 | `v5` · 2026-12-24 |
| Liquid | `fluid` | 10 | `v4` · 2026-10-08 | `v4` · 2026-10-08 |
| Courts | `sport` | 7 | `v5` · 2026-12-24 | `v5` · 2026-12-24 |
| Dot Matrix | `dot_matrix` | 10 | `v4` · 2026-10-08 | `v4` · 2026-10-08 |
| Blueprint | `tech` | 5 | `v5` · 2026-12-24 | `v5` · 2026-12-24 |
| Aurora | `aurora` | 5 | `v4` · 2026-10-08 | `v4` · 2026-10-08 |
| Mesh | `mesh` | 10 | `v4` · 2026-10-08 | `v4` · 2026-10-08 |
| Festive | `festive` | 7 | `v5` · 2026-12-24 | `v5` · 2026-12-24 |
| Lines | `lines` | 6 | `v4` · 2026-10-08 | `v4` · 2026-10-08 |
| Geometric | `geometric` | 6 | `v4` · 2026-10-08 | `v4` · 2026-10-08 |
| Gradient | `gradient` | 8 | `v4` · 2026-10-08 | `v4` · 2026-10-08 |
| **Total** | | **167** | | |

A category with 0 wallpapers is announced on purpose. The app renders it as a **COMING SOON..**
panel rather than hiding it, so the row of chips is stable while a category is being filled.

Keep this table current in the same commit that changes content — it is the only per-category
history there is.

## Release log

| Tag | Date | Manifest version | What changed |
|---|---|---:|---|
| `v6` | 2026-12-24 | 6 | Images now come from four small `pack-NN` tags. No content change: jsDelivr refuses files at random from any tag over 50 MB, and `v4` and `v5` were both over. |
| `v5` | 2026-12-24 | 5 | +76 illustrated wallpapers in 12 new categories (Horizons, Dot Art, City Nights, Zen, Botanical, Cozy, Paper Cut, Retro, Pixel, Courts, Blueprint, Festive). The `v4` set is unchanged; the All grid now mixes categories. |
| `v4` | 2026-10-08 | 4 | Full redesign: 91 new wallpapers in 11 categories (Motivation, AMOLED, Liquid, 3D, Dot Matrix, Mesh, Aurora, Space, Lines, Geometric, Gradient); the v1 to v3 set is retired. |
| `v3` | 2026-09-24 | 3 | Repo renamed `dotx-wallpapers` → `dotxwidgets-wallpapers`; `cdnBase` re-pointed. No content change. |
| `v2` | 2026-09-23 | 2 | +30 wallpapers (58 total); announced `dot_matrix`, `mesh`, `duotone` as empty. |
| `v1` | 2026-09-23 | 1 | First content drop: 28 wallpapers across `solid`, `gradient`, `blur`. |

## URLs the app uses

```
manifest  https://raw.githubusercontent.com/divyanshupatel17/dotxwidgets-wallpapers/main/catalog.json
images    https://cdn.jsdelivr.net/gh/divyanshupatel17/dotxwidgets-wallpapers@pack-01/wallpapers/...
```

The manifest comes from `raw.githubusercontent.com` so a change propagates in ~5 minutes. Image
URLs are **tag-pinned**, which makes them immutable, so jsDelivr caches them for a year and a device
never re-downloads a wallpaper it already has. The app never hardcodes the image base: it joins
`cdnBase` and the path from the manifest, so re-pointing the catalog is a change here, not an app
release.

**Images live in packs.** jsDelivr refuses files at random from a tag over 50 MB, so every wallpaper
belongs to a `pack-NN` tag that holds only its images, 25 MB at most. A published pack never changes;
new wallpapers go into new packs. `tools/packs.mjs` does both halves, and `npm run validate` fails if
a pack grows too big.

Never `@main` for images: a branch URL is mutable *and* cached ~12 h, which is the worst of both.

## Layout

```
catalog.source.json     authored input - edit this
catalog.json            generated - never hand-edit, the build overwrites it
masters/<id>.png        1440x3200 originals, GITIGNORED, keep them backed up elsewhere
wallpapers/
  thumb/<id>.webp        360 x  800, q75, 20-45 KB   grid tiles
  preview/<id>.webp      720 x 1600, q82, 120-250 KB fullscreen preview
  full/<id>.webp        1440 x 3200, q90, 350-900 KB what actually gets applied
tools/generate.py       deterministic art generator -> masters/, runs all three sets
tools/scenes.py         recipes for Horizons, City Nights, Zen, Botanical, Cozy, Festive
tools/graphic.py        recipes for Dot Art, Paper Cut, Courts, Retro, Blueprint, Pixel
tools/fonts/            OFL display fonts the Motivation wallpapers are set in (licences alongside)
tools/build.mjs         masters + catalog.source.json -> tiers + catalog.json
tools/packs.mjs         puts new wallpapers in a pack and creates the pack tags
tools/layout.mjs        CDN address, tiers and pack size, shared by the three tools
tools/validate.mjs      strict manifest check, also runs in CI on every push
```

Three tiers exist so the app never downloads a 1440x3200 image to draw a grid thumbnail — that is
the whole difference between a gallery that scrolls and one that stutters. Flat per-tier folders
keyed by id, not per-category folders: a wallpaper belongs to several categories, and category
membership has to be editable without moving files (which would break tag-pinned URLs).

## Adding wallpapers

```bash
npm install                 # once
# 1. drop 1440x3200 PNGs into masters/, named <id>.png
#    (or add a Recipe row to tools/generate.py and run it)
# 2. add an entry per file to catalog.source.json:
#    {
#      "id": "gradient_black_teal",         lowercase snake_case, <category>_<slug>, permanent
#      "title": "Black Teal",
#      "categories": ["gradient"],
#      "keywords": ["gradient", "teal", "dark"],
#      "topPick": true,                      optional
#      "addedAt": "2026-09-24"
#    }
# 3. raise "version" in catalog.source.json
npm run build               # encodes all three tiers, rewrites catalog.json
npm run packs               # gives the new wallpapers a pack
npm run validate            # same checks CI runs
```

Update the two tables above, then publish. The images go up first, so the manifest never names one
that is not there yet:

```bash
git add -A && git commit -m "content: add 12 wallpapers"
npm run packs -- --tag      # creates the new pack tags from the commit
git push origin pack-05     # each new pack, then open one image in a browser
git tag -a v7 -m "v7 - 12 wallpapers" && git push --atomic origin main v7
```

Devices pick up the new manifest within ~6 hours of the next app open.

## Removing wallpapers and categories

The manifest is authoritative and the app replaces it wholesale, so a removal is just an edit here:

- **Drop a wallpaper** — delete its entry from `catalog.source.json`, rebuild, bump, tag. It leaves
  the grid on every device at the next refresh. Leave the image files in the repo: they are tiny,
  older tags still point at them, and deleting them would break a device still on a cached manifest.
- **Drop a category** — delete its `categories[]` row. The app drops the id from any wallpaper that
  still lists it, so a stale reference is ignored rather than fatal, and the chip disappears.
- The app keeps **no per-wallpaper state** — no favourites, no local ids — so a removal orphans
  nothing. Downloaded full-size files are wiped on the next app start and cached thumbnails age out
  of a capped LRU.

## Rules

- **Ids are permanent and never reused.** They are the app's cache key and analytics key. A recut of
  an existing wallpaper gets a new id.
- **Never re-encode an image in place.** Git keeps every version of a binary forever, and a
  tag-pinned URL is supposed to be immutable. Replace by adding a new id and dropping the old entry.
- **Keep `full` under 1.5 MB.** The build steps quality down automatically if a master overflows it.
- **Keep the repo under ~1 GB**, and no single file over 20 MB (jsDelivr refuses those). At ~800 KB
  per wallpaper across all three tiers, 500 wallpapers is about 400 MB.
- **Every master is exactly 1440x3200.** The build rejects anything else, so the grid never reflows.
- Only upload art that is yours or licensed for redistribution. Record it in `LICENSE.md`.

## Related

Design, app-side caching policy and the category model live in the app repo:
`docs/reference/wallpapers.md`.
