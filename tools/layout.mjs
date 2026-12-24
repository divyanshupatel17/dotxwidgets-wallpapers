/** Where an image lives on the CDN, shared by the build, the packs and the validator. */
export const TIERS = ["thumb", "preview", "full"];

/** jsDelivr refuses files from a tag over 50 MB. Half of that leaves room for its own counting. */
export const PACK_MAX_BYTES = 25 * 1024 * 1024;

export const CDN_BASE = "https://cdn.jsdelivr.net/gh/divyanshupatel17/";

export const imagePath = (pack, tier, id) => `dotxwidgets-wallpapers@${pack}/wallpapers/${tier}/${id}.webp`;
