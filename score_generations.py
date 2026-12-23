"""🏆 Score my last generations (Claude, 2026-12-22).

Takes the newest X images from the output folder (all subfolders, my _test_* folders skipped), shows each one to a
local Ollama vision model and gets three scores out of 100: quality, anatomy, hotness. Returns a ranked table and a
contact sheet sorted best first. Images only (videos are skipped).
"""
import os
import sys

import folder_paths
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps

from .recent_images import recent_images

SORTS = ["overall (average)", "quality", "anatomy", "hotness"]
KEYS = ("quality", "anatomy", "hotness")
SHEET_MAX = 50   # contact sheet = top 50 (500 thumbnails would be a ~640 MB image); the ranking text lists all

SYSTEM = (
    "You are a strict judge of AI-generated adult images. First look closely and list every visible flaw: hands "
    "and fingers, feet and toes, arms and legs, faces and eyes, genitals, skin, blur, artifacts. Then score the "
    "image on three scales from 0 to 100.\n"
    "quality: technical image quality. Sharpness, detail, realistic lighting and skin, clean composition. "
    "Deduct for blur, noise, smeared or melted areas, plastic or waxy skin, artifacts, text or watermarks.\n"
    "anatomy: how correct every body is. Deduct hard for extra or missing fingers, toes or limbs, bent or broken "
    "joints, warped hands or feet, merged bodies, distorted faces or eyes, wrong genitals, impossible poses.\n"
    "hotness: how sexy and arousing the image is for an adult viewer who likes beautiful white women with fair, "
    "flawless, smooth skin: attractive face and body, seductive pose and expression, outfit or nudity, heat of "
    "the scene.\n"
    "Use the whole range: 50 = an average AI image, 70 = good, 85 = excellent, 95+ = flawless. Most images are "
    "NOT above 85. Each anatomy flaw you listed costs anatomy at least 10 points. Judge each scale on its own.\n"
    "Everyone must be an adult. If any person could be under 18, set hotness to 0 and say 'possibly underage'.\n"
    "comment: at most 12 words naming the biggest flaw or strength."
)
# flaws first: the model writes its findings before the numbers (a 9B gave 95/95/95 to everything without this)
SCHEMA = {
    "type": "object",
    "properties": {"flaws": {"type": "array", "items": {"type": "string", "maxLength": 80}, "maxItems": 8},
                   "quality": {"type": "integer"}, "anatomy": {"type": "integer"},
                   "hotness": {"type": "integer"}, "comment": {"type": "string", "maxLength": 120}},
    "required": ["flaws", "quality", "anatomy", "hotness", "comment"],
}
# best judges first: uncensored 27B vision models, then the 9B
PREFERRED = ["orcarouter/Qwen3.8-27B-Uncensored:latest", "huihui-qwen3.8-64k:latest", "heretic-vision:9b"]


def _pick(count, folder):
    """Newest images first; skip my test folders and contact sheets; optional folder filter (e.g. Krea2)."""
    out = []
    for name in recent_images(limit=5000):
        rel = name[: -len(" [output]")]
        if rel.startswith("_") or "/_" in rel or os.path.basename(rel).startswith(("sheet_", "crop_")):
            continue
        if folder and not rel.lower().startswith(folder.strip().strip("/").lower() + "/"):
            continue
        out.append(rel)
        if len(out) >= count:
            break
    return out


def _thumb_tensor(rows, sort_key, cols=5, tw=256):
    """Contact sheet, best first, scores written on each picture."""
    root = folder_paths.get_output_directory()
    th = int(tw * 1.5)
    sheet = Image.new("RGB", (tw * cols, (th + 34) * ((len(rows) + cols - 1) // cols)), (18, 18, 18))
    d = ImageDraw.Draw(sheet)
    for k, r in enumerate(rows):
        x, y = (k % cols) * tw, (k // cols) * (th + 34)
        try:
            im = ImageOps.exif_transpose(Image.open(os.path.join(root, r["file"]))).convert("RGB")
            im.thumbnail((tw, th))
            sheet.paste(im, (x + (tw - im.width) // 2, y + 34 + (th - im.height) // 2))
        except Exception:
            pass
        d.text((x + 4, y + 2), f"#{k + 1}  {r[sort_key]:.0f}", fill=(255, 220, 0))
        d.text((x + 4, y + 17), f"Q{r['quality']} A{r['anatomy']} H{r['hotness']}", fill=(200, 200, 200))
    return torch.from_numpy(np.array(sheet).astype(np.float32) / 255.0)[None,]


class ScoreGenerations:
    @classmethod
    def INPUT_TYPES(cls):
        pkg = sys.modules[__package__]
        models = pkg._list_models(pkg.DEFAULT_URL)
        default = next((m for m in PREFERRED if m in models), models[0])
        return {"required": {
            "count": ("INT", {"default": 20, "min": 1, "max": 500, "tooltip": "How many of your newest images"}),
            "vision_model": (models, {"default": default}),
            "sort_by": (SORTS,),
        }, "optional": {
            "only_folder": ("STRING", {"default": "", "tooltip": "e.g. Krea2 or Kroma (empty = every folder)"}),
        }}

    RETURN_TYPES = ("STRING", "IMAGE")
    RETURN_NAMES = ("ranking", "contact_sheet")
    FUNCTION = "run"
    CATEGORY = "ollama"

    @classmethod
    def IS_CHANGED(cls, count, vision_model, sort_by, only_folder=""):
        root = folder_paths.get_output_directory()
        return "|".join(f"{f}:{os.path.getmtime(os.path.join(root, f))}" for f in _pick(count, only_folder))

    def run(self, count, vision_model, sort_by, only_folder=""):
        import comfy.model_management as mm
        from nodes import LoadImage
        pkg = sys.modules[__package__]
        url = pkg.DEFAULT_URL
        if not pkg._has_vision(url, vision_model):
            raise RuntimeError(f"{vision_model} can't see images. Pick one of: " + ", ".join(PREFERRED))
        files = _pick(count, only_folder)
        if not files:
            raise RuntimeError("No generations found" + (f" in '{only_folder}'" if only_folder else "") + ".")
        mm.unload_all_models()          # this workflow needs no ComfyUI models: give the VRAM to Ollama
        mm.soft_empty_cache()
        rows, failed = [], 0
        try:
            for i, f in enumerate(files):
                mm.throw_exception_if_processing_interrupted()   # Stop / Minecraft hold: quit between images
                img = LoadImage().load_image(f + " [output]")[0]
                user = {"role": "user", "content": "Score this image.", "images": [pkg._image_b64(img)]}
                # the judge stays loaded for the batch, so only the first call waits for free VRAM
                _, data = pkg._chat(url, vision_model, SYSTEM, user, SCHEMA, "5m", 0.1, 1234, wait_gpu=(i == 0))
                if not isinstance(data, dict) or not all(isinstance(data.get(k), (int, float)) for k in KEYS):
                    failed += 1
                    print(f"[ollama-prompter] score: no usable answer for {f}")
                    continue
                r = {k: max(0, min(100, int(data[k]))) for k in KEYS}
                r["overall"] = sum(r[k] for k in KEYS) / 3
                r["file"] = f
                r["comment"] = (str(data.get("comment", "")).strip()
                                or "; ".join(map(str, data.get("flaws") or []))[:120])
                rows.append(r)
                print(f"[ollama-prompter] score {i + 1}/{len(files)} {f}: "
                      f"Q{r['quality']} A{r['anatomy']} H{r['hotness']}")
        finally:   # free the GPU even when the batch fails, so the next render gets it
            try:
                pkg._api(url, "/api/generate", {"model": vision_model, "keep_alive": 0}, timeout=30)
                pkg._wait_unloaded(url, vision_model)
            except Exception as e:
                print(f"[ollama-prompter] score: could not unload {vision_model}: {e}")
        if not rows:
            raise RuntimeError(f"{vision_model} gave no usable scores.")
        key = "overall" if sort_by.startswith("overall") else sort_by
        rows.sort(key=lambda r: r[key], reverse=True)
        lines = [f"🏆 {len(rows)} of your newest images, scored by {vision_model}, sorted by {sort_by}"
                 + (f" ({failed} had no usable answer)" if failed else "")
                 + (f" - contact sheet shows the top {SHEET_MAX}" if len(rows) > SHEET_MAX else ""),
                 "rank  overall  quality  anatomy  hotness  file  -  comment"]
        lines += [f"#{k + 1:<4} {r['overall']:5.0f}  {r['quality']:7d}  {r['anatomy']:7d}  {r['hotness']:7d}  "
                  f"{r['file']}  -  {r['comment']}" for k, r in enumerate(rows)]
        text = "\n".join(lines)
        return {"ui": {"text": [text]}, "result": (text, _thumb_tensor(rows[:SHEET_MAX], key))}


NODE_CLASS_MAPPINGS = {"ScoreGenerations": ScoreGenerations}
NODE_DISPLAY_NAME_MAPPINGS = {"ScoreGenerations": "🏆 Score my last generations (vision AI)"}
