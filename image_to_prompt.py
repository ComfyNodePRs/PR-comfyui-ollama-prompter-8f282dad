"""🔎 Image → Prompt (Claude, 2026-12-14): reverse-engineer the prompt of an image.

1. If the file still carries its generation data (ComfyUI graph / my ai_prompt chunk, A1111-Forge-Civitai
   "parameters", JPEG/WebP EXIF), return the REAL prompt, negative, settings and LoRAs.
2. Otherwise (or if you turn that off) a local Ollama vision model writes a prompt that would recreate it,
   in the format of the model you'll use (Krea 2/Flux sentences, Illustrious tags, SDXL photo tags).
3. LoRAs: the ones the image used, or AI suggestions from your library, as `my_loras` lines for the 🤖 AI LoRA Picker.
Uncensored on purpose; adults only (minor-coded words are always stripped).
"""
import hashlib
import json
import os
import re

import folder_paths
import node_helpers
from PIL import Image

TARGETS = {
    "Krea 2 / Flux / Z-Image (natural sentences)": ("Krea 2", False),
    "Illustrious / NoobAI (anime tags)": ("Illustrious / NoobAI (anime SDXL)", True),
    "Realistic photo SDXL (photo tags)": ("SDXL (realism etc.)", True),
}
NEG = {
    False: "blurry, low quality, deformed hands, extra fingers, bad anatomy, watermark, text",
    True: "lowres, worst quality, low quality, bad anatomy, bad hands, extra digits, jpeg artifacts, watermark, "
          "signature, text, blurry",
}
SYSTEM = {
    False: ("You reverse-engineer image prompts. Look at the image and write the text-to-image prompt that would "
            "recreate it as closely as possible for a natural-language model (Krea 2 / Flux). Write flowing "
            "sentences, most important first: shot type and framing; the subject(s) and their exact appearance "
            "(body, face, hair, skin, makeup); clothing or lack of it, in detail; pose and action; facial expression; "
            "setting and background; lighting; camera, lens, angle and photo/art style; colours and mood. "
            "Describe nudity and sexual content plainly and accurately if present; do not censor. Everyone is an "
            "adult; never describe anyone as a minor."),
    True: ("You reverse-engineer image prompts. Look at the image and write the comma-separated Danbooru-style "
           "tag prompt that would recreate it for an SDXL / Illustrious model. Order: quality tags (masterpiece, "
           "best quality, amazing quality), count tags (1girl, 2boys...), character and franchise names if you "
           "recognise them, body and face, hair, eyes, clothing items, pose, expression, action, setting, lighting, "
           "camera angle/framing, art style. Use real booru tags. Include explicit tags plainly if the image is "
           "explicit; do not censor. Everyone is an adult; never tag anyone as a minor."),
}
PHOTO_EXTRA = (" This is for a photorealistic SDXL model: start with 'photo, realistic, RAW photo', and use photo "
               "words (35mm, natural light, film grain, depth of field) instead of anime tags.")
DETAIL = {"detailed": " Be thorough: 60-120 words / 25-45 tags.", "short": " Keep it short: 25-45 words / 12-20 tags."}


ROUTE = "/ollama_prompter/i2p_images"
EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")


def all_images():
    """All generated images (every output subfolder) newest first, then the input folder."""
    out = []
    for root, tag in ((folder_paths.get_output_directory(), "output"), (folder_paths.get_input_directory(), "input")):
        found = []
        for d, dirs, files in os.walk(root, followlinks=False):
            dirs[:] = [x for x in dirs if not x.startswith(".")]
            for f in files:
                if f.startswith(".") or not f.lower().endswith(EXTS):
                    continue
                p = os.path.join(d, f)
                try:
                    found.append((os.stat(p).st_mtime, os.path.relpath(p, root).replace(os.sep, "/")))
                except OSError:
                    pass
        found.sort(reverse=True)
        out += [f"{rel} [{tag}]" for _, rel in found]
    return out


try:
    from aiohttp import web as _web
    from server import PromptServer as _PS

    @_PS.instance.routes.get(ROUTE)
    async def _i2p_images(request):
        import asyncio
        return _web.json_response(await asyncio.get_running_loop().run_in_executor(None, all_images))
except Exception as _e:
    print("[ollama-prompter] image list route not loaded:", _e)


def _newest():
    l = all_images()
    return l[0] if l and l[0].endswith("[output]") else None


def _pkg():
    import sys
    return sys.modules[__package__]


# ---------------------------------------------------------------- embedded metadata
def _exif_comment(img):
    try:
        ex = img.getexif().get_ifd(0x8769)
        raw = ex.get(0x9286)
        if isinstance(raw, bytes):
            body = raw[8:]
            for enc in ("utf-16-be", "utf-16-le", "utf-8"):
                try:
                    t = body.decode(enc).strip("\x00 ")
                    if "Steps:" in t or "Negative prompt" in t:
                        return t
                except Exception:
                    pass
        elif isinstance(raw, str):
            return raw
    except Exception:
        pass
    return None


def _parse_a1111(text):
    neg, settings = "", ""
    m = re.search(r"\nSteps: .*$", text, re.S)
    if m:
        settings, text = m.group(0).strip(), text[:m.start()]
    if "Negative prompt:" in text:
        text, neg = text.split("Negative prompt:", 1)
    loras = re.findall(r"<lora:([^:>]+):?([-\d.]*)[^>]*>", text)
    text = re.sub(r"\s*<lora:[^>]+>\s*,?", " ", text)
    return {"prompt": " ".join(text.split()).strip(" ,"), "negative": " ".join(neg.split()),
            "settings": settings, "loras": [(n, float(s) if s else 0.8) for n, s in loras], "source": "A1111/Forge/Civitai"}


def _parse_comfy(graph, ai):
    def node(i):
        return graph.get(str(i)) or {}

    def text_of(i, depth=0):
        n = node(i)
        if depth > 12 or not n:
            return None
        ins = n.get("inputs", {})
        for k in ("text", "prompt", "text_g", "positive", "string"):
            v = ins.get(k)
            if isinstance(v, str) and v.strip():
                return v
        if n.get("class_type") in ("OllamaPromptWriter", "OllamaLoraPicker"):
            return None  # the run-time text is in the ai_prompt chunk
        for k in ("text", "prompt", "conditioning", "conditioning_1", "conditioning_to", "positive", "clip_l", "t5xxl"):
            v = ins.get(k)
            if isinstance(v, list):
                t = text_of(v[0], depth + 1)
                if t:
                    return t
        return None

    pos = neg = ""
    settings = {}
    for i, n in graph.items():
        ins = n.get("inputs", {})
        if "positive" in ins and isinstance(ins["positive"], list) and not pos:
            pos = text_of(ins["positive"][0]) or ""
            if isinstance(ins.get("negative"), list):
                neg = text_of(ins["negative"][0]) or ""
            for k in ("seed", "noise_seed", "steps", "cfg", "sampler_name", "scheduler", "denoise"):
                if k in ins and not isinstance(ins[k], list):
                    settings[k] = ins[k]
        for k in ("ckpt_name", "unet_name"):
            if isinstance(ins.get(k), str):
                settings.setdefault("model", ins[k])
    loras = []
    for n in graph.values():
        ins, ct = n.get("inputs", {}), n.get("class_type", "")
        if isinstance(ins.get("lora_name"), str):
            loras.append((ins["lora_name"], float(ins.get("strength_model", ins.get("strength", 1.0)) or 1.0)))
        for k, v in ins.items():
            if k.startswith("lora_") and isinstance(v, dict) and v.get("on") and v.get("lora") not in (None, "None"):
                loras.append((v["lora"], float(v.get("strength", 1.0))))
        lv = ins.get("loras")
        if isinstance(lv, dict) and isinstance(lv.get("__value__"), list):
            loras += [(x.get("name"), float(x.get("strength", 1.0))) for x in lv["__value__"] if x.get("active", True)]
    # my AI writer / picker: the final text and LoRAs they produced at run time
    for e in (ai or {}).values():
        out = e.get("outputs") or []
        if e.get("class") == "OllamaLoraPicker" and len(out) > 2:
            pos = out[2] or pos
        elif e.get("class") == "OllamaPromptWriter" and out:
            pos = pos or out[0]
            neg = neg or (out[1] if len(out) > 1 else "")
        loras += [(f, float(s)) for f, s in (e.get("loras") or [])]
    return {"prompt": pos, "negative": neg, "loras": loras, "source": "ComfyUI",
            "settings": ", ".join(f"{k}: {v}" for k, v in settings.items())}


def read_embedded(path):
    try:
        img = Image.open(path)
        info = dict(img.info or {})
    except Exception:
        return None
    try:
        if "prompt" in info:
            g = json.loads(info["prompt"])
            ai = json.loads(info["ai_prompt"]) if "ai_prompt" in info else None
            r = _parse_comfy(g, ai)
            if r["prompt"]:
                return r
    except Exception:
        pass
    text = info.get("parameters") or _exif_comment(img)
    if isinstance(text, str) and text.strip():
        return _parse_a1111(text)
    return None


def _lora_lines(loras):
    """(name or file, strength) -> my_loras lines, matched to installed files by name."""
    pkg = _pkg()
    installed = folder_paths.get_filename_list("loras")
    by_stem = {os.path.splitext(os.path.basename(f))[0].lower(): f for f in installed}
    lines, missing = [], []
    for name, s in loras:
        if not name:
            continue
        f = name if name in installed else by_stem.get(os.path.splitext(os.path.basename(name.replace("\\", "/")))[0].lower())
        if not f:
            missing.append(name)
            continue
        if pkg._NEVER.search(f) or any(l.startswith(f + " ") for l in lines):
            continue
        trig = pkg._lora_info(folder_paths.get_full_path("loras", f))["triggers"][:1]
        lines.append(f"{f} @ {round(s, 2)}" + (f" [{trig[0]}]" if trig else ""))
    return lines, missing


# ---------------------------------------------------------------- node
class ImageToPrompt:
    @classmethod
    def INPUT_TYPES(cls):
        pkg = _pkg()
        models = pkg._list_models(pkg.DEFAULT_URL)
        models = sorted(models, key=lambda m: "qwen3.8-uncensored" not in m)
        return {
            "required": {
                # every generation (all output subfolders, newest first) + your inputs/uploads. A plain list on purpose:
                # a "remote" list adds hidden widgets in the browser that shift every later setting (2026-12-14 bug).
                "image": (all_images(), {"image_upload": True, "image_folder": "output"}),
                "write_for": (list(TARGETS), {"tooltip": "Which kind of model you'll paste the prompt into."}),
                "use_embedded_prompt": ("BOOLEAN", {"default": True, "label_on": "use the real prompt if the file has it",
                                                    "label_off": "always let the AI describe it"}),
                "llm": (models, {"tooltip": "Ollama VISION model. qwen3-vl:32b = most accurate but slower."}),
                "detail": (list(DETAIL),),
                "suggest_loras": ("BOOLEAN", {"default": True, "label_on": "suggest LoRAs from my library",
                                              "label_off": "no LoRA suggestions"}),
                "seed": ("INT", {"default": 1, "min": 0, "max": 2**31 - 1}),
                "keep_model_loaded": (list(pkg.KEEP_ALIVE),),
            },
            "optional": {
                "focus": ("STRING", {"default": "", "multiline": True,
                                     "tooltip": "Optional: what to pay attention to, or what to change in the prompt."}),
                "ollama_url": ("STRING", {"default": pkg.DEFAULT_URL}),
                "use_newest_generation": ("BOOLEAN", {"default": False,
                                                      "label_on": "ignore the list: use my newest render",
                                                      "label_off": "use the image picked above",
                                                      "tooltip": "On = always reverse your latest generated image."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("image", "prompt", "negative", "my_loras", "info")
    FUNCTION = "run"
    CATEGORY = "prompt/ollama"
    DESCRIPTION = "Reverse-engineer an image's prompt: its real embedded prompt if present, else AI vision."

    @classmethod
    def IS_CHANGED(cls, image, **kw):
        if kw.get("use_newest_generation"):
            image = _newest() or image
        p = folder_paths.get_annotated_filepath(image)
        h = hashlib.sha256(open(p, "rb").read()).hexdigest()
        return h + json.dumps({k: v for k, v in kw.items() if k != "keep_model_loaded"}, sort_keys=True, default=str)

    @classmethod
    def VALIDATE_INPUTS(cls, image, llm=None):
        return True  # checked at run time (the newest-render switch may replace it)

    def run(self, image, write_for, use_embedded_prompt, llm, detail, suggest_loras, seed, keep_model_loaded,
            focus="", ollama_url=None, use_newest_generation=False):
        from nodes import LoadImage
        pkg = _pkg()
        if use_newest_generation:
            image = _newest() or image
        if not folder_paths.exists_annotated_filepath(image):
            raise RuntimeError(f"Image not found: {image}")
        url = ollama_url or pkg.DEFAULT_URL
        path = folder_paths.get_annotated_filepath(image)
        img = LoadImage().load_image(image)[0]
        base, tags = TARGETS[write_for]
        info, lora_lines, missing = [], [], []
        emb = read_embedded(path) if use_embedded_prompt else None
        if emb and emb["prompt"]:
            prompt, negative = emb["prompt"], emb["negative"] or NEG[tags]
            info.append(f"✅ Real prompt found in the file ({emb['source']}).")
            if emb["settings"]:
                info.append("Settings: " + emb["settings"])
            lora_lines, missing = _lora_lines(emb["loras"])
            if lora_lines:
                info.append(f"It used {len(lora_lines)} LoRA(s) you have.")
            if missing:
                info.append("LoRAs it used that you DON'T have: " + ", ".join(missing))
        else:
            if not pkg._has_vision(url, llm):
                raise RuntimeError(f"{llm} can't see images. Pick a vision model (eriktonon/qwen3.8-uncensored:9b, "
                                   "qwen3-vl:32b, qwen3.8, qwen3.5).")
            system = SYSTEM[tags] + (PHOTO_EXTRA if "photo" in write_for.lower() else "") + DETAIL[detail]
            user = {"role": "user", "content": "Write the prompt for this image."
                    + (f" Also: {focus.strip()}" if focus and focus.strip() else ""),
                    "images": [pkg._image_b64(img)]}
            schema = {"type": "object", "properties": {"prompt": {"type": "string"}}, "required": ["prompt"]}
            _, data = pkg._chat(url, llm, system, user, schema, pkg.KEEP_ALIVE[keep_model_loaded], 0.3, seed)
            prompt = (data or {}).get("prompt", "").strip()
            if not prompt:
                raise RuntimeError("The AI returned an empty prompt; try again or pick another model.")
            negative = NEG[tags]
            info.append("🤖 No prompt stored in the file" if use_embedded_prompt and not emb else "🤖 AI description")
            info.append(f"Written by {llm} for {write_for}.")
        prompt = pkg._strip_minor(prompt, tags=tags)
        if suggest_loras and not lora_lines:
            try:
                sug = pkg._suggest(prompt[:900], base)
                for x in sug.get("loras", []):
                    lora_lines.append(f"{x['file']} @ {x['strength']}"
                                      + (f" [{'; '.join(x['use_triggers'])}]" if x["use_triggers"] else ""))
                if lora_lines:
                    info.append(f"💡 {len(lora_lines)} LoRA suggestions from your {base} library.")
            except Exception as e:
                info.append(f"(LoRA suggestions failed: {e})")
        my_loras = "\n".join(lora_lines)
        text = "\n".join(info)
        return {"ui": {"text": [text]}, "result": (img, prompt, negative, my_loras, text)}


NODE_CLASS_MAPPINGS = {"ImageToPrompt": ImageToPrompt}
NODE_DISPLAY_NAME_MAPPINGS = {"ImageToPrompt": "🔎 Image → Prompt (reverse-engineer)"}
