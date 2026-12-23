"""🧾 Generation Info Bake (Claude, 2026-12-18): writes generation info into old generations that lost it
(e.g. from a previous install), so Civitai, galleries and the LoRA guide can read them.

- One picture or a whole folder (input/<folder>, subfolders included).
- Writes A1111-style 'parameters' (the format Civitai and most tools read): prompt, negative, steps, sampler, cfg, seed,
  size, model, LoRAs (+ AutoV2 hashes when the file is found here). Leave the prompt empty and the local vision AI
  describes the picture instead.
- Pixels are kept exactly (lossless PNG). Saved to output/Baked/ ; the original file is never touched.
- Rules (fixed): every baked file is marked 'Baked: Generation info bake'. The face nodes (Face Copycat, Scene Face Swap) treat baked
  files as unverified (like a real photo), so this can't be used to pass a real photo off as a generation.
  Minor-coded prompts are refused.
"""
import base64, hashlib, io, json, os, urllib.request

from PIL import Image, ImageOps
from PIL.PngImagePlugin import PngInfo

import folder_paths
from .image_to_prompt import all_images
from .scene_swap import _MINOR

OLLAMA = "http://127.0.0.1:11434"
MARK = "Baked: Generation info bake (info added later; original settings may be unknown)"
EXT = (".png", ".jpg", ".jpeg", ".webp")
_HASH = {}
DESCRIBE = ("Write a Stable Diffusion style prompt that would recreate this exact picture. One paragraph of "
            "comma-separated phrases: subject and how many people, their appearance, hair, body, clothing or nudity, "
            "pose and action, expression, setting and background, lighting, camera angle and framing, photo or art "
            "style. Be accurate and explicit, describe only what is visible, no preamble, no quotes.")


def _vision_models():
    try:
        d = json.loads(urllib.request.urlopen(OLLAMA + "/api/tags", timeout=5).read())
        names = [m["name"] for m in d.get("models", [])]
        vis = [n for n in names if "vision" in n or "-vl" in n or "llava" in n]
        return vis or names or ["heretic-vision:9b"]
    except Exception:
        return ["heretic-vision:9b", "qwen3-vl:32b"]


def _find(name):
    """AutoV2 hash (sha256[:10]) of a model/LoRA file found by name here, else ''."""
    n = name.strip()
    if not n:
        return ""
    if n in _HASH:
        return _HASH[n]
    h = ""
    for kind in ("loras", "checkpoints", "diffusion_models", "unet"):
        try:
            files = folder_paths.get_filename_list(kind)
        except Exception:
            continue
        hit = next((f for f in files if os.path.splitext(os.path.basename(f))[0].lower() == os.path.splitext(os.path.basename(n))[0].lower()), None)
        if hit:
            sha = hashlib.sha256()
            with open(folder_paths.get_full_path(kind, hit), "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 24), b""):
                    sha.update(chunk)
            h = sha.hexdigest()[:10]
            break
    _HASH[n] = h
    return h


def _describe(img, model):
    b = io.BytesIO()
    im = img.copy()
    im.thumbnail((1024, 1024))
    im.convert("RGB").save(b, "JPEG", quality=90)
    body = {"model": model, "prompt": DESCRIBE, "images": [base64.b64encode(b.getvalue()).decode()],
            "stream": False, "think": False, "keep_alive": "2m", "options": {"temperature": 0.3}}
    r = urllib.request.Request(OLLAMA + "/api/generate", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=300).read()).get("response", "").strip().strip('"')


class GenInfoBake:
    CATEGORY = "Ollama Prompter"
    FUNCTION = "run"
    OUTPUT_NODE = True
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report",)
    DESCRIPTION = "Bakes generation info into old generations (one picture or a folder). Saves copies to output/Baked/."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "mode": (["one picture", "whole folder"], {"default": "one picture"}),
            "image": (all_images(), {"image_upload": True, "tooltip": "Used in 'one picture' mode."}),
            "folder": ("STRING", {"default": "old_gens", "tooltip": "Used in 'whole folder' mode: a folder inside ComfyUI's input/ (subfolders too)."}),
            "prompt": ("STRING", {"multiline": True, "default": "", "tooltip": "The original prompt if you know it. Empty = the vision AI describes the picture."}),
            "negative_prompt": ("STRING", {"multiline": True, "default": ""}),
            "model": ("STRING", {"default": "", "tooltip": "Checkpoint/model name, e.g. CyberRealisticXLPlay_V10. Hash added if the file is here."}),
            "loras": ("STRING", {"default": "", "tooltip": "name:weight, name:weight  (e.g. snofs_krea_v1_6:0.8)"}),
            "sampler": ("STRING", {"default": ""}),
            "steps": ("INT", {"default": 0, "min": 0, "max": 500, "tooltip": "0 = unknown (left out)"}),
            "cfg": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 50.0, "step": 0.1, "tooltip": "0 = unknown (left out)"}),
            "seed": ("INT", {"default": -1, "min": -1, "max": 0xFFFFFFFFFFFFFFFF, "tooltip": "-1 = unknown (left out)"}),
            "vision_model": (_vision_models(),),
            "skip_if_has_info": ("BOOLEAN", {"default": True, "tooltip": "Leave pictures that already carry generation info alone."}),
        }}

    @classmethod
    def IS_CHANGED(cls, **kw):
        return float("nan")

    @classmethod
    def VALIDATE_INPUTS(cls, image, **kw):
        return True

    def _files(self, mode, image, folder):
        if mode == "one picture":
            if not folder_paths.exists_annotated_filepath(image):
                raise ValueError(f"Image not found: {image}")
            return [folder_paths.get_annotated_filepath(image)]
        base = os.path.realpath(folder_paths.get_input_directory())
        root = os.path.realpath(os.path.join(base, folder.strip().strip("/")))
        if not root.startswith(base) or not os.path.isdir(root):
            raise ValueError(f"Folder not found inside input/: {folder}")
        out = []
        for d, _, fs in os.walk(root):
            out += [os.path.join(d, f) for f in sorted(fs) if f.lower().endswith(EXT)]
        if not out:
            raise ValueError(f"No pictures in input/{folder}")
        return out

    def run(self, mode, image, folder, prompt, negative_prompt, model, loras, sampler, steps, cfg, seed,
            vision_model, skip_if_has_info):
        if _MINOR.search(prompt or ""):
            raise ValueError("Generation Info Bake: the prompt reads as involving a minor. Refused.")
        outdir = os.path.join(folder_paths.get_output_directory(), "Baked")
        os.makedirs(outdir, exist_ok=True)
        lora_list = [x.strip() for x in (loras or "").split(",") if x.strip()]
        lora_hashes = []
        for l in lora_list:
            name = l.split(":")[0].strip()
            h = _find(name)
            if h:
                lora_hashes.append(f"{os.path.splitext(os.path.basename(name))[0]}: {h}")
        model_hash = _find(model) if model.strip() else ""
        report, previews = [], []
        for path in self._files(mode, image, folder):
            name = os.path.basename(path)
            try:
                img = Image.open(path)
                info = img.info or {}
                if skip_if_has_info and any(k in info for k in ("prompt", "workflow", "parameters")):
                    report.append(f"skipped (already has info): {name}")
                    continue
                img = ImageOps.exif_transpose(img)
                text = prompt.strip()
                how = "your prompt"
                if not text:
                    text = _describe(img, vision_model)
                    how = f"described by {vision_model}"
                if _MINOR.search(text):
                    report.append(f"REFUSED (minor-coded): {name}")
                    continue
                if lora_list:
                    text += " " + " ".join(f"<lora:{os.path.splitext(os.path.basename(l.split(':')[0].strip()))[0]}:{(l.split(':')[1].strip() if ':' in l else '1')}>" for l in lora_list)
                fields = []
                if steps: fields.append(f"Steps: {steps}")
                if sampler.strip(): fields.append(f"Sampler: {sampler.strip()}")
                if cfg: fields.append(f"CFG scale: {cfg:g}")
                if seed >= 0: fields.append(f"Seed: {seed}")
                fields.append(f"Size: {img.width}x{img.height}")
                if model_hash: fields.append(f"Model hash: {model_hash}")
                if model.strip(): fields.append(f"Model: {model.strip()}")
                if lora_hashes: fields.append('Lora hashes: "' + ", ".join(lora_hashes) + '"')
                fields.append(MARK)
                params = text + ("\nNegative prompt: " + negative_prompt.strip() if negative_prompt.strip() else "") + "\n" + ", ".join(fields)
                pi = PngInfo()
                pi.add_text("parameters", params)
                pi.add_text("baked_geninfo", json.dumps({"source_file": name, "prompt_from": how, "model": model,
                                                         "loras": lora_list, "baked_by": "Generation info bake"}))
                stem = os.path.splitext(name)[0]
                out = os.path.join(outdir, stem + ".png")
                k = 1
                while os.path.exists(out):
                    out = os.path.join(outdir, f"{stem}_{k}.png"); k += 1
                img.save(out, "PNG", pnginfo=pi, compress_level=4)
                previews.append({"filename": os.path.basename(out), "subfolder": "Baked", "type": "output"})
                report.append(f"baked ({how}): {name} -> output/Baked/{os.path.basename(out)}")
            except Exception as e:
                report.append(f"ERROR {name}: {e}")
        r = f"{sum(x.startswith('baked') for x in report)} baked, {len(report)} checked\n" + "\n".join(report)
        print("[geninfo_bake]", r.splitlines()[0])
        return {"ui": {"text": [r], "images": previews[:24]}, "result": (r,)}


NODE_CLASS_MAPPINGS = {"GenInfoBake": GenInfoBake}
NODE_DISPLAY_NAME_MAPPINGS = {"GenInfoBake": "🧾 Generation Info Bake (old generations → info baked in)"}
