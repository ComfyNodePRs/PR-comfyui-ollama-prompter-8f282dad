"""🧑 NSFW Face Copycat - face source + guard (Claude, 2026-12-19).
The face goes into explicit scenes, so (fixed rules, not settings):
- Only faces from your own AI generations (files with ComfyUI/A1111 generation data). Real photos and
  Generation-Info-Bake files are refused: no sexual deepfakes of real people.
- Generations made with a private/trained person LoRA (loras/trained/) or from the LoRA training folder are refused.
- Minor-coded generations are refused."""
import json, os, re
import numpy as np, torch
from PIL import Image, ImageOps
import folder_paths
from .image_to_prompt import all_images
from .scene_swap import _MINOR, _is_ai_made

_PRIVATE = re.compile(r"(^|[/\\\s\"'(])(trained[/\\])", re.I)
_SKIP = {"system_prompt", "regex_pattern", "replace", "exclude"}


def _meta_text(path):
    info = Image.open(path).info or {}
    parts = [str(info.get("parameters", "")), str(info.get("ai_prompt", ""))]
    try:
        for node in json.loads(info.get("prompt") or "{}").values():
            for k, v in (node.get("inputs") or {}).items():
                if isinstance(v, str) and k not in _SKIP:
                    parts.append(v)
    except Exception:
        pass
    return " ".join(parts)


class NSFWFaceSource:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"face": (all_images(), {"image_upload": True, "image_folder": "input",
                 "tooltip": "A face from one of YOUR AI generations (newest first). Real photos are refused."})}}

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("face", "info")
    FUNCTION = "run"
    CATEGORY = "Ollama Prompter"

    @classmethod
    def IS_CHANGED(cls, face, **kw):
        p = folder_paths.get_annotated_filepath(face)
        return os.path.getmtime(p) if os.path.exists(p) else face

    @classmethod
    def VALIDATE_INPUTS(cls, face, **kw):
        return True

    def run(self, face):
        if not folder_paths.exists_annotated_filepath(face):
            raise ValueError(f"Face image not found: {face}")
        path = folder_paths.get_annotated_filepath(face)
        low = path.replace("\\", "/").lower()
        if not _is_ai_made(path):
            raise ValueError("NSFW Face Copycat: this picture has no (verified) generation data, so it may be a real photo. "
                             "This workflow makes explicit pictures, so it only takes faces from your own AI generations.")
        meta = _meta_text(path)
        if _MINOR.search(meta):
            raise ValueError("NSFW Face Copycat: this generation reads as involving a minor. Refused.")
        if _PRIVATE.search(meta) or "lora_training" in low:
            raise ValueError("NSFW Face Copycat: this generation uses a private/trained person LoRA (a real person). Refused.")
        img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        t = torch.from_numpy(np.array(img).astype(np.float32) / 255.0)[None,]
        info = f"face: AI generation · {img.width}x{img.height}"
        return {"ui": {"text": [info]}, "result": (t, info)}


NODE_CLASS_MAPPINGS = {"NSFWFaceSource": NSFWFaceSource}
NODE_DISPLAY_NAME_MAPPINGS = {"NSFWFaceSource": "🧑 NSFW Face Copycat - face (AI generations only)"}
