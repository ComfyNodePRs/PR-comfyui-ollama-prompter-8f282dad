"""🧑 Scene Face Swap - face source + guard (Claude, 2026-12-14).

Loads the face photo for the Scene Face Swap workflow and writes the swap instruction for Krea 2 Identity Edit.
Rules (fixed, not settings):
- Minor-coded scenes are always refused.
- A face from a REAL photo (no generation data in the file) only goes into non-explicit scenes: no sexual
  deepfakes of real people. Faces from your own AI generations (they carry ComfyUI/A1111 data) have no limit.
"""
import os
import re

import numpy as np
import torch
from PIL import Image, ImageOps

import folder_paths
from .image_to_prompt import all_images

_MINOR = re.compile(r"\b(loli\w*|shota\w*|child\w*|kid|kids|toddler\w*|infant|underage|preteen|pre-teen|teen\b|teenage\w*|"
                    r"young girl|young boy|little girl|little boy|schoolgirl|elementary school\w*|middle school\w*|"
                    r"aged down|age regression)\b", re.I)
_EXPLICIT = re.compile(r"\b(nsfw|nude|nudity|naked|topless|bottomless|nipples?|areolae?|breasts? out|bare breasts?|"
                       r"pussy|vagina\w*|vulva|labia|penis|cock|dick|testicles|anus|anal|sex|sexual|intercourse|"
                       r"penetrat\w*|fuck\w*|cum\w*|creampie|bukkake|blowjob|fellatio|handjob|cunnilingus|masturbat\w*|"
                       r"orgasm\w*|porn\w*|hentai|explicit|uncensored|lingerie|thong|spread legs|missionary|doggystyle|"
                       r"cowgirl position|69|bdsm|bondage|erotic\w*|undress\w*|see-through|pubic\w*)\b", re.I)


def _is_ai_made(path):
    """True when the file carries generation data (it's one of your AI images, not a real photo)."""
    try:
        info = Image.open(path).info or {}
    except Exception:
        return False
    if "baked_geninfo" in info or "Generation info bake" in str(info.get("parameters", "")):
        return False   # info added later by Generation Info Bake: unverified, treated like a real photo
    return any(k in info for k in ("prompt", "workflow", "parameters", "ai_prompt"))


class SceneFaceSource:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "face": (all_images(), {"image_upload": True, "image_folder": "input",
                                    "tooltip": "The face to put into the scene. A real photo, or one of your generations."}),
            "scene_prompt": ("STRING", {"forceInput": True}),
            "who": (["the woman", "the man", "the person"], {"default": "the woman"}),
            "swap": (["face and hair (head swap)", "face only (keep the scene's hair)"], {"default": "face and hair (head swap)"}),
            "extra": ("STRING", {"multiline": True, "default": "",
                                 "tooltip": "Optional extra instruction, e.g. 'keep her smile', 'freckles'"}),
        }}

    RETURN_TYPES = ("IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("face", "instruction", "info")
    FUNCTION = "run"
    CATEGORY = "Ollama Prompter"

    @classmethod
    def IS_CHANGED(cls, face, **kw):
        p = folder_paths.get_annotated_filepath(face)
        return os.path.getmtime(p) if os.path.exists(p) else face

    @classmethod
    def VALIDATE_INPUTS(cls, face, **kw):
        return True

    def run(self, face, scene_prompt, who, swap, extra=""):
        if not folder_paths.exists_annotated_filepath(face):
            raise ValueError(f"Face image not found: {face}")
        path = folder_paths.get_annotated_filepath(face)
        scene = scene_prompt or ""
        if _MINOR.search(scene) or _MINOR.search(extra or ""):
            raise ValueError("Scene Face Swap: this scene reads as involving a minor. Refused.")
        ai = _is_ai_made(path)
        hit = _EXPLICIT.search(scene) or _EXPLICIT.search(extra or "")
        if hit and not ai:
            raise ValueError(
                "Scene Face Swap: the face is a real photo (no generation data) and the scene is explicit "
                f"('{hit.group(0)}'). Real people's faces only go into non-explicit scenes. "
                "Use a non-explicit scene, or a face from one of your own AI generations.")
        img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        t = torch.from_numpy(np.array(img).astype(np.float32) / 255.0)[None,]
        part = "face and hair" if swap.startswith("face and hair") else "face"
        keep = (" Replace all of the hair too: the hairstyle, hair length and hair colour are exactly those of the "
                "person in image 2, and none of the hair from image 1 remains." if part == "face and hair"
                else " Keep the hairstyle and hair colour from image 1.")
        instr = (f"Swap {who}'s {part} in image 1 with the {part} of the person in image 2. Preserve the exact facial "
                 f"identity of the person in image 2. Keep everything else from image 1 exactly the same: the pose, body, "
                 f"outfit, expression, camera angle, framing, lighting, colours and background.{keep}")
        if extra.strip():
            instr += " " + extra.strip()
        info = f"face: {'AI generation' if ai else 'real photo'} · {img.width}x{img.height} · swap: {part}"
        print("[ollama-prompter] scene face swap:", info)
        return (t, instr, info)


NODE_CLASS_MAPPINGS = {"SceneFaceSource": SceneFaceSource}
NODE_DISPLAY_NAME_MAPPINGS = {"SceneFaceSource": "🧑 Scene Face Swap - face + instruction"}
