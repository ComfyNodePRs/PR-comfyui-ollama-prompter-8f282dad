"""🖼 Load Image (newest generations first) (Claude, 2026-12-14).
Drop-in for LoadImage (same IMAGE + MASK outputs) whose list holds every generation (all output subfolders,
newest first) and then the input folder. use_newest_generation = always take the latest generation at run time."""
import hashlib
import os

import numpy as np
import torch
from PIL import Image, ImageOps

import folder_paths
from .image_to_prompt import all_images, _newest


class LoadImageNewest:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": (all_images(), {"image_upload": True, "image_folder": "output"})},
                "optional": {"use_newest_generation": ("BOOLEAN", {"default": False,
                             "tooltip": "true = ignore the pick and use your latest generation every run"})}}

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("IMAGE", "MASK")
    FUNCTION = "load"
    CATEGORY = "image"

    @classmethod
    def IS_CHANGED(cls, image, use_newest_generation=False):
        if use_newest_generation:
            image = _newest() or image
        p = folder_paths.get_annotated_filepath(image)
        if not os.path.exists(p):
            return image
        h = hashlib.sha256()
        with open(p, "rb") as f:
            h.update(f.read())
        return h.hexdigest()

    @classmethod
    def VALIDATE_INPUTS(cls, image, use_newest_generation=False):
        return True

    def load(self, image, use_newest_generation=False):
        if use_newest_generation:
            image = _newest() or image
        if not folder_paths.exists_annotated_filepath(image):
            raise ValueError(f"Image not found: {image}")
        img = ImageOps.exif_transpose(Image.open(folder_paths.get_annotated_filepath(image)))
        rgb = torch.from_numpy(np.array(img.convert("RGB")).astype(np.float32) / 255.0)[None,]
        if "A" in img.getbands():
            mask = 1.0 - torch.from_numpy(np.array(img.getchannel("A")).astype(np.float32) / 255.0)
        else:
            mask = torch.zeros((img.height, img.width), dtype=torch.float32)
        print("[ollama-prompter] load image:", image)
        return (rgb, mask.unsqueeze(0))


NODE_CLASS_MAPPINGS = {"LoadImageNewest": LoadImageNewest}
NODE_DISPLAY_NAME_MAPPINGS = {"LoadImageNewest": "🖼 Load Image (newest generations first)"}
