"""🖼 Load Recent Generation (Claude, 2026-12-12).

Like ComfyUI's 'Load Image (from Outputs)', but it also looks INSIDE output subfolders (Posts/, CielBleu/, Muse/, ...),
newest first, so Krea 2 / Sick Ollie / any saved generation shows up. Refresh button = re-list and pick the newest.
"""
import os

import folder_paths
from aiohttp import web
from nodes import LoadImageOutput
from server import PromptServer

EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")
LIMIT = 600
ROUTE = "/ollama_prompter/recent_images"


def recent_images(limit=LIMIT):
    root = folder_paths.get_output_directory()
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
    return [f"{rel} [output]" for _, rel in found[:limit]]


@PromptServer.instance.routes.get(ROUTE)
async def _recent_images(request):
    return web.json_response(recent_images())


class LoadRecentGeneration(LoadImageOutput):
    SEARCH_ALIASES = ["recent generation", "output image", "load from outputs"]
    DESCRIPTION = ("Load one of your generated images (all output subfolders, newest first). "
                   "Click refresh after a new render: it re-lists and selects the newest.")
    CATEGORY = "image"

    @classmethod
    def INPUT_TYPES(s):
        return {"required": {"image": ("COMBO", {
            "image_upload": True,
            "image_folder": "output",
            "remote": {"route": ROUTE, "refresh_button": True, "control_after_refresh": "first"},
        })}}


NODE_CLASS_MAPPINGS = {"LoadRecentGeneration": LoadRecentGeneration}
NODE_DISPLAY_NAME_MAPPINGS = {"LoadRecentGeneration": "🖼 Load Recent Generation (all output folders)"}
