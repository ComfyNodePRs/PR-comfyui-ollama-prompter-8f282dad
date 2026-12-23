"""⚡ Speed / 💎 Quality model switch (Claude, 2026-12-12).

One dropdown picks between a fast/small and a slow/large file of the same diffusion model
(e.g. int8 vs bf16, w4a8 vs int8). Only the chosen file is loaded. Optional per-mode steps/CFG outputs let one switch
cover turbo (few steps) vs full (many steps) models too.
"""
import torch
import comfy.sd
import folder_paths

MODES = ["💎 Quality (bigger, slower)", "⚡ Speed (smaller, faster)"]
DTYPES = ["default", "fp8_e4m3fn", "fp8_e4m3fn_fast", "fp8_e5m2"]


class ModelSpeedQuality:
    @classmethod
    def INPUT_TYPES(cls):
        files = folder_paths.get_filename_list("diffusion_models")
        return {"required": {
            "mode": (MODES, {"default": MODES[0], "tooltip": "Flip this to trade quality for speed"}),
            "quality_model": (files, {"tooltip": "The big / high-precision file (bf16, fp16, int8 HQ)"}),
            "speed_model": (files, {"tooltip": "The small / fast file (int8, int4, w4a8, fp8)"}),
            "weight_dtype": (DTYPES, {"default": "default", "advanced": True}),
        }, "optional": {
            "quality_steps": ("INT", {"default": 8, "min": 1, "max": 200,
                                      "tooltip": "Steps for the quality file (wire 'steps' out to your scheduler/KSampler)"}),
            "speed_steps": ("INT", {"default": 8, "min": 1, "max": 200,
                                    "tooltip": "Steps for the speed file (turbo models need fewer)"}),
            "quality_cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 30.0, "step": 0.1}),
            "speed_cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 30.0, "step": 0.1}),
        }}

    RETURN_TYPES = ("MODEL", "STRING", "INT", "FLOAT")
    RETURN_NAMES = ("model", "model_name", "steps", "cfg")
    FUNCTION = "load"
    CATEGORY = "model/loaders"
    DESCRIPTION = "Loads the quality or the speed file of a diffusion model, picked with one switch."

    def load(self, mode, quality_model, speed_model, weight_dtype="default",
             quality_steps=8, speed_steps=8, quality_cfg=1.0, speed_cfg=1.0):
        fast = mode.startswith("⚡")
        name = speed_model if fast else quality_model
        opts = {}
        if weight_dtype.startswith("fp8_e4m3fn"):
            opts["dtype"] = torch.float8_e4m3fn
            if weight_dtype.endswith("_fast"):
                opts["fp8_optimizations"] = True
        elif weight_dtype == "fp8_e5m2":
            opts["dtype"] = torch.float8_e5m2
        path = folder_paths.get_full_path_or_raise("diffusion_models", name)
        return (comfy.sd.load_diffusion_model(path, model_options=opts), name,
                speed_steps if fast else quality_steps, speed_cfg if fast else quality_cfg)


NODE_CLASS_MAPPINGS = {"ModelSpeedQuality": ModelSpeedQuality}
NODE_DISPLAY_NAME_MAPPINGS = {"ModelSpeedQuality": "⚡ Speed / 💎 Quality Model"}
