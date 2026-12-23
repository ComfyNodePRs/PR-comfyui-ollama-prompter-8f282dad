# Ollama Prompter + NSFW Scene Builder (ComfyUI custom nodes)

Pick a scene with buttons and get a ready prompt, with or without an AI.
The pack also has an optional local-AI side: an [Ollama](https://ollama.com) prompt writer,
an AI LoRA picker, Image → Prompt, and a generation scorer.

**Adults only (18+).** This pack is made for adult content. Use it only where that is legal,
and only with fictional, AI-generated people. See [Safety rules](#safety-rules).

## Nodes

| Node | Needs Ollama? | What it does |
|---|---|---|
| 🎛️ NSFW Scene Options | no | Visual picker (hair, outfit, place, position, …). Leave an option on auto to use its default. |
| 📱 NSFW Scene Options (dropdowns, phone) | no | The same picker as plain dropdowns, for small screens. |
| 📝 Scene prompt (no AI) | no | Builds the prompt from your words + the picks + the defaults. |
| 🎛️ Scene LoRAs | no | Loads the LoRAs that belong to your picks. Missing LoRA files are skipped, not an error. |
| ⚡ Speed / 💎 Quality Model | no | One switch between the fast and the full version of a diffusion model. |
| 🖼 Load Image (newest generations first) | no | Image loader that lists your latest generations first. |
| 🖼 Load Recent Generation | no | Load an image from any output subfolder, newest first. |
| 🧑 NSFW Face Copycat / 🧑 Scene Face Swap | no | Face source for face-copy workflows. Accepts only images with ComfyUI generation info. |
| 🤖 Ollama Prompt Writer | yes | A local model writes the prompt from a few guidelines and the scene picks. |
| 🤖 AI LoRA Picker | yes | The model picks LoRAs from your library for the prompt and adds their trigger words. |
| 🔎 Image → Prompt | yes (only for images without saved info) | Reads an image's embedded prompt, or describes it with a vision model. |
| 🏆 Score my last generations | yes (vision model) | Rates your latest images. |
| 🧾 Generation Info Bake | yes (vision model) | Writes generation info into old images (saves copies to `output/Baked/`). |

## Install

**ComfyUI-Manager:** search for "Ollama Prompter" and install, or open a workflow that uses
these nodes and click *Install Missing Custom Nodes*.

**Manual:**

```
cd ComfyUI/custom_nodes
git clone https://github.com/Koneko2640/comfyui-ollama-prompter
```

Restart ComfyUI. There are no extra Python packages to install.

### Ollama (optional)

Only the nodes marked "yes" above need it. Install Ollama, pull a model
(for example `ollama pull qwen3:8b`, plus a vision model for the vision nodes) and keep it
running. The nodes use `http://127.0.0.1:11434` by default; change the URL on the node if
Ollama runs elsewhere.

## Scene options

On first start the pack copies its defaults from `scene_options_defaults/` to
`ComfyUI/user/scene_options/` (`options.json` for the choices, `looks.json` for saved looks).
Edit the copy in `user/`, then refresh the ComfyUI page; no restart needed. Updates of the
pack never overwrite your copy. Set the `SCENE_OPTIONS_DIR` environment variable to keep the
files somewhere else.

## Safety rules

These are built in and are not options:

- Minor-coded words are removed from the prompts these nodes write. The no-AI prompt builder
  also replaces any under-18 age with an adult age.
- The LoRA picker skips age, child and tool LoRAs, and never picks LoRAs from
  `models/loras/trained/` (keep LoRAs of real people there).
- The face nodes accept only images that carry ComfyUI generation info, not plain photos.
  Do not use them with photos of real people.

## License

MIT, see [LICENSE](LICENSE).
