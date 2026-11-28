"""Box-conditioned inpainters (diffusion LoRA, pix2pix GAN) behind one call, shared by scripts/gen_inpaint.py
(synthetic data) and scripts/realism.py (reconstruction metrics).

`Inpainter.inpaint(gray, box, domain, c, starboard)` redraws the box (plus its far-range shadow side) in
place in `gray` and returns the window it touched.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image  # diffusers reads numpy inputs as [0, 1] floats; pass PIL

from synth import inpaint as ip

REPO = Path(__file__).resolve().parents[1]
SCRATCH = Path("/scratch/lt200304-dipmt/paweekorn")
BASE = "stable-diffusion-v1-5/stable-diffusion-inpainting"


class Inpainter:
    def __init__(self, model, tag="all_s0_p100", ckpt="", steps=20, guidance=4.0, seed=0, device="cuda"):
        """model: diffusion | gan. tag: generator folder under inpaint_lora/ or inpaint_gan/.
        ckpt: intermediate checkpoint (e.g. step6000), empty for the final weights."""
        sys.path.insert(0, str(REPO / "scripts"))
        from train_inpaint import CLASSES, NAMES, global_class
        self.model, self.steps, self.guidance, self.device = model, steps, guidance, device
        self.names, self.global_class, self.n_cls = NAMES, global_class, len(CLASSES)
        if model == "diffusion":
            from diffusers import DPMSolverMultistepScheduler, StableDiffusionInpaintPipeline
            dtype = torch.float16 if device == "cuda" else torch.float32
            self.pipe = StableDiffusionInpaintPipeline.from_pretrained(
                BASE, variant="fp16", torch_dtype=dtype, safety_checker=None).to(device)
            self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(self.pipe.scheduler.config)
            self.pipe.load_lora_weights(SCRATCH / "inpaint_lora" / tag / ckpt,
                                        weight_name="pytorch_lora_weights.safetensors")  # required offline
            self.pipe.set_progress_bar_config(disable=True)
            self.gen = torch.Generator(device).manual_seed(seed)
        else:
            import train_gan_inpaint as tg
            self.tg = tg
            self.G = tg.load_networks().define_G(2 + self.n_cls, 1, 64, "unet_256", norm="batch",
                                                 use_dropout=True).to(device)
            weights = SCRATCH / "inpaint_gan" / tag / (f"generator_{ckpt}.pt" if ckpt else "generator.pt")
            self.G.load_state_dict(torch.load(weights, map_location=device))
            self.G.eval()

    def inpaint(self, gray, box, domain, c, starboard):
        h, w = gray.shape
        win = ip.window(box, w, h)
        img = ip.crop(gray, win, starboard)
        mask = ip.mask_in_window(box, win, starboard)
        if self.model == "diffusion":
            res = self.pipe(prompt=ip.prompt(domain, self.names[domain][c]), image=Image.fromarray(img).convert("RGB"),
                            mask_image=Image.fromarray((mask * 255).astype(np.uint8)), height=ip.RES, width=ip.RES,
                            num_inference_steps=self.steps, guidance_scale=self.guidance, generator=self.gen,
                            output_type="np").images[0].mean(2)
        else:  # pix2pix works at 256: downscale the window, generate, upscale back
            r = self.tg.RES
            im_t = torch.tensor(cv2.resize(img, (r, r), interpolation=cv2.INTER_AREA) / 127.5 - 1,
                                dtype=torch.float32)[None, None].to(self.device)
            m_t = torch.tensor(cv2.resize(mask, (r, r), interpolation=cv2.INTER_NEAREST))[None, None].to(self.device)
            cls = torch.tensor([self.global_class(domain, c)], device=self.device)
            with torch.no_grad():
                g = self.G(self.tg.gen_input(im_t, m_t, cls, self.n_cls))
            res = cv2.resize(((g[0, 0].cpu().numpy() + 1) / 2).astype(np.float32), (ip.RES, ip.RES),
                             interpolation=cv2.INTER_LINEAR)
        ip.uncrop(gray, res * 255, mask, win, starboard)
        return win
