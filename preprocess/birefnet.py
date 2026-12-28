"""Background removal with BiRefNet (MIT, https://huggingface.co/ZhengPeng7/BiRefNet)."""

import torch
import torch.nn as nn
from transformers import AutoModelForImageSegmentation

DEFAULT_MODEL = "ZhengPeng7/BiRefNet"


class BiRefNetMatting(nn.Module):
    """RGB batch in [0, 1], shape (B, 3, 1024, 1024) -> foreground probability (B, 1, 1024, 1024)."""

    def __init__(self, net):
        super().__init__()
        self.net = net
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    @classmethod
    def from_pretrained(cls, source=DEFAULT_MODEL):
        # BRIA's RMBG models are non-commercial and would otherwise load here just fine.
        if "rmbg" in str(source).lower():
            raise ValueError(
                f"{source!r} looks like a BRIA RMBG model (non-commercial licence). "
                f"Set rmbg_weights_dir to {DEFAULT_MODEL!r} or a local copy of it."
            )
        net = AutoModelForImageSegmentation.from_pretrained(source, trust_remote_code=True)
        # transformers 5 keeps the checkpoint's dtype (may be fp16); inputs here are fp32.
        return cls(net.float()).eval()

    @torch.no_grad()
    def forward(self, image):
        return self.net((image - self.mean) / self.std)[-1].sigmoid()
