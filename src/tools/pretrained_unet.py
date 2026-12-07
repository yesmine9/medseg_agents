"""Second segmenter: U-Net with an ImageNet-pretrained MobileNetV2 encoder (segmentation_models_pytorch).

Same interface as UNetSegmenter:
  .segment(img)       -> (mask bool HxW, proba float HxW)
  .segment_mc(img, T) -> (mask, mean_p, std_p)      std is the LAST element
Input convention shared with the compact U-Net: RGB uint8 resized to 256x256, divided by 255. The ImageNet
normalisation expected by the encoder is the first operation INSIDE the network, so both segmenters receive exactly
the same tensor and the training / inference code is common.
MC-Dropout: a Dropout2d is inserted before the segmentation head; during MC passes the model is in eval mode
(BatchNorm frozen) and only the dropout layers are switched to train (src.tools.uncertainty.enable_mc_dropout).
"""
import torch
import torch.nn as nn

from src.tools.unet_segmenter import UNetSegmenter

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DEFAULT_ENCODER = "mobilenet_v2"


class PretrainedUNet(nn.Module):
    def __init__(self, encoder: str = DEFAULT_ENCODER, encoder_weights: str | None = "imagenet", p: float = 0.2):
        super().__init__()
        import segmentation_models_pytorch as smp       # lazy: only this model needs it
        self.encoder_name, self.p = encoder, p
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))
        self.net = smp.Unet(encoder, encoder_weights=encoder_weights, classes=1)
        self.net.segmentation_head = nn.Sequential(nn.Dropout2d(p), *self.net.segmentation_head)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 3, H, W) in [0, 1] -> logits (B, 1, H, W)."""
        return self.net((x - self.mean) / self.std)


def checkpoint_dict(model: PretrainedUNet, **meta) -> dict:
    return {"arch": "smp.Unet", "encoder": model.encoder_name, "dropout": model.p,
            "input": "RGB 256x256 / 255, ImageNet normalisation inside the model",
            "state_dict": model.state_dict(), **meta}


class PretrainedUNetSegmenter(UNetSegmenter):
    """Loads a checkpoint written by scripts/train_pretrained.py (no ImageNet download needed)."""

    def __init__(self, ckpt: str = "checkpoints/unet_pretrained.pt", size: int = 256, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.size = size
        ck = torch.load(ckpt, map_location=self.device, weights_only=True)
        self.model = PretrainedUNet(ck.get("encoder", DEFAULT_ENCODER), encoder_weights=None,
                                    p=ck.get("dropout", 0.2)).to(self.device)
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval()
        self.meta = {k: v for k, v in ck.items() if k != "state_dict"}
