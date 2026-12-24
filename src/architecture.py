"""Conditional GAN with a U-Net generator, defined for PyTorch retraining.

This module holds the full deep learning architecture behind the project
idea: a U-Net generator that receives the degraded image as its condition
and produces an enhanced image, plus a PatchGAN discriminator that judges
pairs of (degraded, candidate) images. It follows the pix2pix design.

Important honesty note: PyTorch was not available in the environment
where the demo results in this repository were produced, so this network
was defined and reviewed as code but not trained here, and no metric in
this repository comes from it. The measured results come from the NumPy
patch model in ``src/model.py``. With PyTorch installed, ``build_models``
returns real trainable modules and ``training_step`` shows one full
adversarial update, ready to run on paired data such as the synthetic
pairs from ``src/data.py`` or a real paired photo dataset.

The architecture specification is also exposed as plain data so it can be
inspected and tested without PyTorch installed.
"""

from __future__ import annotations

try:
    import torch
    from torch import nn
except ImportError:  # PyTorch is optional for the NumPy demo.
    torch = None
    nn = None


ARCHITECTURE_SPEC = {
    "generator": {
        "kind": "U-Net encoder decoder with skip connections",
        "input_channels": 3,
        "output_channels": 3,
        "base_channels": 64,
        "encoder_blocks": 8,
        "decoder_blocks": 7,
        "activation": "LeakyReLU in the encoder, ReLU in the decoder",
        "output_activation": "tanh, rescaled to [0, 1] for display",
        "conditioning": "the degraded image is the generator input",
    },
    "discriminator": {
        "kind": "PatchGAN",
        "input_channels": 6,
        "base_channels": 64,
        "layers": 5,
        "conditioning": "degraded and candidate images are concatenated",
        "output": "a grid of real or fake scores, one per image patch",
    },
    "losses": {
        "adversarial": "binary cross entropy with logits",
        "reconstruction": "L1 between generated and clean image, weight 100",
    },
    "optimizer": "Adam, learning rate 0.0002, betas (0.5, 0.999)",
}


def describe_architecture() -> dict:
    """Return the architecture specification as plain data."""
    return ARCHITECTURE_SPEC


def torch_available() -> bool:
    return torch is not None


if torch is not None:

    class _EncoderBlock(nn.Module):
        def __init__(self, in_channels: int, out_channels: int, normalize: bool = True):
            super().__init__()
            layers = [nn.Conv2d(in_channels, out_channels, 4, stride=2, padding=1, bias=False)]
            if normalize:
                layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            self.block = nn.Sequential(*layers)

        def forward(self, x):
            return self.block(x)

    class _DecoderBlock(nn.Module):
        def __init__(self, in_channels: int, out_channels: int, dropout: bool = False):
            super().__init__()
            layers = [
                nn.ConvTranspose2d(in_channels, out_channels, 4, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
            ]
            if dropout:
                layers.append(nn.Dropout(0.5))
            layers.append(nn.ReLU(inplace=True))
            self.block = nn.Sequential(*layers)

        def forward(self, x):
            return self.block(x)

    class UNetGenerator(nn.Module):
        """U-Net generator: degraded image in, enhanced image out.

        Skip connections concatenate each encoder feature map into the
        matching decoder stage, which preserves edges and fine detail
        that a plain encoder decoder would lose. Input size must be a
        multiple of 256 for the eight downsampling stages, or the block
        counts can be trimmed for smaller images such as 64 by 64.
        """

        def __init__(self, base_channels: int = 64):
            super().__init__()
            c = base_channels
            self.enc1 = _EncoderBlock(3, c, normalize=False)
            self.enc2 = _EncoderBlock(c, c * 2)
            self.enc3 = _EncoderBlock(c * 2, c * 4)
            self.enc4 = _EncoderBlock(c * 4, c * 8)
            self.enc5 = _EncoderBlock(c * 8, c * 8)
            self.enc6 = _EncoderBlock(c * 8, c * 8)
            self.enc7 = _EncoderBlock(c * 8, c * 8)
            self.enc8 = _EncoderBlock(c * 8, c * 8)
            self.dec1 = _DecoderBlock(c * 8, c * 8, dropout=True)
            self.dec2 = _DecoderBlock(c * 16, c * 8, dropout=True)
            self.dec3 = _DecoderBlock(c * 16, c * 8, dropout=True)
            self.dec4 = _DecoderBlock(c * 16, c * 8)
            self.dec5 = _DecoderBlock(c * 16, c * 4)
            self.dec6 = _DecoderBlock(c * 8, c * 2)
            self.dec7 = _DecoderBlock(c * 4, c)
            self.final = nn.Sequential(
                nn.ConvTranspose2d(c * 2, 3, 4, stride=2, padding=1),
                nn.Tanh(),
            )

        def forward(self, x):
            e1 = self.enc1(x)
            e2 = self.enc2(e1)
            e3 = self.enc3(e2)
            e4 = self.enc4(e3)
            e5 = self.enc5(e4)
            e6 = self.enc6(e5)
            e7 = self.enc7(e6)
            e8 = self.enc8(e7)
            d1 = self.dec1(e8)
            d2 = self.dec2(torch.cat([d1, e7], dim=1))
            d3 = self.dec3(torch.cat([d2, e6], dim=1))
            d4 = self.dec4(torch.cat([d3, e5], dim=1))
            d5 = self.dec5(torch.cat([d4, e4], dim=1))
            d6 = self.dec6(torch.cat([d5, e3], dim=1))
            d7 = self.dec7(torch.cat([d6, e2], dim=1))
            return self.final(torch.cat([d7, e1], dim=1))

    class PatchDiscriminator(nn.Module):
        """Conditional PatchGAN: scores patches of (degraded, candidate)."""

        def __init__(self, base_channels: int = 64):
            super().__init__()
            c = base_channels

            def block(in_c, out_c, stride, normalize=True):
                layers = [nn.Conv2d(in_c, out_c, 4, stride=stride, padding=1, bias=False)]
                if normalize:
                    layers.append(nn.BatchNorm2d(out_c))
                layers.append(nn.LeakyReLU(0.2, inplace=True))
                return layers

            self.model = nn.Sequential(
                *block(6, c, 2, normalize=False),
                *block(c, c * 2, 2),
                *block(c * 2, c * 4, 2),
                *block(c * 4, c * 8, 1),
                nn.Conv2d(c * 8, 1, 4, stride=1, padding=1),
            )

        def forward(self, condition, candidate):
            return self.model(torch.cat([condition, candidate], dim=1))

    def build_models(base_channels: int = 64):
        """Create the generator and discriminator pair."""
        return UNetGenerator(base_channels), PatchDiscriminator(base_channels)

    def training_step(generator, discriminator, gen_opt, disc_opt, degraded, clean, l1_weight=100.0):
        """One adversarial update on a batch scaled to [-1, 1].

        Returns a dict with the generator and discriminator losses.
        """
        criterion = nn.BCEWithLogitsLoss()
        l1 = nn.L1Loss()

        generated = generator(degraded)

        disc_opt.zero_grad()
        real_scores = discriminator(degraded, clean)
        fake_scores = discriminator(degraded, generated.detach())
        disc_loss = 0.5 * (
            criterion(real_scores, torch.ones_like(real_scores))
            + criterion(fake_scores, torch.zeros_like(fake_scores))
        )
        disc_loss.backward()
        disc_opt.step()

        gen_opt.zero_grad()
        fake_scores = discriminator(degraded, generated)
        adv_loss = criterion(fake_scores, torch.ones_like(fake_scores))
        gen_loss = adv_loss + l1_weight * l1(generated, clean)
        gen_loss.backward()
        gen_opt.step()

        return {"generator_loss": float(gen_loss), "discriminator_loss": float(disc_loss)}

else:

    def build_models(base_channels: int = 64):  # type: ignore[no-redef]
        raise ImportError(
            "PyTorch is not installed. Install torch to build the CGAN and "
            "U-Net modules, or run the NumPy demo in main.py instead."
        )
