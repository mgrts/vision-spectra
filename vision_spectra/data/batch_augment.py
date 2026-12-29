"""Augmentation of a whole batch on the training device (Track B).

The same family of transforms as ``data.transforms.get_train_transforms`` (horizontal flip,
rotation within 15 degrees, translation within 10 %, scale 0.9 to 1.1, brightness and
contrast within 20 %), applied to the batch as one affine resampling. It is not the same
implementation and does not reproduce it number for number; saturation is not changed, so
colour and grey-scale data sets get one recipe.

The parameters are drawn on the CPU from a generator seeded by ``(seed, step)``, so they do
not depend on the device, and two cells of a replicate get the same parameters at the same
step. Inputs are scaled to ``[-1, 1]``; grey-scale images are repeated over three channels.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F  # noqa: N812

ROTATION_DEGREES = 15.0
TRANSLATE_FRACTION = 0.1
SCALE_RANGE = (0.9, 1.1)
BRIGHTNESS = 0.2
CONTRAST = 0.2
FLIP_PROBABILITY = 0.5


def settings() -> dict[str, float | list[float]]:
    """The constants of the augmentation; part of the identity of a run."""
    return {
        "rotation_degrees": ROTATION_DEGREES,
        "translate_fraction": TRANSLATE_FRACTION,
        "scale_range": list(SCALE_RANGE),
        "brightness": BRIGHTNESS,
        "contrast": CONTRAST,
        "flip_probability": FLIP_PROBABILITY,
    }


def step_generator(seed: int, step: int, stream: int) -> torch.Generator:
    """CPU generator for one use (``stream``) at one optimiser step of one replicate."""
    generator = torch.Generator(device="cpu")
    generator.manual_seed((int(seed) * 1_000_003 + int(step)) * 16 + int(stream))
    return generator


def to_float(images: torch.Tensor) -> torch.Tensor:
    """``uint8 (B, H, W, C)`` to ``float32 (B, 3, H, W)`` in ``[0, 1]``."""
    x = images.permute(0, 3, 1, 2).to(torch.float32) / 255.0
    if x.shape[1] == 1:
        x = x.expand(-1, 3, -1, -1)
    return x


def normalise(x: torch.Tensor) -> torch.Tensor:
    return (x - 0.5) / 0.5


def draw_parameters(batch: int, generator: torch.Generator) -> dict[str, torch.Tensor]:
    def uniform(low: float, high: float) -> torch.Tensor:
        return low + (high - low) * torch.rand(batch, generator=generator)

    return {
        "flip": torch.rand(batch, generator=generator) < FLIP_PROBABILITY,
        "angle": uniform(-ROTATION_DEGREES, ROTATION_DEGREES) * (math.pi / 180.0),
        "shift_x": uniform(-TRANSLATE_FRACTION, TRANSLATE_FRACTION),
        "shift_y": uniform(-TRANSLATE_FRACTION, TRANSLATE_FRACTION),
        "scale": uniform(*SCALE_RANGE),
        "brightness": uniform(1.0 - BRIGHTNESS, 1.0 + BRIGHTNESS),
        "contrast": uniform(1.0 - CONTRAST, 1.0 + CONTRAST),
    }


def affine_matrices(params: dict[str, torch.Tensor]) -> torch.Tensor:
    """Output-to-input maps ``(B, 2, 3)`` in normalised coordinates for ``affine_grid``."""
    cos, sin = torch.cos(params["angle"]), torch.sin(params["angle"])
    inv_scale = 1.0 / params["scale"]
    sign = torch.where(params["flip"], -1.0, 1.0)
    theta = torch.zeros(len(cos), 2, 3)
    theta[:, 0, 0] = inv_scale * cos * sign
    theta[:, 0, 1] = inv_scale * sin
    theta[:, 1, 0] = -inv_scale * sin * sign
    theta[:, 1, 1] = inv_scale * cos
    # a shift by a fraction f of the width is 2 f in coordinates that run from -1 to 1
    theta[:, 0, 2] = -2.0 * params["shift_x"]
    theta[:, 1, 2] = -2.0 * params["shift_y"]
    return theta


def augment(images: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Training input: ``uint8 (B, H, W, C)`` on any device to ``float32 (B, 3, H, W)``."""
    x = to_float(images)
    params = draw_parameters(x.shape[0], generator)
    theta = affine_matrices(params).to(x.device)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    brightness = params["brightness"].to(x.device).view(-1, 1, 1, 1)
    contrast = params["contrast"].to(x.device).view(-1, 1, 1, 1)
    x = (x * brightness).clamp(0.0, 1.0)
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    x = ((x - mean) * contrast + mean).clamp(0.0, 1.0)
    return normalise(x)


def prepare_eval(images: torch.Tensor) -> torch.Tensor:
    """Evaluation input: scaling and normalisation only."""
    return normalise(to_float(images))
