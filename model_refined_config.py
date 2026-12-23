"""Problem 3 variants. Checkpoints store the variant used at training time."""
import os
from dataclasses import dataclass, field

from model_config import GPTConfig as BaselineConfig


@dataclass(frozen=True)
class Refinements:
    pre_norm: bool = False
    rms_norm: bool = False
    swiglu: bool = False
    rope: bool = False


VARIANTS = {
    "control": Refinements(),
    "prenorm": Refinements(pre_norm=True),
    "rmsnorm": Refinements(rms_norm=True),
    "swiglu": Refinements(swiglu=True),
    "rope": Refinements(rope=True),
    "combined": Refinements(pre_norm=True, rope=True),
}


def _training_variant():
    return os.environ.get("HW8_VARIANT", "combined")


@dataclass(frozen=True)
class GPTConfig(BaselineConfig):
    variant: str = field(default_factory=_training_variant)

    def __post_init__(self):
        super().__post_init__()
        if self.variant not in VARIANTS:
            raise ValueError(f"Unknown HW8_VARIANT {self.variant!r}. Choose from {tuple(VARIANTS)}")

    @property
    def changes(self):
        return VARIANTS[self.variant]
