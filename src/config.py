"""Central configuration for EE4346 Transfer Learning experiments."""

from dataclasses import dataclass, field
from typing import List, Tuple


IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)

# 20 popular dog & cat breeds from Oxford-IIIT Pet (12 dogs + 8 cats, normalized lowercase)
PET_SELECTED_BREEDS: List[str] = [
    # Dogs (12)
    "pug",
    "pomeranian",
    "chihuahua",
    "samoyed",
    "shiba_inu",
    "beagle",
    "american_bulldog",
    "basset_hound",
    "boxer",
    "english_cocker_spaniel",
    "miniature_pinscher",
    "yorkshire_terrier",
    # Cats (8)
    "british_shorthair",
    "persian",
    "ragdoll",
    "siamese",
    "bengal",
    "maine_coon",
    "russian_blue",
    "sphynx",
]

# Full 26 letters of the ASL Alphabet (A-Z)
ASL_SELECTED_CLASSES: List[str] = [chr(c) for c in range(ord("A"), ord("Z") + 1)]


@dataclass
class TrainConfig:
    img_size: int = 224
    batch_size: int = 32
    epochs: int = 15
    lr_head: float = 1e-3
    lr_backbone: float = 1e-4
    weight_decay: float = 1e-4
    num_workers: int = 2
    seed: int = 42
    asl_max_per_class: int = 400
    use_amp: bool = True
    pet_breeds: List[str] = field(default_factory=lambda: list(PET_SELECTED_BREEDS))
    asl_classes: List[str] = field(default_factory=lambda: list(ASL_SELECTED_CLASSES))
