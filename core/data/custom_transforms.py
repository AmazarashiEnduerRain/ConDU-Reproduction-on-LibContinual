# -----------------
# Custom Transform : Define your own custom transform function, and add to the list
#
# Two types of custom transforms:
#   1. Bare functions (no params) — used directly as transforms, e.g. _convert_to_rgb
#   2. Factory functions (with params) — called with params, return a transform or Compose
#      These must be listed in `custom_trfm_factory_names`.

from torchvision.transforms import (
    Compose, Resize, CenterCrop, RandomResizedCrop,
    ToTensor, Normalize, RandomHorizontalFlip,
)
from PIL import Image

try:
    from torchvision.transforms import InterpolationMode
    BICUBIC = InterpolationMode.BICUBIC
except ImportError:
    BICUBIC = Image.BICUBIC

# --- Bare function transforms (no params, used directly) ---

custom_trfm_names = ['_convert_to_rgb']

def _convert_to_rgb(img):
    return img.convert('RGB').copy()


# --- Factory transforms (accept params, return a Compose or transform instance) ---

custom_trfm_factory_names = ['_clip_train_transform', '_clip_eval_transform', '_clip_compose']


CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def _clip_train_transform(image_size=224, scale_min=0.9, scale_max=1.0):
    """CLIP training transform: RandomResizedCrop → RGB → ToTensor → Normalize.
        Support ConDU.

    YAML usage:
        train_trfms:
          - _clip_train_transform:
              image_size: 224
              scale_min: 0.9
              scale_max: 1.0
    """
    return Compose([
        RandomResizedCrop(image_size, scale=(scale_min, scale_max), interpolation=BICUBIC),
        _convert_to_rgb,
        ToTensor(),
        Normalize(CLIP_MEAN, CLIP_STD),
    ])


def _clip_eval_transform(image_size=224):
    """CLIP evaluation transform: Resize → CenterCrop → RGB → ToTensor → Normalize.
        Support ConDU.

    YAML usage:
        test_trfms:
          - _clip_eval_transform:
              image_size: 224
    """
    return Compose([
        Resize(image_size, interpolation=BICUBIC),
        CenterCrop(image_size),
        _convert_to_rgb,
        ToTensor(),
        Normalize(CLIP_MEAN, CLIP_STD),
    ])


def _clip_compose(image_size=224, mode='eval', scale_min=0.9, scale_max=1.0,
                  mean=None, std=None, random_horizontal_flip=False):
    """Generic CLIP-style Compose builder with full customization.

    YAML usage:
        train_trfms:
          - _clip_compose:
              image_size: 224
              mode: train
              scale_min: 0.9
              scale_max: 1.0
              random_horizontal_flip: true
              mean: [0.48145466, 0.4578275, 0.40821073]
              std: [0.26862954, 0.26130258, 0.27577711]
    """
    if mean is None:
        mean = CLIP_MEAN
    if std is None:
        std = CLIP_STD
    mean = tuple(mean) if isinstance(mean, list) else mean
    std = tuple(std) if isinstance(std, list) else std

    trfm_list = []

    if mode == 'train':
        trfm_list.append(RandomResizedCrop(image_size, scale=(scale_min, scale_max), interpolation=BICUBIC))
        if random_horizontal_flip:
            trfm_list.append(RandomHorizontalFlip())
    else:
        trfm_list.append(Resize(image_size, interpolation=BICUBIC))
        trfm_list.append(CenterCrop(image_size))

    trfm_list.append(_convert_to_rgb)
    trfm_list.append(ToTensor())
    trfm_list.append(Normalize(mean, std))

    return Compose(trfm_list)


# -----------------