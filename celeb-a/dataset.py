from os.path import join
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageEnhance
from torchvision.datasets import VisionDataset


class RotatedSubset(VisionDataset):
    """Wrap a base ``(img, target)`` dataset, restrict it to ``indices`` and
    rotate every PIL image by ``angle`` degrees (a right-angle multiple) before
    applying ``transform``.

    Used to build the rotated-CelebA OOD variants: the same subset of images is
    served at several rotations so that the only thing that changes across
    variants is the geometry. Rotation is a lossless PIL transpose, so 90/270
    correctly swap width and height.
    """

    _ROT = {
        0: None,
        90: Image.ROTATE_90,
        180: Image.ROTATE_180,
        270: Image.ROTATE_270,
    }

    def __init__(self, base, indices, angle, transform=None, target_transform=None):
        super().__init__(getattr(base, "root", "."))
        if angle not in self._ROT:
            raise ValueError(f"angle must be one of {list(self._ROT)}, got {angle}")
        self.base = base
        self.indices = list(indices)
        self.angle = angle
        self.transform = transform
        self.target_transform = target_transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        img, target = self.base[self.indices[i]]
        if self.angle:
            if isinstance(img, Image.Image):
                # DINO path: rotate the PIL image (lossless transpose)
                img = img.transpose(self._ROT[self.angle])
            elif torch.is_tensor(img):
                # neural-rep path: image already transformed to a CxHxW tensor
                img = torch.rot90(img, k=self.angle // 90, dims=(-2, -1)).contiguous()
            else:
                raise TypeError(f"Cannot rotate image of type {type(img)}")
        if self.transform is not None:
            img = self.transform(img)
        if self.target_transform is not None:
            target = self.target_transform(target)
        return img, target


def rotation_test_subset(n_test, size=5000, seed=0):
    """Deterministically sample ``size`` positions from a test split of length
    ``n_test``. Returned sorted so the DINO scene-graph extraction and the
    ResNet neural-rep extraction iterate the same images in the same order
    (keeping graph tensors row-aligned with neural reps)."""
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n_test, generator=g)[: min(size, n_test)]
    return sorted(int(i) for i in perm)


class CelebA(VisionDataset):
    def __init__(self, root, transforms=None, target_transform=None):
        super().__init__(root)
        self.d = join(root, "img_align_celeba")
        # files = listdir(self.d)
        self.transforms = transforms
        self.target_transform = target_transform

        self.data = pd.read_csv(join(root, "list_attr_celeba.csv"))

    def attributes(self):
        # excludes the leading image_id column so indices align with the
        # label tensor `y` returned by __getitem__ (which also drops it)
        return self.data.columns.tolist()[1:]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, item):
        v = self.data.iloc[item].values
        img = Image.open(join(self.d, v[0]))

        if self.transforms:
            img = self.transforms(img)

        y = torch.tensor(v[1:].astype(np.int32))
        y[y == -1] = 0

        if self.target_transform:
            y = self.target_transform(y)

        return img, y


# ---------------------------------------------------------------------------
# Grayscale (pure colour) covariate shift -- Celeb-A's predicate vocabulary is
# purely structural (an_eye/a_face/.../rel_position/containment), so removing
# colour is a shift the scene graph is blind to *by construction*. Used for the
# P1.5 non-inferiority probe.
#
# Unlike RotatedSubset above, everything here is keyed on the **global** Celeb-A
# image index (row of list_attr_celeba.csv), never on a position inside a
# per-seed `random_split` view. RotatedSubset indexes a fixed list of positions
# into each seed's own reshuffled test_data, so the seed-0 scene-graph tensor
# and the seed-s neural representations describe different images for s != 0.
# Do not imitate that pattern.
# ---------------------------------------------------------------------------

CELEBA_N_IMAGES = 202599  # len(list_attr_celeba.csv); asserted by gray_pool_indices


def gray_pool_indices(n_images=CELEBA_N_IMAGES, size=20000, seed=12345):
    """The fixed, seed-independent pool of global Celeb-A indices used by the
    grayscale covariate-shift probe. Sorted ascending, so JSON/tensor row i
    always corresponds to ``gray_pool_indices()[i]``."""
    g = torch.Generator().manual_seed(seed)
    return sorted(int(i) for i in torch.randperm(n_images, generator=g)[:size])


def celeba_split_indices(seed, n_images=CELEBA_N_IMAGES):
    """Reproduce the global indices of train/val/test for a given seed exactly
    as ``random_split(data, [150000, 2599, 50000], generator=manual_seed(seed))``
    produces them (random_split draws a single ``randperm`` and slices it)."""
    perm = torch.randperm(
        n_images, generator=torch.Generator().manual_seed(seed)
    ).tolist()
    return perm[:150000], perm[150000:152599], perm[152599:]


def gray_probe_indices(seed, **kw):
    """The per-seed probe: pool ∩ test split of `seed`, sorted ascending."""
    _, _, test = celeba_split_indices(seed, **kw)
    return sorted(set(gray_pool_indices(**kw)) & set(test))


def desaturate_pil(img, factor=0.0):
    """Desaturate a PIL image. ``factor=0.0`` is full grayscale (returned in
    RGB, so downstream 3-channel code is unaffected); ``factor=1.0`` is a
    no-op. The factor is exposed so a later severity sweep needs no new code."""
    if img.mode != "RGB":
        img = img.convert("RGB")
    return ImageEnhance.Color(img).enhance(factor)


def desaturate_tensor(img, factor=0.0):
    """Desaturate a CxHxW float tensor of **un-normalized** RGB values.

    The luminance weights are only meaningful on un-normalized RGB, so this
    must run *before* ``Normalize``. Applying it to an already-normalized
    tensor silently produces a different (wrong) image -- which is why the
    tensor path in this file is driven by ``celeba_gray_transform()`` below,
    which places the desaturation at the right point in the pipeline, rather
    than by wrapping an existing normalized dataset.
    """
    w = torch.tensor([0.299, 0.587, 0.114], dtype=img.dtype, device=img.device)
    gray = (img * w[:, None, None]).sum(0, keepdim=True)
    if factor == 0.0:
        return gray.expand_as(img).contiguous()
    return (factor * img + (1.0 - factor) * gray).clamp(0.0, 1.0)


def celeba_gray_transform(factor=0.0, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
    """train.py's Celeb-A transform with the desaturation inserted *before*
    ``Normalize``:  ToRGB -> ToTensor -> Resize(224) -> desaturate -> Normalize.

    Resize (bilinear/antialias) and the desaturation are both linear maps on
    pixel values and therefore commute, so this matches the DINO path, where
    the PIL image is desaturated before any resizing.
    """
    from torchvision.transforms import ToTensor, Resize, Compose, Normalize, Lambda
    from pytorch_ood.utils import ToRGB

    return Compose(
        [
            ToRGB(),
            ToTensor(),
            Resize((224, 224), antialias=True),
            Lambda(lambda t: desaturate_tensor(t, factor)),
            Normalize(mean=list(mean), std=list(std)),
        ]
    )


class DesaturatedSubset(VisionDataset):
    """Restrict ``base`` to a list of **global** Celeb-A indices and desaturate.

    Two call sites, mirroring RotatedSubset's dual-path structure:

    * **PIL path** (extract.py / Grounding DINO): ``base`` is a ``CelebA`` built
      with no transform, so ``base[g]`` is a PIL image and it is desaturated
      here with ``desaturate_pil``.
    * **tensor path** (neural-representation extraction): ``base`` is a
      ``CelebA`` built with ``celeba_gray_transform()``, which already applies
      the desaturation in the right place. Pass ``desaturate=False`` then --
      this wrapper is only doing the index selection. Desaturating a tensor
      here would mean desaturating an *already normalized* tensor, which is
      wrong; ``desaturate_tensor`` refuses nothing, so the guard is this flag.

    ``global_indices`` is exposed so downstream code (JSON writing, graph-tensor
    slicing, neural extraction) can key on the global index rather than on a
    position.
    """

    def __init__(
        self,
        base,
        global_indices,
        factor=0.0,
        desaturate=True,
        transform=None,
        target_transform=None,
    ):
        super().__init__(getattr(base, "root", "."))
        self.base = base
        self.global_indices = [int(i) for i in global_indices]
        self.factor = float(factor)
        self.desaturate = bool(desaturate)
        self.transform = transform
        self.target_transform = target_transform

    def __len__(self):
        return len(self.global_indices)

    def __getitem__(self, i):
        img, target = self.base[self.global_indices[i]]
        if self.desaturate:
            if isinstance(img, Image.Image):
                img = desaturate_pil(img, self.factor)
            elif torch.is_tensor(img):
                # only correct for un-normalized tensors; see class docstring
                img = desaturate_tensor(img, self.factor)
            else:
                raise TypeError(f"Cannot desaturate image of type {type(img)}")
        if self.transform is not None:
            img = self.transform(img)
        if self.target_transform is not None:
            target = self.target_transform(target)
        return img, target
