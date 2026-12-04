from torch.utils.data import Dataset
from os.path import join
from os import listdir
from PIL import Image
import numpy as np
import json


class RIVAL10(Dataset):
    attributes = [
        "long_snout",
        "wings",
        "wheels",
        "text",
        "horns",
        "floppy_ears",
        "ears",
        "colored_eyes",
        "tail",
        "mane",
        "beak",
        "hairy",
        "metallic",
        "rectangular",
        "wet",
        "long",
        "tall",
        "patterned",
        "label",
    ]

    attribute_index_map = {c: n for n, c in enumerate(attributes)}

    category_value_map = {
        **{a: [0, 1] for a in attributes[:-1]},
        "label": {
            "truck": 0,
            "car": 1,
            "plane": 2,
            "ship": 3,
            "cat": 4,
            "dog": 5,
            "equine": 6,
            "deer": 7,
            "frog": 8,
            "bird": 9,
        },
    }

    def __init__(
        self, root, train=True, transforms=None, target_transform=None, transform=None
    ):
        if train:
            self.root = join(root, "RIVAL10", "train", "ordinary")
        else:
            self.root = join(root, "RIVAL10", "test", "ordinary")

        # self.pickles = [s for s in listdir(self.root) if s.endswith(".pkl")]
        # self.pickles.sort()

        self.numpys = [s for s in listdir(self.root) if s.endswith(".npy")]
        self.numpys.sort()

        self.images = [
            s for s in listdir(self.root) if s.endswith(".JPEG") and "mask" not in s
        ]
        self.images.sort()

        self.wnids = [s.split("_")[0] for s in self.numpys]

        self.wnid_map = json.load(
            open(join(root, "RIVAL10", "meta", "wnid_to_class.json"), "r")
        )
        self.label_mapping = json.load(
            open(join(root, "RIVAL10", "meta", "label_mappings.json"), "r")
        )

        self.wnid_to_label_map = {}
        for wnid, name in self.wnid_map.items():
            if name in self.label_mapping:
                self.wnid_to_label_map[wnid] = self.label_mapping[name]

        self.classes = [self.wnid_to_label_map[i][1] for i in self.wnids]

        self.transform = transform
        self.transforms = transforms
        self.target_transform = target_transform

    def __len__(self):
        return len(self.numpys)

    def __getitem__(self, index):
        # pkl = self.pickles[index]
        img = self.images[index]
        npy = self.numpys[index]
        claz = self.classes[index]

        x = Image.open(join(self.root, img)).convert("RGB")
        npy = np.load(open(join(self.root, npy), "rb"))[
            0
        ]  # for some reason, the 2nd seems to be empty

        atts = npy.tolist()
        atts.append(claz)
        y = np.array(atts)

        if self.transform:
            x = self.transform(x)

        if self.target_transform:
            y = self.target_transform(y)

        if self.transforms:
            x, y = self.transforms(x, y)

        return x, y


class ImageNetSketchRIVAL10(Dataset):
    """ImageNet-Sketch restricted to the 20 ImageNet wnids RIVAL10 is built from.

    Additive, used only by the 2026-09-22 covariate-shift feasibility probe
    (see experiments/2026-09-22-imagenet-sketch-rival10.md). Nothing existing
    imports it.

    Layout on disk: <root>/imagenet-sketch-rival10/<wnid>/*.JPEG, 20 wnids,
    1017 images. The wnid -> RIVAL10 label mapping is read from the RIVAL10
    meta JSONs (wnid_to_class.json -> label_mappings.json), never hardcoded,
    exactly as RIVAL10 above does it.

    Returns (PIL.Image, int) with the int being the RIVAL10 class index, so
    the object is a drop-in replacement for RIVAL10 in extract.py's loop.

    `resize`:
      None -> native resolution ("-full" variant)
      224  -> short side resized to 224, then a 224x224 centre crop
              ("-224" variant), which makes the geometry match RIVAL10's own
              pre-cropped 224x224 test images. NOTE: the RIVAL10 release ships
              its images already cropped and this repository records no recipe
              for how that crop was produced, so short-side-resize + centre-crop
              is our choice, not a reproduction of theirs.
    """

    subdir = "imagenet-sketch-rival10"

    def __init__(self, root, transform=None, target_transform=None, resize=None):
        self.root = join(root, self.subdir)
        self.resize = resize

        self.wnid_map = json.load(
            open(join(root, "RIVAL10", "meta", "wnid_to_class.json"), "r")
        )
        self.label_mapping = json.load(
            open(join(root, "RIVAL10", "meta", "label_mappings.json"), "r")
        )

        self.wnid_to_label_map = {}
        for wnid, name in self.wnid_map.items():
            if name in self.label_mapping:
                self.wnid_to_label_map[wnid] = self.label_mapping[name]

        wnids = sorted(d for d in listdir(self.root) if d.startswith("n"))
        missing = [w for w in wnids if w not in self.wnid_to_label_map]
        if missing:
            raise ValueError(f"wnids not covered by RIVAL10 meta: {missing}")

        self.files = []
        self.wnids = []
        for wnid in wnids:
            names = sorted(
                s for s in listdir(join(self.root, wnid)) if s.endswith(".JPEG")
            )
            for name in names:
                self.files.append(join(self.root, wnid, name))
                self.wnids.append(wnid)

        self.classes = [self.wnid_to_label_map[w][1] for w in self.wnids]

        if self.resize is not None:
            from torchvision.transforms import CenterCrop, Compose, Resize

            self._geom = Compose(
                [Resize(self.resize, antialias=True), CenterCrop(self.resize)]
            )
        else:
            self._geom = None

        self.transform = transform
        self.target_transform = target_transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        x = Image.open(self.files[index]).convert("RGB")
        y = self.classes[index]

        if self._geom is not None:
            x = self._geom(x)

        if self.transform:
            x = self.transform(x)

        if self.target_transform:
            y = self.target_transform(y)

        return x, y
