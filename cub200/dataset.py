from torch.utils.data import Dataset
import pandas as pd
from PIL import Image
import os
import torch
import numpy as np
import logging

log = logging.getLogger(__name__)


class CUB200(Dataset):
    """ """

    def __init__(
        self,
        root="./",
        train=True,
        transform=None,
        target_transform=None,
        attributes=None,
    ):
        """
        Args:
            root (string): Directory with all the images.
            transform (callable, optional): Optional transform to be applied on a sample.
        """
        self.df = pd.read_csv("cub-labels.csv")
        self.root_dir = root
        self.transform = transform
        self.target_transform = target_transform
        self.images = self.df.path
        self.train = train

        self.atts = attributes

        if self.atts is not None:
            df_values = self.df[self.atts].values.astype(np.float32)
        else:
            df_values = None

        with open(os.path.join(root, "CUB_200_2011", "train_test_split.txt")) as f:
            use = []
            for line in f.readlines():
                if line.strip().split(" ")[1] == "1":
                    use.append(True)
                else:
                    use.append(False)

        use = torch.tensor(use)

        if not self.train:
            use = ~use

        self.values = (
            torch.tensor(df_values).long()[use] if df_values is not None else None
        )

        self.images = [f for f, u in zip(self.images, use) if u]

        if attributes:
            for n, att in enumerate(attributes):
                log.info(f"{att}: {n} -> {len(self.values[:, n].unique())}")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = os.path.join(self.root_dir, self.images[idx])
        image = Image.open(img_name)

        if self.transform:
            image = self.transform(image)

        if self.values is not None:
            attributes = self.values[idx]
        else:
            attributes = None

        if self.target_transform:
            attributes = self.target_transform(attributes)

        return image, attributes


class CUB200Painting(Dataset):
    """CUB-200-Painting (Wang et al., CVPR 2020, "Progressive Adversarial Networks for
    Fine-Grained Domain Adaptation"): 3,047 paintings/drawings of the same 200 species
    as CUB-200-2011, laid out in the same `<nnn>.<Species_Name>/` directory scheme.

    Used as a *style* covariate shift of the CUB-200 benchmark. There is no
    train/test split -- the whole set is one evaluation set. Class index is taken
    from the directory prefix (`001.Black_footed_Albatross` -> 0), which is the same
    convention cub-labels.csv uses, so an existing CUB-200-2011 classifier's outputs
    are directly comparable.

    Ordering is deterministic (sorted by directory, then filename) so that the
    `index` field of a DINO predictions json stays meaningful across re-runs.

    30 of the 3,047 files are palette-mode PNGs-in-JPG-clothing; pass
    `transform=ToRGB()` (as every other dataset in this repo does) or PIL will hand
    out single-channel arrays.
    """

    def __init__(
        self,
        root="./",
        transform=None,
        target_transform=None,
        subdir="CUB-200-Painting",
    ):
        self.root_dir = os.path.join(root, subdir)
        self.transform = transform
        self.target_transform = target_transform

        class_dirs = sorted(
            d
            for d in os.listdir(self.root_dir)
            if os.path.isdir(os.path.join(self.root_dir, d))
        )
        if len(class_dirs) != 200:
            raise RuntimeError(
                f"expected 200 class directories in {self.root_dir}, found {len(class_dirs)}"
            )

        self.images = []
        targets = []
        for d in class_dirs:
            cls = int(d.split(".", 1)[0]) - 1
            for fn in sorted(os.listdir(os.path.join(self.root_dir, d))):
                if fn.lower().endswith(".jpg"):
                    self.images.append(os.path.join(d, fn))
                    targets.append(cls)

        # shape [N, 1] to match CUB200's [N, n_attributes] convention, so callers
        # that do y[:, att_index] keep working with att_index=0.
        self.values = torch.tensor(targets).long().unsqueeze(1)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = Image.open(os.path.join(self.root_dir, self.images[idx]))

        if self.transform:
            image = self.transform(image)

        attributes = self.values[idx]

        if self.target_transform:
            attributes = self.target_transform(attributes)

        return image, attributes
