from os.path import join

import torch
from PIL import Image
from pycocotools.coco import COCO
from torchvision.datasets import VisionDataset


class COCODataset(VisionDataset):
    """
    Multi-label COCO dataset. Returns (image, label) where label is an 80-dim
    multi-hot float tensor over the COCO category ordering returned by
    ``coco.getCatIds()``.
    """

    def __init__(self, root, split="train", transforms=None, target_transform=None):
        super().__init__(root)
        ann_file = join(root, "annotations", f"instances_{split}2017.json")
        self.coco = COCO(ann_file)
        self.img_ids = sorted(self.coco.imgs.keys())
        self.cat_ids = self.coco.getCatIds()
        self.cat_id_to_idx = {c: i for i, c in enumerate(self.cat_ids)}
        self.img_dir = join(root, f"{split}2017")
        self.transforms = transforms
        self.target_transform = target_transform

    def __len__(self):
        return len(self.img_ids)

    def __getitem__(self, item):
        img_id = self.img_ids[item]
        info = self.coco.imgs[img_id]
        img = Image.open(join(self.img_dir, info["file_name"])).convert("RGB")

        if self.transforms:
            img = self.transforms(img)

        ann_ids = self.coco.getAnnIds(imgIds=img_id)
        anns = self.coco.loadAnns(ann_ids)
        y = torch.zeros(len(self.cat_ids), dtype=torch.long)
        for ann in anns:
            y[self.cat_id_to_idx[ann["category_id"]]] = 1

        if self.target_transform:
            y = self.target_transform(y)

        return img, y
