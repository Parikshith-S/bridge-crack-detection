import os
import glob
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split as sk_split
import torch
from torchvision import transforms
from transforms import CrackDataTransform

def find_image_mask_pairs(root_dir):
    """
    Recursively find image-mask pairs from all subfolders under root_dir.
    Expected structure:
    root_dir/
        Noise images/
            images/
            labels/
        Non-steel crack images/
            images/
            labels/
        Steel crack images/
            images/
            labels/
    """
    img_mask_pairs = []
    # Loop over each category folder
    for category in os.listdir(root_dir):
        category_path = os.path.join(root_dir, category)
        if not os.path.isdir(category_path):
            continue
        
        img_dir = os.path.join(category_path, "Image")
        mask_dir = os.path.join(category_path, "Label")

        if not os.path.isdir(img_dir) or not os.path.isdir(mask_dir):
            print(f"[WARN] Missing 'images' or 'labels' folder in {category_path}")
            continue

        img_paths = sorted(glob.glob(os.path.join(img_dir, "*.jpg")) + glob.glob(os.path.join(img_dir, "*.jpeg")) + glob.glob(os.path.join(img_dir, "*.png")))
        for img_path in img_paths:
            base_name = os.path.splitext(os.path.basename(img_path))[0]
            mask_path = os.path.join(mask_dir, base_name + ".png")
            if os.path.exists(mask_path):
                img_mask_pairs.append((img_path, mask_path))
            else:
                print(f"[WARN] Mask not found for image: {img_path}")

    if len(img_mask_pairs) == 0:
        raise RuntimeError(f"No image-mask pairs found under {root_dir}. Check structure.")
    return img_mask_pairs


def train_test_split(root_dir, output_dir="./splits", test_ratio=0.1):
    import os
    from sklearn.model_selection import train_test_split as sk_split

    os.makedirs(output_dir, exist_ok=True)
    pairs = find_image_mask_pairs(root_dir)
    train_pairs, test_pairs = sk_split(pairs, test_size=test_ratio, random_state=42)

    train_txt = os.path.join(output_dir, "train.txt")
    test_txt = os.path.join(output_dir, "test.txt")

    with open(train_txt, "w", encoding="utf-8") as f:
        f.writelines([f"{p[0]},{p[1]}\n" for p in train_pairs])

    with open(test_txt, "w", encoding="utf-8") as f:
        f.writelines([f"{p[0]},{p[1]}\n" for p in test_pairs])

    print(f"[split] {len(train_pairs)} train, {len(test_pairs)} test pairs saved to {output_dir}")
    return train_txt, test_txt

class BridgeCrackDataset(Dataset):
    def __init__(self, txt_file, transform=None, resize=(256, 256)):
        with open(txt_file, "r", encoding="utf-8") as f:
            self.samples = []
            for line in f:
                line = line.strip()
                if not line:
                    continue
                # Try comma split first, fallback to space if old format
                parts = line.split(",") if "," in line else line.split()
                if len(parts) != 2:
                    raise ValueError(f"Invalid line format in {txt_file}: {line}")
                self.samples.append(parts)

        self.transform = transform if transform else transforms.ToTensor()
        self.resize = resize

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, mask_path = self.samples[idx]

        # Load images
        img = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        # Resize if needed
        if self.resize:
            img = img.resize(self.resize, Image.BILINEAR)
            mask = mask.resize(self.resize, Image.NEAREST)

        # Transform image
        if self.transform is not None:
            img = self.transform(img)
            
            # Get the transform state if it's our custom transform
            if isinstance(self.transform, CrackDataTransform):
                # Apply same augmentations to mask if in training
                if self.transform.train:
                    if torch.rand(1).item() < 0.5:
                        mask = transforms.functional.hflip(mask)
                    if torch.rand(1).item() < 0.2:
                        mask = transforms.functional.vflip(mask)

        # Convert mask to tensor
        mask = torch.from_numpy((np.array(mask) > 128).astype(np.int64))  # Changed to int64 for class indices
        
        return img, mask

