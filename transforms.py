import torch
from torchvision import transforms

class CrackDataTransform:
    def __init__(self, train=True):
        self.train = train
    
    def __call__(self, img):
        # Convert PIL image to tensor
        img = transforms.ToTensor()(img)
        
        if self.train:
            # Apply training augmentations
            if torch.rand(1).item() < 0.5:
                img = img.flip(-1)
            if torch.rand(1).item() < 0.2:
                img = img.flip(-2)
        
        # Normalize
        img = (img - 0.5) / 0.5
        return img
