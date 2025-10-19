# models.py
import torch
import torch.nn as nn
import torchvision
from torchvision.models.segmentation import deeplabv3_resnet50

# --------------------
# PCR-Net (light encoder-decoder)
# --------------------
class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
    def forward(self,x): return self.net(x)

class PCRNet(nn.Module):
    def __init__(self, num_classes=3, base_filters=32):
        super().__init__()
        f = base_filters
        self.enc1 = ConvBlock(3, f)        # 256
        self.pool = nn.MaxPool2d(2)
        self.enc2 = ConvBlock(f, f*2)      # 128
        self.enc3 = ConvBlock(f*2, f*4)    # 64
        self.enc4 = ConvBlock(f*4, f*8)    # 32
        self.bottleneck = ConvBlock(f*8, f*16)  # 16
        # decoder
        self.up4 = nn.ConvTranspose2d(f*16, f*8, kernel_size=2, stride=2)
        self.dec4 = ConvBlock(f*16, f*8)
        self.up3 = nn.ConvTranspose2d(f*8, f*4, kernel_size=2, stride=2)
        self.dec3 = ConvBlock(f*8, f*4)
        self.up2 = nn.ConvTranspose2d(f*4, f*2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(f*4, f*2)
        self.up1 = nn.ConvTranspose2d(f*2, f, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(f*2, f)
        self.head = nn.Conv2d(f, num_classes, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))
        u4 = self.up4(b)
        d4 = self.dec4(torch.cat([u4, e4], dim=1))
        u3 = self.up3(d4)
        d3 = self.dec3(torch.cat([u3, e3], dim=1))
        u2 = self.up2(d3)
        d2 = self.dec2(torch.cat([u2, e2], dim=1))
        u1 = self.up1(d2)
        d1 = self.dec1(torch.cat([u1, e1], dim=1))
        out = self.head(d1)
        return out

# --------------------
# VGG-based FCN (encoder VGG16_bn, small decoder)
# --------------------
class VGG_FCN(nn.Module):
    def __init__(self, num_classes=3, pretrained=True):
        super().__init__()
        vgg = torchvision.models.vgg16_bn(pretrained=pretrained)
        # use the feature extractor
        self.encoder = vgg.features  # output channels = 512 for 256x256 input -> feature map ~ 8x8
        # decoder: progressive upsampling
        self.decoder = nn.Sequential(
            nn.Conv2d(512, 256, 3, padding=1),
            nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),  # 8->16
            nn.Conv2d(256, 128, 3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),  # 16->32
            nn.Conv2d(128, 64, 3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),  # 32->64
            nn.Conv2d(64, 32, 3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),  # 64->128
            nn.Conv2d(32, 16, 3, padding=1),
            nn.BatchNorm2d(16), nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),  # 128->256
            nn.Conv2d(16, num_classes, 1)
        )

    def forward(self, x):
        e = self.encoder(x)
        out = self.decoder(e)
        return out

# --------------------
# DeepLabV3 wrapper using torchvision (ResNet50 backbone)
# --------------------
def get_deeplabv3(num_classes=3, pretrained_backbone=False):
    # pretrained_backbone False to avoid extra downloads; if you want pretrained, change flag
    model = deeplabv3_resnet50(pretrained=False, progress=True, num_classes=num_classes, aux_loss=None)
    return model

# --------------------
# Factory
# --------------------
def get_model(name, num_classes=3, device='cuda'):
    name = name.lower()
    if name in ('pcrnet', 'pcr-net', 'pcr'):
        model = PCRNet(num_classes=num_classes)
    elif name in ('vggfcn', 'vgg-fcn', 'vgg'):
        model = VGG_FCN(num_classes=num_classes, pretrained=True)
    elif name in ('deeplab', 'deeplabv3', 'deeplabv3r50'):
        model = get_deeplabv3(num_classes=num_classes)
    else:
        raise ValueError(f"Unknown model name {name}")
    return model.to(device)
