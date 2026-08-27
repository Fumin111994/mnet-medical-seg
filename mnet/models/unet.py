"""Standard U-Net backbone with 5-level encoder-decoder."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class UNet(nn.Module):
    def __init__(self, in_ch=1, out_ch=1, base_ch=64):
        super().__init__()
        # Encoder
        self.enc1 = DoubleConv(in_ch, base_ch)
        self.enc2 = DoubleConv(base_ch, base_ch * 2)
        self.enc3 = DoubleConv(base_ch * 2, base_ch * 4)
        self.enc4 = DoubleConv(base_ch * 4, base_ch * 8)
        self.enc5 = DoubleConv(base_ch * 8, base_ch * 16)
        self.pool = nn.MaxPool2d(2)
        # Decoder
        self.up4 = nn.ConvTranspose2d(base_ch * 16, base_ch * 8, 2, stride=2)
        self.dec4 = DoubleConv(base_ch * 16, base_ch * 8)
        self.up3 = nn.ConvTranspose2d(base_ch * 8, base_ch * 4, 2, stride=2)
        self.dec3 = DoubleConv(base_ch * 8, base_ch * 4)
        self.up2 = nn.ConvTranspose2d(base_ch * 4, base_ch * 2, 2, stride=2)
        self.dec2 = DoubleConv(base_ch * 4, base_ch * 2)
        self.up1 = nn.ConvTranspose2d(base_ch * 2, base_ch, 2, stride=2)
        self.dec1 = DoubleConv(base_ch * 2, base_ch)
        self.out = nn.Conv2d(base_ch, out_ch, 1)

    def forward(self, x):
        e1 = self.enc1(x)           # /1
        e2 = self.enc2(self.pool(e1))  # /2
        e3 = self.enc3(self.pool(e2))  # /4
        e4 = self.enc4(self.pool(e3))  # /8
        e5 = self.enc5(self.pool(e4))  # /16
        d4 = self.dec4(torch.cat([e4, self.up4(e5)], dim=1))
        d3 = self.dec3(torch.cat([e3, self.up3(d4)], dim=1))
        d2 = self.dec2(torch.cat([e2, self.up2(d3)], dim=1))
        d1 = self.dec1(torch.cat([e1, self.up1(d2)], dim=1))
        return self.out(d1), [e1, e2, e3, e4]

    def encode(self, x):
        """Encoder forward: returns bottleneck + skip features."""
        e1 = self.enc1(x)           # /1
        e2 = self.enc2(self.pool(e1))  # /2
        e3 = self.enc3(self.pool(e2))  # /4
        e4 = self.enc4(self.pool(e3))  # /8
        e5 = self.enc5(self.pool(e4))  # /16
        return e5, [e1, e2, e3, e4]

    def decode(self, e5, skips):
        """Decoder forward with externally gated skips."""
        s1, s2, s3, s4 = skips
        d4 = self.dec4(torch.cat([s4, self.up4(e5)], dim=1))
        d3 = self.dec3(torch.cat([s3, self.up3(d4)], dim=1))
        d2 = self.dec2(torch.cat([s2, self.up2(d3)], dim=1))
        d1 = self.dec1(torch.cat([s1, self.up1(d2)], dim=1))
        return self.out(d1)
