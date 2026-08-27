"""Spectral Feature Extraction (SFE), Physical Field Operator (PFO), and Math-Attention Gate (MAG)."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from .unet import UNet


class SpectralFeatureExtraction(nn.Module):
    """Compute log condition number map from centered local 3x3 matrices via batched SVD."""

    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.unfold = nn.Unfold(kernel_size=3, padding=1)

    def forward(self, x):
        """
        Args:
            x: (B, C, H, W) input image
        Returns:
            kappa_map: (B, 1, H, W) log-normalized condition number
        """
        B, C, H, W = x.shape
        kappa_channels = []
        for c in range(C):
            xc = x[:, c:c + 1, :, :]  # (B, 1, H, W)
            patches = self.unfold(xc)  # (B, 9, H*W)
            M = patches.permute(0, 2, 1).reshape(-1, 3, 3)  # (B*H*W, 3, 3)
            # Mean centering (Definition 3.1)
            mu = M.mean(dim=(1, 2), keepdim=True)
            M_bar = M - mu
            # Batched SVD
            U, S, Vh = torch.linalg.svd(M_bar, full_matrices=False)  # S: (B*H*W, 3)
            kappa = S[:, 0] / (S[:, 2] + self.eps)  # sigma_max / sigma_min
            # Reshape and log-normalize (Eq. 5)
            kappa = kappa.view(B, H, W)
            kappa_norm = torch.log(kappa + 1.0)
            kappa_channels.append(kappa_norm)
        # Channel average (Eq. 6)
        kappa_avg = torch.stack(kappa_channels, dim=1).mean(dim=1, keepdim=True)
        return kappa_avg


class PhysicalFieldOperator(nn.Module):
    """Compute divergence (Laplacian) and discrete curl-like boundary irregularity."""

    def __init__(self):
        super().__init__()
        # Sobel kernels for gradient (Eq. 7)
        sobel_x = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]])
        sobel_y = torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]])
        self.register_buffer('sobel_x', sobel_x.view(1, 1, 3, 3))
        self.register_buffer('sobel_y', sobel_y.view(1, 1, 3, 3))

        # Divergence: I_xx + I_yy (Eq. 8)
        dxx = torch.tensor([[1., -2., 1.]])
        dyy = torch.tensor([[1.], [-2.], [1.]])
        self.register_buffer('dxx', dxx.view(1, 1, 1, 3))
        self.register_buffer('dyy', dyy.view(1, 1, 3, 1))

        # Curl-like: 1D directional differences (Eq. curl_impl)
        dx_1d = torch.tensor([[-1., 0., 1.]])
        dy_1d = torch.tensor([[-1.], [0.], [1.]])
        self.register_buffer('dx_1d', dx_1d.view(1, 1, 1, 3))
        self.register_buffer('dy_1d', dy_1d.view(1, 1, 3, 1))

    def forward(self, x):
        """
        Args:
            x: (B, C, H, W)
        Returns:
            div:  (B, 1, H, W)
            curl: (B, 1, H, W)
        """
        B, C, H, W = x.shape
        divs, curls = [], []
        for c in range(C):
            xc = x[:, c:c + 1, :, :]
            # Step 1: Sobel gradients
            g_x = F.conv2d(xc, self.sobel_x, padding=1)
            g_y = F.conv2d(xc, self.sobel_y, padding=1)
            # Divergence
            g_xx = F.conv2d(g_x, self.dxx, padding=(0, 1))
            g_yy = F.conv2d(g_y, self.dyy, padding=(1, 0))
            div = g_xx + g_yy
            # Curl-like: mixed-derivative inconsistency (Eq. curl_impl)
            dg_y_dx = F.conv2d(g_y, self.dx_1d, padding=(0, 1))
            dg_x_dy = F.conv2d(g_x, self.dy_1d, padding=(1, 0))
            curl = torch.abs(dg_y_dx - dg_x_dy)
            divs.append(div)
            curls.append(curl)
        div_avg = torch.stack(divs, dim=1).mean(dim=1)
        curl_avg = torch.stack(curls, dim=1).mean(dim=1)
        return div_avg, curl_avg


class MathAttentionGate(nn.Module):
    """Math-Attention Gate (MAG) for skip-connection feature fusion (Eq. 12)."""

    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, 1, bias=False),
            nn.BatchNorm2d(F_int),
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, 1, bias=False),
            nn.BatchNorm2d(F_int),
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, 1, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.psi(self.relu(g1 + x1))
        return x * psi


class MNet(nn.Module):
    """Full M-Net: U-Net + SFE + PFO + MAG."""

    def __init__(self, in_ch=1, out_ch=1, base_ch=64, use_mag=True):
        super().__init__()
        self.use_mag = use_mag
        self.sfe = SpectralFeatureExtraction()
        self.pfo = PhysicalFieldOperator()
        # U-Net backbone
        self.unet = UNet(in_ch + 3, out_ch, base_ch)  # +3 for kappa, div, curl
        # MAG modules for each skip level
        if use_mag:
            self.mag1 = MathAttentionGate(1, base_ch, base_ch // 2)
            self.mag2 = MathAttentionGate(1, base_ch * 2, base_ch)
            self.mag3 = MathAttentionGate(1, base_ch * 4, base_ch * 2)
            self.mag4 = MathAttentionGate(1, base_ch * 8, base_ch * 4)

    def forward(self, x):
        B, _, H, W = x.shape
        # Compute math features
        kappa = self.sfe(x)       # (B, 1, H, W)
        div, curl = self.pfo(x)   # (B, 1, H, W) each
        # Concatenate as input
        x_in = torch.cat([x, kappa, div, curl], dim=1)
        if self.use_mag:
            # Encode with U-Net encoder
            e5, skips = self.unet.encode(x_in)
            s1, s2, s3, s4 = skips
            # Multi-scale math feature resize for each skip level
            math_1 = kappa   # /1
            math_2 = F.interpolate(kappa, scale_factor=0.5,  mode='bilinear', align_corners=False)  # /2
            math_3 = F.interpolate(kappa, scale_factor=0.25, mode='bilinear', align_corners=False)  # /4
            math_4 = F.interpolate(kappa, scale_factor=0.125, mode='bilinear', align_corners=False)  # /8
            # MAG gating at each skip level
            s1_gated = self.mag1(math_1, s1)  # /1
            s2_gated = self.mag2(math_2, s2)  # /2
            s3_gated = self.mag3(math_3, s3)  # /4
            s4_gated = self.mag4(math_4, s4)  # /8
            # Decode with gated skips
            out = self.unet.decode(e5, [s1_gated, s2_gated, s3_gated, s4_gated])
        else:
            # Simple concatenation (ablation variant)
            out, _ = self.unet(x_in)
        return out


# For ablation variants
class MNetConcat(nn.Module):
    """M-Net with simple concatenation (no MAG)."""
    def __init__(self, in_ch=1, out_ch=1, base_ch=64):
        super().__init__()
        self.sfe = SpectralFeatureExtraction()
        self.pfo = PhysicalFieldOperator()
        self.unet = UNet(in_ch + 3, out_ch, base_ch)

    def forward(self, x):
        kappa = self.sfe(x)
        div, curl = self.pfo(x)
        x_in = torch.cat([x, kappa, div, curl], dim=1)
        out, _ = self.unet(x_in)
        return out
