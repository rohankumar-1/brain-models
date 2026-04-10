"""
Scaled-up EfficientNet-style VAE for 16x256x256 CT scans + 1024 latent dim.

Key changes vs the smaller VAE stack:
1. Larger bottleneck channels (512 vs 256)
2. Mid-stage channels scaled ~1.5-2x
3. GroupNorm + SiLU in MBConv blocks
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def get_num_groups(channels, preferred_groups=32):
    for num_groups in range(preferred_groups, 0, -1):
        if channels % num_groups == 0:
            return num_groups
    return 1


class SqueezeExcitation(nn.Module):
    def __init__(self, channels, reduction=4):
        super().__init__()
        reduced = max(1, channels // reduction)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, reduced, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(reduced, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.se(x)


class ScaledMBConvBlock(nn.Module):
    """Larger MBConv with more capacity"""

    def __init__(self, in_channels, out_channels, expansion=6, stride=1, kernel_size=3, use_se=True):
        super().__init__()
        self.stride = stride
        self.use_residual = stride == 1 and in_channels == out_channels

        expanded_channels = in_channels * expansion

        layers = []

        if expansion != 1:
            layers.extend(
                [
                    nn.Conv2d(in_channels, expanded_channels, 1, bias=False),
                    nn.GroupNorm(get_num_groups(expanded_channels), expanded_channels),
                    nn.SiLU(inplace=True),
                ]
            )

        layers.extend(
            [
                nn.Conv2d(
                    expanded_channels,
                    expanded_channels,
                    kernel_size,
                    stride=stride,
                    padding=kernel_size // 2,
                    groups=expanded_channels,
                    bias=False,
                ),
                nn.GroupNorm(get_num_groups(expanded_channels), expanded_channels),
                nn.SiLU(inplace=True),
            ]
        )

        if use_se:
            layers.append(SqueezeExcitation(expanded_channels))

        layers.extend(
            [
                nn.Conv2d(expanded_channels, out_channels, 1, bias=False),
                nn.GroupNorm(get_num_groups(out_channels), out_channels),
            ]
        )

        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        out = self.conv(x)
        if self.use_residual:
            return x + out
        return out


class ScaledEfficientNetEncoder(nn.Module):
    """
    Scaled-up encoder:
    - Larger channel counts (especially at bottleneck)
    - 1024-dim latent preserves more information
    - Better capacity for medical imaging details
    """

    def __init__(self, in_channels=16, latent_dim=1024):
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 48, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(get_num_groups(48), 48),
            nn.SiLU(inplace=True),
        )

        self.stage1 = nn.Sequential(
            ScaledMBConvBlock(48, 48, expansion=1, stride=1),
            ScaledMBConvBlock(48, 48, expansion=1, stride=1),
            ScaledMBConvBlock(48, 48, expansion=1, stride=1),
        )

        self.stage2 = nn.Sequential(
            ScaledMBConvBlock(48, 72, expansion=6, stride=2),
            ScaledMBConvBlock(72, 72, expansion=6, stride=1),
            ScaledMBConvBlock(72, 72, expansion=6, stride=1),
        )

        self.stage3 = nn.Sequential(
            ScaledMBConvBlock(72, 96, expansion=6, stride=2),
            ScaledMBConvBlock(96, 96, expansion=6, stride=1),
            ScaledMBConvBlock(96, 96, expansion=6, stride=1),
        )

        self.stage4 = nn.Sequential(
            ScaledMBConvBlock(96, 120, expansion=6, stride=1),
            ScaledMBConvBlock(120, 120, expansion=6, stride=1),
            ScaledMBConvBlock(120, 120, expansion=6, stride=1),
        )

        self.stage5 = nn.Sequential(
            ScaledMBConvBlock(120, 168, expansion=6, stride=2),
            ScaledMBConvBlock(168, 168, expansion=6, stride=1),
            ScaledMBConvBlock(168, 168, expansion=6, stride=1),
        )

        self.stage6 = nn.Sequential(
            ScaledMBConvBlock(168, 216, expansion=6, stride=1),
            ScaledMBConvBlock(216, 216, expansion=6, stride=1),
        )

        self.stage7 = nn.Sequential(
            ScaledMBConvBlock(216, 288, expansion=6, stride=2),
            ScaledMBConvBlock(288, 288, expansion=6, stride=1),
        )

        self.bottleneck = nn.Sequential(
            ScaledMBConvBlock(288, 384, expansion=6, stride=1),
            ScaledMBConvBlock(384, 512, expansion=6, stride=1),
            ScaledMBConvBlock(512, 512, expansion=6, stride=1),
        )

        self.flatten_size = 512 * 8 * 8
        self.fc_mu = nn.Linear(self.flatten_size, latent_dim)
        self.fc_logvar = nn.Linear(self.flatten_size, latent_dim)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        elif isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.stage5(x)
        x = self.stage6(x)
        x = self.stage7(x)
        x = self.bottleneck(x)

        x = x.view(x.size(0), -1)
        mu = self.fc_mu(x)
        logvar = self.fc_logvar(x)

        return mu, logvar


class ScaledEfficientNetDecoder(nn.Module):
    """Mirrors the scaled encoder."""

    def __init__(self, latent_dim=1024, out_channels=16):
        super().__init__()

        self.fc = nn.Linear(latent_dim, 512 * 8 * 8)

        self.bottleneck = nn.Sequential(
            ScaledMBConvBlock(512, 512, expansion=6, stride=1),
            ScaledMBConvBlock(512, 384, expansion=6, stride=1),
            ScaledMBConvBlock(384, 288, expansion=6, stride=1),
        )

        self.upsample7 = nn.Sequential(
            nn.ConvTranspose2d(288, 216, kernel_size=4, stride=2, padding=1, bias=False),
            nn.GroupNorm(get_num_groups(216), 216),
            nn.SiLU(inplace=True),
        )
        self.stage7_up = nn.Sequential(
            ScaledMBConvBlock(216, 288, expansion=6, stride=1),
            ScaledMBConvBlock(288, 288, expansion=6, stride=1),
        )

        self.stage6_up = nn.Sequential(
            ScaledMBConvBlock(288, 216, expansion=6, stride=1),
            ScaledMBConvBlock(216, 216, expansion=6, stride=1),
        )

        self.upsample5 = nn.Sequential(
            nn.ConvTranspose2d(216, 168, kernel_size=4, stride=2, padding=1, bias=False),
            nn.GroupNorm(get_num_groups(168), 168),
            nn.SiLU(inplace=True),
        )
        self.stage5_up = nn.Sequential(
            ScaledMBConvBlock(168, 168, expansion=6, stride=1),
            ScaledMBConvBlock(168, 168, expansion=6, stride=1),
            ScaledMBConvBlock(168, 168, expansion=6, stride=1),
        )

        self.stage4_up = nn.Sequential(
            ScaledMBConvBlock(168, 120, expansion=6, stride=1),
            ScaledMBConvBlock(120, 120, expansion=6, stride=1),
            ScaledMBConvBlock(120, 120, expansion=6, stride=1),
        )

        self.upsample3 = nn.Sequential(
            nn.ConvTranspose2d(120, 96, kernel_size=4, stride=2, padding=1, bias=False),
            nn.GroupNorm(get_num_groups(96), 96),
            nn.SiLU(inplace=True),
        )
        self.stage3_up = nn.Sequential(
            ScaledMBConvBlock(96, 96, expansion=6, stride=1),
            ScaledMBConvBlock(96, 96, expansion=6, stride=1),
            ScaledMBConvBlock(96, 96, expansion=6, stride=1),
        )

        self.upsample2 = nn.Sequential(
            nn.ConvTranspose2d(96, 72, kernel_size=4, stride=2, padding=1, bias=False),
            nn.GroupNorm(get_num_groups(72), 72),
            nn.SiLU(inplace=True),
        )
        self.stage2_up = nn.Sequential(
            ScaledMBConvBlock(72, 72, expansion=6, stride=1),
            ScaledMBConvBlock(72, 72, expansion=6, stride=1),
            ScaledMBConvBlock(72, 72, expansion=6, stride=1),
        )

        self.stage1_up = nn.Sequential(
            ScaledMBConvBlock(72, 48, expansion=1, stride=1),
            ScaledMBConvBlock(48, 48, expansion=1, stride=1),
            ScaledMBConvBlock(48, 48, expansion=1, stride=1),
        )

        self.upsample_final = nn.Sequential(
            nn.ConvTranspose2d(48, 48, kernel_size=4, stride=2, padding=1, bias=False),
            nn.GroupNorm(get_num_groups(48), 48),
            nn.SiLU(inplace=True),
        )

        self.output_head = nn.Sequential(
            nn.Conv2d(48, 32, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, out_channels, 1),
        )

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        elif isinstance(m, nn.ConvTranspose2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        elif isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, z):
        x = self.fc(z)
        x = x.view(x.size(0), 512, 8, 8)

        x = self.bottleneck(x)
        x = self.upsample7(x)
        x = self.stage7_up(x)
        x = self.stage6_up(x)
        x = self.upsample5(x)
        x = self.stage5_up(x)
        x = self.stage4_up(x)
        x = self.upsample3(x)
        x = self.stage3_up(x)
        x = self.upsample2(x)
        x = self.stage2_up(x)
        x = self.stage1_up(x)
        x = self.upsample_final(x)
        x = self.output_head(x)

        return x


class ScaledEfficientClassifierMT(nn.Module):
    """Scaled supervised VAE with multi-task classification."""

    def __init__(
        self,
        in_channels=16,
        latent_dim=1024,
        tab_dim=12,
        num_tasks=3,
        vae_weight=1.0,
        clf_weight=0.5,
    ):
        super().__init__()
        self.num_tasks = num_tasks
        self.vae_weight = vae_weight
        self.clf_weight = clf_weight

        self.encoder = ScaledEfficientNetEncoder(in_channels, latent_dim)
        self.decoder = ScaledEfficientNetDecoder(latent_dim, in_channels)

        self.shared_l1 = nn.Linear(latent_dim, 256)
        self.norm1 = nn.LayerNorm(256)
        self.shared_dropout = nn.Dropout(0.3)

        self.shared_l2 = nn.Linear(256 + tab_dim, 128)
        self.norm2 = nn.LayerNorm(128)
        self.shared_dropout2 = nn.Dropout(0.2)

        self.task_heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(128, 64),
                    nn.LayerNorm(64),
                    nn.ReLU(),
                    nn.Dropout(0.1),
                    nn.Linear(64, 1),
                )
                for _ in range(num_tasks)
            ]
        )

        self.task_names = [f"task_{i}" for i in range(num_tasks)]

    def set_task_names(self, names):
        assert len(names) == self.num_tasks
        self.task_names = names

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, modalities):
        """Returns a dict with keys: recon_x, mu, logvar, z, task_logits."""
        img, tab = modalities['img'], modalities['tab']
        mu, logvar = self.encoder(img)
        z = self.reparameterize(mu, logvar)
        recon_x = self.decoder(z)

        t = F.relu(self.shared_l1(z))
        t = self.norm1(t)
        t = self.shared_dropout(t)
        t = torch.cat((t, tab), dim=1)
        t = self.shared_l2(t)
        t = F.relu(t)
        t = self.norm2(t)
        t = self.shared_dropout2(t)

        task_logits = {}
        for i, head in enumerate(self.task_heads):
            task_logits[self.task_names[i]] = head(t)

        return {
            "recon_x": recon_x,
            "mu": mu,
            "logvar": logvar,
            "z": z,
            "task_logits": task_logits,
        }

    def loss(self, outputs, targets, beta=1.0, pos_weights=None):
        """
        Args:
            outputs: dict from ``forward`` (recon_x, mu, logvar, z, task_logits).
            targets: dict with ``img`` (input image batch) and ``task_labels`` (dict of tensors).
        Returns:
            dict with total_loss, vae_loss, recon_loss, kl_loss, clf_loss, task_losses.
        """
        img = targets["img"]
        task_labels = targets["task_labels"]
        recon_img = outputs["recon_img"]
        mu = outputs["mu"]
        logvar = outputs["logvar"]
        task_logits = outputs["task_logits"]

        recon_loss = F.l1_loss(recon_img, img, reduction="mean")

        kl_per_dim = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
        kl_loss = kl_per_dim.sum(dim=1).mean()

        vae_loss = recon_loss + beta * kl_loss

        clf_loss = 0.0
        task_losses = {}

        if pos_weights is None:
            pos_weights = {name: 1.0 for name in self.task_names}
        elif isinstance(pos_weights, (list, tuple)):
            pos_weights = {name: w for name, w in zip(self.task_names, pos_weights)}

        for task_name, logit in task_logits.items():
            if task_name not in task_labels:
                continue

            label = task_labels[task_name].to(logit.device).float()
            pos_weight = pos_weights.get(task_name, 1.0)

            task_loss = F.binary_cross_entropy_with_logits(
                logit.squeeze(-1),
                label,
                pos_weight=torch.tensor(pos_weight).to(logit.device),
            )
            task_losses[task_name] = task_loss
            clf_loss += task_loss

        clf_loss = clf_loss / self.num_tasks

        total_loss = self.vae_weight * vae_loss + self.clf_weight * clf_loss
        return {
            "total_loss": total_loss,
            "vae_loss": vae_loss,
            "recon_loss": recon_loss,
            "kl_loss": kl_loss,
            "clf_loss": clf_loss,
            "task_losses": task_losses,
        }
