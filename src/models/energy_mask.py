import torch
import torch.nn as nn
import torch.nn.functional as F

class EnergyMaskLayer(nn.Module):
    def __init__(self, in_channels, patch_size, lambda_u, gamma_p, temperature=1.0):
        super().__init__()
        self.patch_size = patch_size
        self.input_dim = in_channels * patch_size * patch_size
        self.lambda_u = lambda_u
        self.gamma_p = gamma_p
        self.temperature = temperature
        self.mask_net = nn.Linear(self.input_dim, 1, bias=False)
        self.b_i = None

    def _ensure_bias(self, num_patches, device):
        if self.b_i is None or self.b_i.shape[1] != num_patches:
            self.b_i = nn.Parameter(torch.ones(1, num_patches, device=device) * 6.0)

    def extract_patches(self, x):
        x_unf = F.unfold(x, kernel_size=self.patch_size, stride=self.patch_size)
        return x_unf.transpose(1, 2)  # [B, N, D]

    def fold_patches(self, x_unf, output_size):
        x_unf = x_unf.transpose(1, 2)
        return F.fold(x_unf, output_size=output_size, kernel_size=self.patch_size, stride=self.patch_size)

    def _pairwise_feature_penalty_8n(self, p_hat, grid_shape):
        B, N, D = p_hat.shape
        H, W = grid_shape
        p = p_hat.view(B, H, W, D)
        sim_sum = 0.0

        for dy, dx in [(0, 1), (0, -1), (1, 0), (-1, 0),
                       (1, 1), (1, -1), (-1, 1), (-1, -1)]:
            y0, y1 = max(0, -dy), H - max(0, dy)
            x0, x1 = max(0, -dx), W - max(0, dx)
            yn0, yn1 = y0 + dy, y1 + dy
            xn0, xn1 = x0 + dx, x1 + dx

            src = p[:, y0:y1, x0:x1, :]
            nbr = p[:, yn0:yn1, xn0:xn1, :]
            sim = (src * nbr).sum(-1)

            out = torch.zeros((B, H, W), device=p.device)
            out[:, y0:y1, x0:x1] = sim
            sim_sum += out

        return F.softplus(sim_sum).flatten(1)  # [B, N]

    def forward(self, x, forced_mask=None):
        feat_H, feat_W = x.shape[2], x.shape[3]
        if feat_H % self.patch_size != 0 or feat_W % self.patch_size != 0:
            raise ValueError(
                f"Feature map size {feat_H}x{feat_W} not divisible by patch_size {self.patch_size}"
            )

        patches = self.extract_patches(x)  # [B, N, D]
        H_grid = feat_H // self.patch_size
        W_grid = feat_W // self.patch_size
        N = patches.shape[1]
        self._ensure_bias(N, x.device)

        eps = 1e-6
        p_hat = patches / (patches.norm(p=2, dim=-1, keepdim=True) + eps)
        z = self.mask_net(p_hat).squeeze(-1) + self.b_i  # [B, N]

        keep_prob = torch.sigmoid(-z / max(self.temperature, 1e-6))
        keep_mask = forced_mask if forced_mask is not None else keep_prob

        E_unary = self.lambda_u * F.softplus(z)
        if self.gamma_p > 0:
            E_pair = self.gamma_p * self._pairwise_feature_penalty_8n(p_hat, (H_grid, W_grid))
        else:
            E_pair = torch.zeros_like(E_unary)

        energy = E_unary + E_pair

        patches_masked = patches * keep_mask.unsqueeze(-1)
        x_out = self.fold_patches(patches_masked, (feat_H, feat_W))

        return x_out, {
            "keep_mask": keep_mask,
            "keep_prob": keep_prob,
            "z": z,
            "energy": energy,
            "num_patches": N,
            "grid_shape": (H_grid, W_grid),
        }
