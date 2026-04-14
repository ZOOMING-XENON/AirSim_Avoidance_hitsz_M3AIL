import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
from safetensors.torch import load_file

from Aeroseek.model.utils import utils


class PatchEmbed(nn.Module):
    def __init__(self, in_chans=1, embed_dim=16, patch_size=16):
        super().__init__()
        self.proj = nn.Conv2d(
            in_chans, embed_dim, kernel_size=patch_size, stride=patch_size
        )

    def forward(self, x):
        x = self.proj(x)  # [B, embed_dim, H/patch, W/patch]
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)  # [B, N, C]
        return x, (H, W)


class WindowAttention(nn.Module):
    def __init__(self, dim, window_size=7, num_heads=2):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, H, W):
        B, N, C = x.shape
        # 仅处理图像tokens (假设输入不包含cls_token)
        x = x.view(B, H, W, C)
        # 填充到窗口大小的整数倍
        pad_h = (self.window_size - H % self.window_size) % self.window_size
        pad_w = (self.window_size - W % self.window_size) % self.window_size
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))  # [B, HP, WP, C]
            Hp, Wp = H + pad_h, W + pad_w
        else:
            Hp, Wp = H, W
        # 划分窗口 [B, Hp//ws, Wp//ws, ws, ws, C]
        x = x.view(
            B,
            Hp // self.window_size,
            self.window_size,
            Wp // self.window_size,
            self.window_size,
            C,
        )
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous()
        x = x.view(-1, self.window_size * self.window_size, C)  # [B*num_win, ws*ws, C]

        # 自注意力计算
        qkv = self.qkv(x).reshape(
            -1,
            self.window_size * self.window_size,
            3,
            self.num_heads,
            C // self.num_heads,
        )
        qkv = qkv.permute(2, 0, 3, 1, 4)  # [3, B*num_win, num_heads, ws*ws, head_dim]
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)

        x = (
            (attn @ v)
            .transpose(1, 2)
            .reshape(-1, self.window_size * self.window_size, C)
        )
        x = self.proj(x)

        # 合并窗口
        x = x.view(
            B,
            Hp // self.window_size,
            Wp // self.window_size,
            self.window_size,
            self.window_size,
            C,
        )
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous()
        x = x.view(B, Hp, Wp, C)

        # 移除填充
        if pad_h > 0 or pad_w > 0:
            x = x[:, :H, :W, :].contiguous()

        return x.view(B, H * W, C)


class GlobalAttention(nn.Module):
    def __init__(self, dim, num_heads=2):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, H, W):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # [3, B, num_heads, N, head_dim]
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        return x


class PositionEmbeddingRandom(nn.Module):
    """
    Positional encoding using random spatial frequencies.
    """

    def __init__(self, num_pos_feats: int = 64, scale: Optional[float] = None) -> None:
        super().__init__()
        if scale is None or scale <= 0.0:
            scale = 1.0
        self.register_buffer(
            "positional_encoding_gaussian_matrix", scale * torch.randn(2, num_pos_feats)
        )

    def _pe_encoding(self, coords: torch.Tensor) -> torch.Tensor:
        """Positionally encode points that are normalized to [0,1]."""
        # assuming coords are in [0, 1]^2 square and have [d_1 x ... x d_n, 2] shape
        positional_encoding_gaussian_matrix = (
            self.positional_encoding_gaussian_matrix.to(coords)
        )
        coords = 2 * coords - 1
        coords = coords @ positional_encoding_gaussian_matrix
        coords = 2 * np.pi * coords
        # outputs [d_1 x ... x d_n, C] shape
        return torch.cat([torch.sin(coords), torch.cos(coords)], dim=-1)

    def forward(self, size: Tuple[int, int]) -> torch.Tensor:
        """Generate positional encoding for a grid of the specified size."""
        h, w = size
        grid = torch.ones((h, w)).to(self.positional_encoding_gaussian_matrix.device)
        y_embed = grid.cumsum(dim=0) - 0.5
        x_embed = grid.cumsum(dim=1) - 0.5
        y_embed = y_embed / h
        x_embed = x_embed / w
        pe = self._pe_encoding(torch.stack([x_embed, y_embed], dim=-1))
        return pe.unsqueeze(0).flatten(1, 2)  # 1 X HW X C

    def forward_with_coords(
        self, coords_input: torch.Tensor, image_size: Tuple[int, int]
    ) -> torch.Tensor:
        """Positionally encode points that are not normalized to [0,1]."""
        coords = coords_input.clone()
        coords[:, :, 0] = coords[:, :, 0] / image_size[1]
        coords[:, :, 1] = coords[:, :, 1] / image_size[0]
        return self._pe_encoding(coords)  # B x N x C


class HybridAttentionBlock(nn.Module):
    def __init__(self, dim, num_heads, window_size=7, has_window_attn=True):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.has_window_attn = has_window_attn

        if has_window_attn:
            self.window_attn = WindowAttention(dim, window_size, num_heads)
        else:
            self.global_attn = GlobalAttention(dim, num_heads)

        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim)
        )

    def forward(self, x, H, W):
        cls_token = x[:, :1]  # [B, 1, C]
        img_tokens = x[:, 1:]  # [B, N-1, C]

        if self.has_window_attn:
            img_tokens = img_tokens + self.window_attn(self.norm1(img_tokens), H, W)
            x = torch.cat([cls_token, img_tokens], dim=1)
            x = x + self.mlp(self.norm2(x))
            return x
        else:
            x = x + self.global_attn(self.norm1(x), H, W)
            return x + self.mlp(self.norm2(x))


class Aeroseek(nn.Module):
    def __init__(
        self,
        in_chans=1,
        embed_dim=128,
        patch_size=16,
        num_layers=12,
        num_heads=8,
        window_size=7,
        input_state_dim=9,
        output_state_dim=10,
        traj_num=3,
        hidden_dim=256,
        device="cuda",
    ):
        super().__init__()
        self.model_type = "vit"
        self.device = device
        self.patch_embed = PatchEmbed(in_chans, embed_dim, patch_size)
        self.pos_encoder = PositionEmbeddingRandom(embed_dim // 2)

        # 交替使用局部和全局注意力
        self.blocks = nn.ModuleList(
            [
                HybridAttentionBlock(
                    dim=embed_dim,
                    num_heads=num_heads,
                    window_size=window_size,
                    has_window_attn=(i % 3 != 2),  # 每3个块中2个局部1个全局
                )
                for i in range(num_layers)
            ]
        )
        self.traj_num = traj_num
        self.input_state_dim = input_state_dim
        self.output_state_dim = output_state_dim
        self.embed_dim = embed_dim
        self.state_proj = nn.Linear(input_state_dim, embed_dim)
        self.state_pos_embedding = nn.Parameter(torch.randn(embed_dim))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_state_dim * traj_num),
        )

    def forward(self, depth, obs=None, **kwgs):
        # depth: [batch, 1, <height>, <width>]
        # obs: [batch, input_state_dim]
        x, state = depth, obs
        x, (H, W) = self.patch_embed(x)  # [B, N, C]
        B = x.shape[0]

        x = x + self.pos_encoder((H, W))  # position encoding

        if state is not None:
            cls_token_embedding = self.state_proj(state).unsqueeze(1)  # [B, 1, C]
            cls_token = cls_token_embedding + self.state_pos_embedding
        else:
            cls_token = self.cls_token.expand(B, -1, -1)

        x = torch.cat([cls_token, x], dim=1)  # [B, 1+N, C]

        for blk in self.blocks:
            x = blk(x, H, W)

        cls_token_final = self.norm(x[:, 0])  # [B, C]
        end_state = self.head(cls_token_final).reshape(
            -1, self.output_state_dim
        )  # [B * traj_num, state_dim]
        pred_state = torch.nn.functional.tanh(end_state[:, :9])
        pred_loss = torch.nn.functional.relu(end_state[:, 9:10])
        return torch.cat((pred_state, pred_loss), dim=-1)  # [B * traj_num, state_dim]

    @staticmethod
    def pred_to_endstate(outputs, uav_param: utils.UAVParam):
        # outputs: [B * traj_num, state_dim]
        half_hfov = uav_param.hfov * 0.5 * np.pi / 180
        half_vfov = uav_param.vfov * 0.5 * np.pi / 180

        delta_yaw = outputs[:, 0] * half_hfov
        delta_pitch = outputs[:, 1] * half_vfov
        length = outputs[:, 2] * uav_param.radio_range + uav_param.radio_range

        endstate_x = torch.cos(delta_pitch) * torch.cos(delta_yaw) * length
        endstate_y = torch.cos(delta_pitch) * torch.sin(delta_yaw) * length
        endstate_z = torch.sin(delta_pitch) * length

        endstate_p = torch.stack((endstate_x, endstate_y, endstate_z), dim=1)
        endstate_vp = outputs[:, 3:6] * uav_param.vel_max
        endstate_ap = outputs[:, 6:9] * uav_param.acc_max
        loss_pred = outputs[:, 9:10]
        endstate = torch.cat((endstate_p, endstate_vp, endstate_ap, loss_pred), dim=-1)
        return endstate, length  # [batch_size * traj_num, [xp yp zp xv yv zv xa ya za loss]] body frame

    def test_policy(
        self, depth, vel_c, acc_c, goal_c_dir, uav_param: utils.UAVParam
    ):
        # expand to the batchsize
        depth = np.expand_dims(depth, axis=0)
        vel_c = np.expand_dims(vel_c, axis=0)
        acc_c = np.expand_dims(acc_c, axis=0)
        goal_c_dir = np.expand_dims(goal_c_dir, axis=0)
        # transform observation to body frame
        depth = torch.from_numpy(depth).to(self.device)
        vel_acc_norm_c = uav_param.normalize_obs(np.hstack((vel_c, acc_c)))
        obs_norm_c = np.hstack((vel_acc_norm_c, goal_c_dir))
        obs_norm_input = torch.from_numpy(obs_norm_c).to(self.device).to(torch.float32)
        outputs = self.forward(depth=depth, obs=obs_norm_input)
        endstates = self.pred_to_endstate(outputs, uav_param)[0][:, :10].cpu().numpy() 
        ans = endstates[:, :9].reshape(1, -1, 9) # numpy
        return ans


def load_model(args):
    """
    Load Aeroseek model with configuration from command line arguments
    """
    model_config = {
        "in_chans": args.in_chans,
        "embed_dim": args.embed_dim,
        "patch_size": args.patch_size,
        "num_layers": args.num_layers,
        "num_heads": args.num_heads,
        "window_size": args.window_size,
        "input_state_dim": args.input_state_dim,
        "output_state_dim": args.output_state_dim,
        "traj_num": args.traj_num,
        "hidden_dim": args.hidden_dim,
        "device": args.device,
    }
    print("Initializing model with configuration:")
    for k, v in model_config.items():
        print(f"  {k}: {v}")
    model = Aeroseek(**model_config).to(args.device)
    # Load pretrained weights if specified
    if args.ckpt_path:
        print(f"Loading weights from {args.ckpt_path}")
        try:
            ckpt = load_file(args.ckpt_path)
            model.load_state_dict(ckpt, strict=False)
            print("Weights loaded successfully")
        except Exception as e:
            print(f"Error loading weights: {e}")
            print("Continuing with random initialization")
    return model


if __name__ == "__main__":
    model = Aeroseek(embed_dim=256, window_size=5)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")

    depth = torch.randn(2, 1, 480, 640)
    state = torch.randn(2, 9)
    output = model(depth, state)
    print(f"Output shape: {output.shape}")
