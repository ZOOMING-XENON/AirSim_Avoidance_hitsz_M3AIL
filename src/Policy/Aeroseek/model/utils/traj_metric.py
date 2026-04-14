import torch


class Traj_Smooth:
    def __init__(self):
        pass

    def q_block(self, T: torch.Tensor, P: int = 7, nth: int = 4):
        # T: [B * M]
        k = torch.arange(P + 1, device=T.device, dtype=torch.long)
        fac = torch.ones_like(k, dtype=T.dtype)
        for r in range(nth):
            fac = fac * torch.clamp(k - r, min=0).to(T.dtype)
        i = k.view(-1, 1)
        j = k.view(1, -1)
        mask = (i >= nth) & (j >= nth)
        base = torch.zeros((P + 1, P + 1), dtype=T.dtype, device=T.device)
        power_matrix = (i.to(T.dtype) + j.to(T.dtype) - 2 * nth + 1)
        base = torch.where(
            mask,
            (fac[i] * fac[j]) * (T.unsqueeze(-1).unsqueeze(-1)**power_matrix) / power_matrix,
            base,
        )
        eye = (
            torch.eye(P + 1, device=T.device, dtype=T.dtype)
            .unsqueeze(0)
            .expand(T.shape[0], -1, -1)
        )
        # base = 0.5 * (base + base.transpose(-1, -2)) + 1e-9 * eye
        return base

    def get_smooth(self, coeff: torch.Tensor, P: int, nth: int, T: torch.Tensor):
        # coeff: [B, 3 * (P + 1)]
        coeff = coeff.reshape(-1, 1, 3 * (P + 1))
        dx = coeff[:, :, : P + 1]
        dy = coeff[:, :, P + 1 : 2 * (P + 1)]
        dz = coeff[:, :, 2 * (P + 1) :]
        Q = self.q_block(T, P=P, nth=nth)
        print(Q.shape, dx.shape)
        cost_smooth = (
            dx @ Q @ dx.transpose(-2, -1)
            + dy @ Q @ dy.transpose(-2, -1)
            + dz @ Q @ dz.transpose(-2, -1)
        )
        return cost_smooth

if __name__ == "__main__":
    x = torch.randn(2, 3 * 8)
    t = torch.tensor([1.0, 1.0])
    model = Traj_Smooth()
    cost = model.get_smooth(x, P=7, nth=4, T=t)
    print(cost)