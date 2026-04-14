import time
import torch

def factorial(x):
    fac = 1
    for i in range(x, 0, -1):
        fac *= i
    return fac

class TrajectoryEvaluator:
    def __init__(self, coeffs: torch.Tensor, T_seg: torch.Tensor):
        """
        coeffs: (M, P+1, 3)
        T_seg: (M,)
        """
        self.coeffs = coeffs
        self.T_seg = T_seg
        self.M, self.P1, self.dim = coeffs.shape
        self.P = self.P1 - 1
        self.cumT = torch.cat(
            [
                torch.zeros(1, dtype=T_seg.dtype, device=T_seg.device),
                torch.cumsum(T_seg, dim=0),
            ],
            dim=0,
        )  # (M+1,)

    def _which_segment(self, t: torch.Tensor):
        s = torch.bucketize(t, self.cumT, right=False) - 1
        s = torch.clamp(s, 0, self.M - 1)
        tau = (t - self.cumT[s]) / self.T_seg[s]
        return s, tau

    def evaluate(self, t: torch.Tensor, deriv: int = 0):
        """
        t: [t1, t2...]
        deriv: order
        """
        s, tau = self._which_segment(t)
        k = torch.arange(self.P + 1, dtype=self.coeffs.dtype, device=self.coeffs.device)
        coeff = torch.ones_like(k)  # [P + 1]
        for r in range(deriv):
            coeff = coeff * torch.clamp(k - r, min=0)
        p = torch.clamp(k - deriv, min=0)
        basis = coeff * (tau.unsqueeze(-1) ** p)  # [tau.shape, P+1]
        if deriv > 0:
            basis = basis / (self.T_seg[s].unsqueeze(-1) ** deriv)
        c = self.coeffs[s]  # (tau.shape, P+1, 3)
        out = (c * basis.unsqueeze(-1)).sum(dim=1)
        return out  # (tau.shape, 3)


class Poly7Traj:
    def __init__(self, coeff: torch.Tensor):
        """
        Args:
            coeff (torch.Tensor): [batch_size, 3 * 8]
        """
        self.coeff = coeff.reshape(-1, 3, 8)  # [batch_size, 3, 8]
        self.batch_size = self.coeff.shape[0]

    def get_time_matrix(
        self, t: torch.Tensor, derivative_order: int = 0
    ) -> torch.Tensor:
        """
        Args:
            t (torch.Tensor):  [batch_size]
            derivative_order (int)

        Returns:
            torch.Tensor: [batch_size, 1, 8]
        """
        if t.dim() == 0:
            t = t.unsqueeze(0)

        T = torch.zeros(
            (self.batch_size, 1, 8), device=self.coeff.device, dtype=self.coeff.dtype
        )
        # k: [8] -> [0, 1, 2, 3, 4, 5, 6, 7]
        k = torch.arange(8, device=T.device, dtype=T.dtype)
        mask = k >= derivative_order  # [8]

        n = float(derivative_order)
        log_factorial_term = torch.lgamma(k + 1) - torch.lgamma(k - n + 1)
        factorial_term = torch.exp(log_factorial_term)  # [8]

        power = (k - n).clamp(min=0)  # [8]
        t_unsqueezed = t.unsqueeze(1)  # [batch_size, 1]
        time_term = t_unsqueezed ** power.unsqueeze(0)  # [batch_size, 8]

        T_batch = time_term * factorial_term.unsqueeze(0) * mask.unsqueeze(0)
        return T_batch.unsqueeze(1)  # [batch_size, 1, 8]

    def _get_derivative(self, t: torch.Tensor, order: int) -> torch.Tensor:
        time_matrix = self.get_time_matrix(t, order)  # [batch_size, 1, 8]
        # [batch_size, 3, 8] @ [batch_size, 8, 1] -> [batch_size, 3, 1]
        derivative = self.coeff @ time_matrix.transpose(1, 2)
        return derivative.squeeze(2)  # [batch_size, 3]

    def get_position(self, t: torch.Tensor) -> torch.Tensor:
        return self._get_derivative(t, 0)

    def get_velocity(self, t: torch.Tensor) -> torch.Tensor:
        return self._get_derivative(t, 1)

    def get_acceleration(self, t: torch.Tensor) -> torch.Tensor:
        return self._get_derivative(t, 2)

    def get_jerk(self, t: torch.Tensor) -> torch.Tensor:
        return self._get_derivative(t, 3)

    def get_snap(self, t: torch.Tensor) -> torch.Tensor:
        return self._get_derivative(t, 4)

    def get_crackle(self, t: torch.Tensor) -> torch.Tensor:
        return self._get_derivative(t, 5)


class TrajGenerator:
    def __init__(self, config):
        # for 7-order traj optimizer
        super().__init__()
        self.config = config
        traj_num = getattr(config, "traj_num", 1)
        num_batches = getattr(config, "num_batches", 1)
        self.batch_size = num_batches * traj_num
        self.matrix_dim = 8

    def generate_parameter_matrix(self, device):
        self._A = torch.zeros(
            (self.batch_size, self.matrix_dim, self.matrix_dim), device=device
        )
        self._Q = torch.zeros(
            (self.batch_size, self.matrix_dim, self.matrix_dim), device=device
        )
        self._C = torch.zeros(
            (self.batch_size, self.matrix_dim, self.matrix_dim), device=device
        )
        self._L = torch.zeros(
            (self.batch_size, self.matrix_dim, self.matrix_dim), device=device
        )
        self._R = torch.zeros(
            (self.batch_size, self.matrix_dim, self.matrix_dim), device=device
        )

        # fix-state: p0, v0, a0
        # free-state: p_via, v_via, pf, vf, af
        num_f = 3
        num_p = 5
        self._Rff = torch.zeros((self.batch_size, num_f, num_f), device=device)
        self._Rfp = torch.zeros((self.batch_size, num_f, num_p), device=device)
        self._Rpf = torch.zeros((self.batch_size, num_p, num_f), device=device)
        self._Rpp = torch.zeros((self.batch_size, num_p, num_p), device=device)

    def QPGeneration(self, Via_Time, Total_Time):
        """
        Optimized QP matrix generation for min-snap using vectorized operations.
        
        Args:
            Total_Time (torch.Tensor): (batch_size,)
            Via_Time (torch.Tensor): (batch_size,)
        """
        # Ensure inputs are tensors and handle scalar expansion
        if not isinstance(Total_Time, torch.Tensor):
            Total_Time = torch.tensor(Total_Time, dtype=torch.float32)
        if not isinstance(Via_Time, torch.Tensor):
            Via_Time = torch.tensor(Via_Time, dtype=torch.float32)

        if Total_Time.dim() == 0:
            Total_Time = Total_Time.expand(self.batch_size)
        if Via_Time.dim() == 0:
            Via_Time = Via_Time.expand(self.batch_size)

        B = self.batch_size
        device = Total_Time.device
        dtype = Total_Time.dtype
        
        # Initialize all parameter matrices for the whole batch
        self.generate_parameter_matrix(device)

        # ==========================================================
        # == Vectorized A Matrix (_A) Calculation
        # ==========================================================
        
        # Create polynomial exponent vector k = [0, 1, ..., 7]
        k = torch.arange(self.matrix_dim, device=device, dtype=dtype) # Shape: [8]

        # Set constant rows for t=0 constraints across the whole batch
        self._A[:, 0, 0] = 1  # p(0)
        self._A[:, 1, 1] = 1  # v(0)
        self._A[:, 2, 2] = 2  # a(0)

        # Use broadcasting to compute power series for all times in the batch at once
        # T_unsqueezed shape: [B, 1], k shape: [8] -> pow_T shape: [B, 8]
        T_b = Total_Time.unsqueeze(1)
        t_via_b = Via_Time.unsqueeze(1)
        
        # Position basis vectors: t^k
        pos_basis_T = T_b ** k
        pos_basis_t_via = t_via_b ** k

        # Velocity basis vectors: k * t^(k-1)
        vel_k = k.clone(); vel_k[0] = 0 # Handle k=0 case
        vel_basis_T = vel_k * (T_b ** (k - 1).clamp(min=0))
        vel_basis_t_via = vel_k * (t_via_b ** (k - 1).clamp(min=0))

        # Acceleration basis vectors: k*(k-1)*t^(k-2)
        acc_k = k * (k - 1); acc_k[:2] = 0 # Handle k=0,1 cases
        acc_basis_T = acc_k * (T_b ** (k - 2).clamp(min=0))

        # Fill the A matrix for the entire batch without loops
        self._A[:, 3, :] = pos_basis_t_via
        self._A[:, 4, :] = vel_basis_t_via
        self._A[:, 5, :] = pos_basis_T
        self._A[:, 6, :] = vel_basis_T
        self._A[:, 7, :] = acc_basis_T

        # ==========================================================
        # == Vectorized Q Matrix (_Q) Calculation
        # ==========================================================

        # Create index grids for the 4x4 sub-block where i,j >= 4
        idx = torch.arange(4, self.matrix_dim, device=device, dtype=dtype)
        i = idx.view(-1, 1) # Shape: [4, 1]
        j = idx.view(1, -1) # Shape: [1, 4]

        # Vectorized permutation calculation: P(n,4) = n*(n-1)*(n-2)*(n-3)
        term1_matrix = i * (i - 1) * (i - 2) * (i - 3)
        term2_matrix = j * (j - 1) * (j - 2) * (j - 3)
        
        # Vectorized power calculation
        power_matrix = i + j - 7 # Shape: [4, 4]

        # Combine parts to compute the 4x4 sub-block for the entire batch
        # Broadcast T (shape [B]) with the power_matrix (shape [4, 4])
        H_subblock_batch = (term1_matrix * term2_matrix / (power_matrix + 1e-9)) * \
                        (T_b.view(B, 1, 1) ** power_matrix.unsqueeze(0))

        # Place the computed batch of sub-blocks into the Q matrix
        self._Q[:, 4:, 4:] = H_subblock_batch

        # ==========================================================
        # == Vectorized Final Matrix (_C, _L, _R) Calculations
        # ==========================================================
        
        # These operations are already batch-wise, so they are efficient
        _B_batch = torch.inverse(self._A)
        Ct_batch = torch.eye(self.matrix_dim, device=device, dtype=dtype).unsqueeze(0).expand(B, -1, -1)
        
        self._C = Ct_batch.transpose(-2, -1)
        self._L = _B_batch @ Ct_batch
        
        # Use torch.bmm (batch matrix multiplication) for clarity and efficiency
        _R_batch = self._C.transpose(-2, -1) @ _B_batch.transpose(-2, -1) @ self._Q @ _B_batch @ Ct_batch
        self._R = _R_batch
        
        # Separate R matrix for the whole batch
        num_f = 3
        self._Rff = self._R[:, 0:num_f, 0:num_f]
        self._Rfp = self._R[:, 0:num_f, num_f:]
        self._Rpf = self._R[:, num_f:, 0:num_f]
        self._Rpp = self._R[:, num_f:, num_f:]
        
    # Getter methods
    def getA(self):
        return self._A

    def getQ(self):
        return self._Q

    def getC(self):
        return self._C

    def getL(self):
        return self._L

    def getR(self):
        return self._R

    def getRff(self):
        return self._Rff

    def getRpp(self):
        return self._Rpp

    def getRpf(self):
        return self._Rpf

    def getRfp(self):
        return self._Rfp
