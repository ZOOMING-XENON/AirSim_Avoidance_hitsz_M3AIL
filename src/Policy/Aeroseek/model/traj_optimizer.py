import time
import torch

from Aeroseek.model.utils import utils
from Aeroseek.model import gradient_wrapper


# Factorial function
def factorial(x):
    fac = 1
    for i in range(x, 0, -1):
        fac *= i
    return fac


class TrajGenerator:
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.batch_size = config.num_batches * config.traj_num

    def generate_parameter_matrix(self, Time):
        self._A = torch.zeros((self.batch_size, 6, 6)).to(Time)
        self._Q = torch.zeros((self.batch_size, 6, 6)).to(Time)
        self._C = torch.zeros((self.batch_size, 6, 6)).to(Time)
        self._L = torch.zeros((self.batch_size, 6, 6)).to(Time)
        self._R = torch.zeros((self.batch_size, 6, 6)).to(Time)
        self._Rff = torch.zeros((self.batch_size, 3, 3)).to(Time)
        self._Rfp = torch.zeros((self.batch_size, 3, 3)).to(Time)
        self._Rpf = torch.zeros((self.batch_size, 3, 3)).to(Time)
        self._Rpp = torch.zeros((self.batch_size, 3, 3)).to(Time)

    def QPGeneration(self, Time):
        print("----------------")
        print(time.time())
        self.generate_parameter_matrix(Time)

        for bs in range(self.batch_size):
            dt = Time[bs]
            Ab = torch.zeros((6, 6)).to(Time)
            for i in range(3):
                Ab[2 * i, i] = factorial(i)
                for j in range(i, 6):
                    Ab[2 * i + 1, j] = (
                        factorial(j) / factorial(j - i) * torch.pow(dt, j - i)
                    )

            self._A[bs, :, :] = Ab

            # Produce the Minimum Jerk cost function, the Hessian Matrix
            H = torch.zeros((6, 6)).to(Time)
            for i in range(3, 6):
                for j in range(3, 6):
                    H[i, j] = (
                        (i * (i - 1) * (i - 2) * j * (j - 1) * (j - 2))
                        / (i + j - 5)
                        * torch.pow(dt, (i + j - 5))
                    )

            self._Q[bs, :, :] = (
                H  # Only minimum Jerk term is considered here in the Hessian matrix
            )

            # Call to StackOptiDep function
            num_f = 3  # initial positions, velocities, and accelerations
            num_p = 3
            num_d = 6

            Ct = torch.zeros((num_d, num_f + num_p)).to(Time)
            Ct[0, 0] = 1
            Ct[2, 1] = 1
            Ct[4, 2] = 1  # Stack the start point

            Ct[1, 3] = 1
            Ct[3, 4] = 1
            Ct[5, 5] = 1  # Stack the end point

            _B = Ab.inverse()
            self._C[bs, :, :] = Ct.transpose(
                -2, -1
            )  # one row only have single one, so C * CT = E
            self._L[bs, :, :] = _B @ Ct  # _L * [df, dp].T is coefficient of traj
            _R = (
                Ct.transpose(-2, -1) @ _B.transpose(-2, -1) @ H @ _B @ Ct
            )  # minimum jerk
            self._R[bs, :, :] = _R  # minimum jerk

            # Separate R matrix
            self._Rff[bs, :, :] = _R[0:3, 0:3]
            self._Rfp[bs, :, :] = _R[0:3, 3:6]
            self._Rpf[bs, :, :] = _R[3:6, 0:3]
            self._Rpp[bs, :, :] = _R[3:6, 3:6]
        print(time.time())
        print("----------------")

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


class Poly5Traj:
    def __init__(self, coeff: torch.Tensor):
        self.coeff = coeff.reshape(-1, 3, 6)  # [batch_size, 3, 6]
        self.batch_size = coeff.shape[0] if coeff is not None else 0

    # t: [batch_size]
    def get_time_matrix(self, t, derivative_order=0):
        T = torch.zeros((self.batch_size, 1, 6)).to(t)
        for bs in range(self.batch_size):
            for i in range(derivative_order, 6):
                T[bs, :, i] = (
                    torch.pow(t[bs], i - derivative_order)
                    * factorial(i)
                    / factorial(i - derivative_order)
                )
        return T  # [batch_size, 1, 6]

    # t: [batch_size]
    def get_position(self, t):
        time_matrix = self.get_time_matrix(t, 0)  # [batch_size, 1, 6]
        pos = self.coeff @ time_matrix.transpose(1, 2)  # [batch_size, 3, 1]
        return pos.squeeze(2)  # [batch_size, 3]

    # t: [batch_size]
    def get_velocity(self, t):
        time_matrix = self.get_time_matrix(t, 1)  # [batch_size, 1, 6]
        vel = self.coeff @ time_matrix.transpose(1, 2)  # [batch_size, 3, 1]
        return vel.squeeze(2)  # [batch_size, 3]

    # t: [batch_size]
    def get_acceleration(self, t):
        time_matrix = self.get_time_matrix(t, 2)  # [batch_size, 1, 6]
        acc = self.coeff @ time_matrix.transpose(1, 2)  # [batch_size, 3, 1]
        return acc.squeeze(2)  # [batch_size, 3]

    # t: [batch_size]
    def get_jerk(self, t):
        time_matrix = self.get_time_matrix(t, 3)  # [batch_size, 1, 6]
        jerk = self.coeff @ time_matrix.transpose(1, 2)  # [batch_size, 3, 1]
        return jerk.squeeze(2)  # [batch_size, 3]


class TrajOptimizer:
    def __init__(self, config=None):
        self.config = config
        self.batch_size = config.num_batches * config.traj_num
        self.cost_goal_weight = config.wg
        self.cost_smooth_weight = config.ws
        self.cost_collide_weight = config.wc
        self.traj_generator = TrajGenerator(self.config)
        self.env_grad_wrapper = gradient_wrapper.Env_Grad(self.batch_size)
        self.env_grad_layer = gradient_wrapper.CollisionCostLayer.apply

    # start_state: [[xp yp zp xv yv zv xa ya za]] in world frame [batch_size, 9]
    # end_state:   [[xp yp zp xv yv zv xa ya za]] in world frame [batch_size, 9]
    def optimize_trajectory(
        self,
        start_state: torch.Tensor,
        end_state: torch.Tensor,
        Time,  # [batch_size]
        map_id,  # [batch_size]
        target_velocity,
        target_position,
    ):
        self.traj_generator.QPGeneration(Time)
        dfx = start_state[:, [0, 3, 6]].reshape(-1, self.config.traj_num, 3)
        dfy = start_state[:, [1, 4, 7]].reshape(-1, self.config.traj_num, 3)
        dfz = start_state[:, [2, 5, 8]].reshape(-1, self.config.traj_num, 3)

        dpx = end_state[:, [0, 3, 6]].reshape(-1, self.config.traj_num, 3)
        dpy = end_state[:, [1, 4, 7]].reshape(-1, self.config.traj_num, 3)
        dpz = end_state[:, [2, 5, 8]].reshape(-1, self.config.traj_num, 3)

        dfx[:, 1:, :] = dpx[:, :-1, :]
        dfy[:, 1:, :] = dpy[:, :-1, :]
        dfz[:, 1:, :] = dpz[:, :-1, :]

        dfx = dfx.reshape(self.batch_size, 3)  # [batch_size, 3]
        dfy = dfy.reshape(self.batch_size, 3)  # [batch_size, 3]
        dfz = dfz.reshape(self.batch_size, 3)  # [batch_size, 3]

        dpx = dpx.reshape(self.batch_size, 3)  # [batch_size, 3]
        dpy = dpy.reshape(self.batch_size, 3)  # [batch_size, 3]
        dpz = dpz.reshape(self.batch_size, 3)  # [batch_size, 3]

        dx = torch.cat((dfx, dpx), dim=-1)
        dy = torch.cat((dfy, dpy), dim=-1)
        dz = torch.cat((dfz, dpz), dim=-1)

        coeff = self.get_coefficients(dx, dy, dz)  # [batch_size, 18]
        poly5_traj = Poly5Traj(coeff)

        # Calculate the cost
        cost_smooth = self.get_smooth_cost(dx, dy, dz)
        # cost_velocity = self.get_velocity_cost(poly5_traj, Time)
        cost_goal = self.get_goal_cost(end_state, target_position)
        cost_collide = self.get_collision_cost(coeff, Time, map_id)
        # print(cost_smooth.shape, cost_goal.shape, cost_collide.shape)
        total_cost = (
            self.cost_goal_weight * cost_goal
            + self.cost_smooth_weight * cost_smooth
            + self.cost_collide_weight * cost_collide
        )
        cost_components = {
            "cost_goal": cost_goal.detach().mean().item(),
            "cost_smooth": cost_smooth.detach().mean().item(),
            "cost_collide": cost_collide.detach().mean().item(),
            "total_cost": total_cost,  # [batch_size, 1]
        }
        return cost_components

    # dx: [batch_size, 6] dy: [batch_size, 6] dz: [batch_size, 6] world frame
    def get_smooth_cost(self, dx, dy, dz):
        dx = dx.unsqueeze(-2)  # [batch_size, 1, 6]
        dy = dy.unsqueeze(-2)  # [batch_size, 1, 6]
        dz = dz.unsqueeze(-2)  # [batch_size, 1, 6]
        R_ = self.traj_generator.getR()  # [batch_size, 6, 6]
        cost_smooth = (
            dx @ R_ @ dx.transpose(-2, -1)
            + dy @ R_ @ dy.transpose(-2, -1)
            + dz @ R_ @ dz.transpose(-2, -1)
        )
        return cost_smooth.squeeze(-1)  # [batch_size, 1]

    def get_goal_cost(self, end_state: torch.Tensor, goal_w: torch.Tensor):
        pos_w = end_state.reshape(-1, self.config.traj_num, 9)[
            :, -1, 0:3
        ]  # [batch_size, 3]
        pos_g = goal_w.reshape(-1, self.config.traj_num, 3)[:, -1, 0:3]
        cost_goal_f = torch.sum((pos_w - pos_g) ** 2, dim=-1, keepdim=True)
        cost_goal = torch.zeros(end_state.shape[0], 1).to(end_state)
        cost_goal[self.config.traj_num - 1 :: self.config.traj_num] = cost_goal_f
        # cost_goal_z = ((pos_w[:, 2] - goal_w[:, 2])**2).unsqueeze(-1)
        # weight = (
        #     torch.tensor([0.5, 1, 1.5])
        #     .reshape(-1, 1)
        #     .repeat(self.config.num_batches, 1)
        #     .to(end_state)
        # )  # [self.num_batch * self.traj_num, 1]
        return cost_goal  # [batch_size, 1]

    def get_traj_goal_cost(self, poly5_traj: Poly5Traj, total_time):
        dt = total_time / 30
        for t in torch.linspace(dt, total_time, 30):
            pos = poly5_traj.get_position(t)

    def get_velocity_cost(self, poly5_traj: Poly5Traj, total_time):
        pass

    def get_collision_cost(self, coeff, time, map_id):
        cost_collide = self.env_grad_layer(coeff, time, map_id, self.env_grad_wrapper)
        return cost_collide  # [batch_size, 1]

    # dx: [batch_size, 6] dy: [batch_size, 6] dz: [batch_size, 6] world frame
    def get_coefficients(self, dx, dy, dz):
        dx = dx.unsqueeze(-2)  # [batch_size, 1, 6]
        dy = dy.unsqueeze(-2)  # [batch_size, 1, 6]
        dz = dz.unsqueeze(-2)  # [batch_size, 1, 6]
        L_ = self.traj_generator.getL()  # [batch_size, 6, 6]
        coeff_x = (L_ @ dx.transpose(-2, -1)).transpose(-2, -1)  # [batch_size, 1, 6]
        coeff_y = (L_ @ dy.transpose(-2, -1)).transpose(-2, -1)  # [batch_size, 1, 6]
        coeff_z = (L_ @ dz.transpose(-2, -1)).transpose(-2, -1)  # [batch_size, 1, 6]
        coeff = torch.cat((coeff_x, coeff_y, coeff_z), dim=-1)  # [batch_size, 1, 18]
        return coeff.squeeze(-2)  # [batch_size, 18]


if __name__ == "__main__":
    config = utils.load_config_with_ruamel("src/Policy/Aeroseek/config/config.yaml")
    start_state = torch.tensor(
        [
            [0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            [0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        ],
        dtype=torch.float32,
        requires_grad=False,
    )
    end_state = torch.tensor(
        [
            [1.0, 1.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
            [1.0, 1.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 9.0],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    Time = torch.tensor([1.0, 1.0], dtype=torch.float32, requires_grad=True)
    map_id = torch.tensor([0, 0], dtype=torch.int32, requires_grad=False)

    optimizer = TrajOptimizer(config)
    cost = optimizer.optimize_trajectory(
        start_state, end_state, Time, map_id, None, None
    )
    print("Cost of the trajectory:", cost.shape)
    cost.mean().backward()
    print(end_state.grad)
    # coeff = torch.tensor(
    #     [
    #         [1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6],
    #         [1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6],
    #     ],
    #     dtype=torch.float32,
    # )
    # traj = Poly5Traj(coeff)
    # t = torch.tensor([2.0, 1.0])
    # pos = traj.get_velocity(t)
    # print("pos:", pos)
