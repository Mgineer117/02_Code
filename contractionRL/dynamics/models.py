import torch
import torch.nn as nn

class DynamicsModel(nn.Module):
    def __init__(self, x_dim, u_dim, hidden_dim=256, activation=torch.relu):
        super(DynamicsModel, self).__init__()

        self.x_dim = x_dim
        self.u_dim = u_dim
        self.activation = activation
        
        # f_hat: x -> f(x)
        self.f_fc1 = torch.nn.Linear(x_dim, hidden_dim)
        self.f_fc2 = torch.nn.Linear(hidden_dim, hidden_dim)
        self.f_fc3 = torch.nn.Linear(hidden_dim, x_dim)

        # B_hat: x -> B(x)
        self.B_fc1 = torch.nn.Linear(x_dim, hidden_dim)
        self.B_fc2 = torch.nn.Linear(hidden_dim, hidden_dim)
        self.B_fc3 = torch.nn.Linear(hidden_dim, x_dim * u_dim)


    def forward(self, x):
        # Compute f_hat(x)
        f = self.activation(self.f_fc1(x))
        f = self.activation(self.f_fc2(f))
        f = self.f_fc3(f)

        # Compute B_hat(x)
        B = self.activation(self.B_fc1(x))
        B = self.activation(self.B_fc2(B))
        B = self.B_fc3(B).unflatten(-1, (self.x_dim, self.u_dim))

        # The columns of B_perp span the null space of B_hat(x).T.
        U, S, _ = torch.linalg.svd(B, full_matrices=True)
        tol = max(self.x_dim, self.u_dim) * torch.finfo(S.dtype).eps * S[..., :1]
        ranks = (S > tol).sum(dim=-1)
        rank = int(ranks.flatten()[0]) if ranks.numel() else min(self.x_dim, self.u_dim)
        if ranks.numel() > 1 and torch.any(ranks != rank):
            raise ValueError("B matrices in a batch must have the same numerical rank")
        B_perp = U[..., :, rank:]
        return f, B, B_perp
