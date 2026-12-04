import torch
import torch.nn as nn
import torch.nn.functional as F


def _left_null_space(B):
    U, S, _ = torch.linalg.svd(B, full_matrices=True)
    tol = max(B.shape[-2:]) * torch.finfo(S.dtype).eps * S[..., :1]
    ranks = (S > tol).sum(dim=-1)
    rank = int(ranks.flatten()[0]) if ranks.numel() else min(B.shape[-2:])
    if ranks.numel() > 1 and torch.any(ranks != rank):
        raise ValueError("B matrices in a batch must have the same numerical rank")
    return U[..., :, rank:]


class DynamicsModel(nn.Module):
    def __init__(self, x_dim, x_embed_dim, u_dim, hidden_dim=128, activation=torch.tanh):
        super(DynamicsModel, self).__init__()

        self.x_dim = x_dim
        self.x_embed_dim = x_embed_dim
        self.u_dim = u_dim
        self.activation = activation
        
        # f_hat: x -> f(x)
        self.f_fc1 = torch.nn.Linear(x_embed_dim, hidden_dim)
        self.f_fc2 = torch.nn.Linear(hidden_dim, hidden_dim)
        self.f_fc3 = torch.nn.Linear(hidden_dim, x_dim)

        # B_hat: x -> B(x)
        self.B_fc1 = torch.nn.Linear(x_embed_dim, hidden_dim)
        self.B_fc2 = torch.nn.Linear(hidden_dim, hidden_dim)
        self.B_fc3 = torch.nn.Linear(hidden_dim, x_dim * u_dim)


    def get_f_and_B(self, x):
        # Compute f_hat(x)
        f = self.activation(self.f_fc1(x))
        f = self.activation(self.f_fc2(f))
        f = self.f_fc3(f)

        # Compute B_hat(x)
        B = self.activation(self.B_fc1(x))
        B = self.activation(self.B_fc2(B))
        B = self.B_fc3(B).unflatten(-1, (self.x_dim, self.u_dim))
        return f, B

    def forward(self, x):
        f, B = self.get_f_and_B(x)
        # The columns of B_perp span the null space of B_hat(x).T.
        return f, B, _left_null_space(B)


class DynamicsModelEnsemble(nn.Module):
    def __init__(self, x_dim, x_embed_dim, u_dim, num_models=5, hidden_dim=128):
        super(DynamicsModelEnsemble, self).__init__()
        # smooth activation functions first and increasing nonlinearity later.
        activations = (F.tanh, F.softplus, F.gelu, F.silu, F.elu, F.relu, F.leaky_relu, F.sigmoid, F.mish)
        if not 1 <= num_models <= len(activations):
            raise ValueError(f"num_models must be between 1 and {len(activations)}")
        self.models = nn.ModuleList(
            DynamicsModel(x_dim, x_embed_dim, u_dim, hidden_dim, activation) for activation in activations[:num_models]
        )

    def predict_members(self, x):
        """Return f and B with the ensemble member as the leading axis."""
        f_list, B_list = zip(*(model.get_f_and_B(x) for model in self.models))
        return torch.stack(f_list), torch.stack(B_list)

    def forward(self, x):
        f_members, B_members = self.predict_members(x)
        f = f_members.mean(dim=0)
        B = B_members.mean(dim=0)
        return f, B, _left_null_space(B)
