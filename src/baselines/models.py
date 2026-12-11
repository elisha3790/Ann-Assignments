"""Module 2 - The four baseline deep-learning models (PyTorch).

All models take a (batch, n_features) float tensor and return one fraud LOGIT per row.
  1. MLP        - standard multilayer perceptron
  2. ResMLP     - residual MLP (skip connections)
  3. CNN1D      - 1D convolutions over the feature vector
  4. TabNet     - attentive tabular network (pytorch-tabnet's TabNet module)
"""
import torch
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, input_dim: int, hidden=(256, 128, 64), dropout: float = 0.3):
        super().__init__()
        layers, d = [], input_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class ResBlock(nn.Module):
    def __init__(self, d: int, dropout: float):
        super().__init__()
        self.block = nn.Sequential(
            nn.BatchNorm1d(d), nn.ReLU(), nn.Linear(d, d),
            nn.BatchNorm1d(d), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d, d),
        )

    def forward(self, x):
        return x + self.block(x)


class ResMLP(nn.Module):
    def __init__(self, input_dim: int, width: int = 128, n_blocks: int = 3, dropout: float = 0.2):
        super().__init__()
        self.inp = nn.Linear(input_dim, width)
        self.blocks = nn.Sequential(*[ResBlock(width, dropout) for _ in range(n_blocks)])
        self.head = nn.Sequential(nn.BatchNorm1d(width), nn.ReLU(), nn.Linear(width, 1))

    def forward(self, x):
        return self.head(self.blocks(self.inp(x)))


class CNN1D(nn.Module):
    def __init__(self, input_dim: int, channels=(32, 64), dropout: float = 0.3):
        super().__init__()
        c1, c2 = channels
        self.conv = nn.Sequential(
            nn.Conv1d(1, c1, 3, padding=1), nn.BatchNorm1d(c1), nn.ReLU(),
            nn.Conv1d(c1, c2, 3, padding=1), nn.BatchNorm1d(c2), nn.ReLU(),
            nn.MaxPool1d(2),
        )
        flat = c2 * (input_dim // 2)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(flat, 64),
                                  nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 1))

    def forward(self, x):
        return self.head(self.conv(x.unsqueeze(1)))


class TabNetBaseline(nn.Module):
    """Thin wrapper around pytorch-tabnet's TabNet network so it shares our training loop.
    The sparsity regulariser is exposed as `self.last_m_loss` and added to the loss in training."""

    def __init__(self, input_dim: int, n_d: int = 16, n_a: int = 16, n_steps: int = 3):
        super().__init__()
        from pytorch_tabnet.tab_network import TabNet
        self.net = TabNet(input_dim, 1, n_d=n_d, n_a=n_a, n_steps=n_steps,
                          group_attention_matrix=torch.eye(input_dim))
        self.last_m_loss = torch.tensor(0.0)

    def forward(self, x):
        # Ensure TabNet's internal group_attention_matrix matches the input's device
        if hasattr(self.net, 'tabnet') and hasattr(self.net.tabnet, 'group_attention_matrix'):
            self.net.tabnet.group_attention_matrix = self.net.tabnet.group_attention_matrix.to(x.device)
        out, m_loss = self.net(x)
        self.last_m_loss = m_loss
        return out


REGISTRY = {"mlp": MLP, "resmlp": ResMLP, "cnn1d": CNN1D, "tabnet": TabNetBaseline}


def build_model(name: str, input_dim: int) -> nn.Module:
    return REGISTRY[name](input_dim)
