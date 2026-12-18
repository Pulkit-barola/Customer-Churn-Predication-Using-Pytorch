"""PyTorch Multi-Layer Perceptron (MLP) architecture for Customer Churn Prediction."""

import torch
import torch.nn as nn


class ChurnMLP(nn.Module):
    """Feed-forward neural network with Linear -> BatchNorm1d -> ReLU -> Dropout blocks.

    Outputs raw logits (unnormalized scores) so it pairs with BCEWithLogitsLoss
    for numerical stability during training.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: tuple[int, ...] = (128, 64, 32),
        dropout_rate: float = 0.30,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.dropout_rate = dropout_rate

        layers: list[nn.Module] = []
        in_features = input_dim
        for hidden_dim in hidden_dims:
            layers.extend(
                [
                    nn.Linear(in_features, hidden_dim),
                    nn.BatchNorm1d(hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(p=dropout_rate),
                ]
            )
            in_features = hidden_dim

        # Output layer: single logit for binary classification
        layers.append(nn.Linear(in_features, 1))
        self.network = nn.Sequential(*layers)

        self._init_weights()

    def _init_weights(self) -> None:
        """Apply Kaiming (He) initialization to Linear layers paired with ReLU."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass returning raw logits of shape (batch_size, 1)."""
        return self.network(x)

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Return churn probabilities in [0, 1] using sigmoid."""
        self.eval()
        logits = self.forward(x)
        return torch.sigmoid(logits)
