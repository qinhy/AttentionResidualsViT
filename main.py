from __future__ import annotations

from typing import Any

import torch
from pydantic import Field

import pydantic_torch.nn as nn


class ThreeLayerNet(nn.Module):
    in_features: int = Field(default=10, ge=1)
    hidden_features: int = Field(default=8, ge=1)
    out_features: int = Field(default=5, ge=1)

    linear1: nn.Linear = Field(default=None)
    linear2: nn.Linear = Field(default=None)
    linear3: nn.Linear = Field(default=None)

    def model_post_init(self, context: Any) -> None:
        super().model_post_init(context)
        self.linear1 = nn.Linear(in_features=self.in_features, out_features=self.hidden_features)
        self.linear2 = nn.Linear(in_features=self.hidden_features, out_features=self.hidden_features)
        self.linear3 = nn.Linear(in_features=self.hidden_features, out_features=self.out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear3(self.linear2(self.linear1(x)))


def main() -> None:
    model = ThreeLayerNet(in_features=10, hidden_features=16, out_features=2)
    x = torch.randn(4, 10)
    y = model(x)
    print("output shape:", tuple(y.shape))
    print("parameter count:", sum(parameter.numel() for parameter in model.parameters()))


if __name__ == "__main__":
    main()
