import torch
from torch import nn


class model(nn.Module):

    def __init__(self, Hidden_layer=64, Output=1, num_frequencies=10):
        super().__init__()
        self.num_frequencies = num_frequencies

        # raw x, plus sin/cos of x at several frequencies -> gives the
        # network a much easier time representing fast oscillations
        # (plain MLPs are biased toward learning low-frequency shapes,
        # this is the standard fix: "Fourier feature" input embedding)
        input_dim = 1 + 2 * num_frequencies

        self.layer1 = nn.Linear(input_dim, Hidden_layer)
        self.layer2 = nn.Linear(Hidden_layer, Hidden_layer)
        self.layer3 = nn.Linear(Hidden_layer, Output)
        self.non_linear = nn.Tanh()

    def fourier_features(self, x: torch.Tensor):
        freqs = torch.arange(1, self.num_frequencies + 1,
                              device=x.device, dtype=x.dtype)
        angles = x * freqs * torch.pi          # [N,1] * [F] -> [N,F]
        return torch.cat([x, torch.sin(angles), torch.cos(angles)], dim=1)

    def forward(self, x: torch.Tensor):
        x = self.fourier_features(x)
        return self.layer3(
            self.non_linear(
                self.layer2(
                    self.non_linear(
                        self.layer1(x)
                    )
                )
            )
        )

    def reset(self):
        self.layer1.reset_parameters()
        self.layer2.reset_parameters()
        self.layer3.reset_parameters()