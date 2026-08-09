import torch
from torch import nn




class model(nn.Module):
    
    def __init__(self, Hidden_layer=64,Output=1):
        super().__init__()
        self.layer1=nn.Linear(1,Hidden_layer)
        self.layer2=nn.Linear(Hidden_layer,Hidden_layer)
        self.layer3=nn.Linear(Hidden_layer,Output)
        self.non_linear=nn.Sigmoid()


    def forward(self , x:torch.tensor):
        return self.layer3(
                self.non_linear
                (
                    self.layer2
                    (
                        self.non_linear
                        (
                        self.layer1(x)
                        )
                    )
                )
            )
    def reset(self):
        self.layer1.reset_parameters()
        self.layer2.reset_parameters()
        self.layer3.reset_parameters()
        