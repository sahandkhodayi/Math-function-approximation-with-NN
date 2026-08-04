import sympy as sp
import numpy as np
import matplotlib.pyplot as plt
import torch 
from sklearn.model_selection import train_test_split
from torch import nn


x = sp.Symbol("x")

def tokenaztion(Token_func):
    Token=sp.sympify(Token_func)

    math_function=sp.lambdify(x,Token,"numpy") # x = input , math_function(x)=np.Token(x)
    return math_function


def make_data(func,start = -20 , end = 20 , step=100 ):

    X=np.linspace(start,end,step)
    Y=func(X)

    return X, Y 

f = tokenaztion("exp(-x**2+sin(x))*cos(1/x)")

X , Y = make_data(f)
# converting np arr  ----> torch tensors

x_tensor =torch.from_numpy(X).float().unsqueeze(1) # [numbers ] ----> [  [1],[2], ......  ]                                    

y_tensor = torch.from_numpy(Y).float().unsqueeze(1)
print(x_tensor[:5])

X_train, X_test, y_train, y_test=train_test_split(x_tensor,
                                                  y_tensor,
                                                  test_size=0.3,)
X_train = X_train.unsqueeze(1)
y_train = y_train.unsqueeze(1)
y_test=y_test.unsqueeze(1)
X_test=X_test.unsqueeze(1)



class model(nn.Module):
    
    def __init__(self, Hidden_layer=64,Output=1):
        super().__init__()
        self.layer1=nn.Linear(1,Hidden_layer)
        self.layer2=nn.Linear(Hidden_layer,Hidden_layer)
        self.layer3=nn.Linear(Hidden_layer,Output)
        self.non_linear=nn.Tanh()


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
model=model() 

print(x_tensor.dtype)
print(y_tensor.dtype)

print(model.layer1.weight.dtype)


loss_func=nn.L1Loss()
optim=torch.optim.Adam(params=model.parameters(),
                      lr=0.01)





epouch=5000

for epuch in range(epouch):
    
    model.train()
    y_predict=model(X_train)

    loss=loss_func(y_predict,y_train)

    optim.zero_grad()

    loss.backward()
    
    optim.step()



    
    
    
    if epuch %1000==0:
        print(f"Epoch: {epuch} | Loss: {loss.item():.6f}")

model.eval()

with torch.inference_mode():
    y_predict = model(x_tensor)

plt.figure(figsize=(10,5))

plt.plot(
    X,
    Y,
    label="True Function"
)

plt.plot(
    X,
    y_predict.squeeze(),
    label="Neural Network"
)

plt.legend()

plt.grid()

plt.show()