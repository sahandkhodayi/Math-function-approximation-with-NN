import sympy as sp
import numpy as np
import matplotlib.pyplot as plt
import torch 
x = sp.Symbol("x")

def tokenaztion(Token_func):
    Token=sp.sympify(Token_func)

    math_function=sp.lambdify(x,Token,"numpy") # x = input , math_function(x)=np.Token(x)
    return math_function


def make_data(func,start = -20 , end = 20 , step=100 ):

    X=np.linspace(start,end,step)
    Y=func(X)

    return X, Y 

f = tokenaztion("sin(x)")

X , Y = make_data(f)
# converting np arr  ----> torch tensors

x_tensor =torch.from_numpy(X).unsqueeze(1) # [numbers ] ----> [  [1],[2], ......  ]                                    

y_tensor = torch.from_numpy(Y).unsqueeze(1)
print(x_tensor[:5])