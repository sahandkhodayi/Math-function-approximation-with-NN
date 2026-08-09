import sympy as sp
import numpy as np


x = sp.Symbol("x")

def tokenaztion(Token_func):
    Token=sp.sympify(Token_func)

    math_function=sp.lambdify(x,Token,"numpy") # x = input , math_function(x)=np.Token(x)
    return math_function


def make_data(func,start = -100 , end = 100, step=100 ):

    X=np.linspace(start,end,step)
    tokenized_func=tokenaztion(func)
    Y=tokenized_func(X)

    return X, Y 


