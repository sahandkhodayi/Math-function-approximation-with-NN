import sympy as sp
import numpy as np


x = sp.Symbol("x")

def tokenaztion(Token_func):
    Token=sp.sympify(Token_func)

    math_function=sp.lambdify(x,Token,"numpy") # x = input , math_function(x)=np.Token(x)
    return math_function


def make_data(func, start=-100, end=100, step=1000):
    # note: 'step' here is actually the NUMBER OF POINTS sampled between
    # start and end (it's passed straight into np.linspace), not a spacing
    # value. Kept the name for backwards compatibility with existing calls.
    # Bumped the default up from 100 -> 1000 so plotted curves look smooth
    # instead of jagged/segmented.
    X=np.linspace(start,end,step)
    tokenized_func=tokenaztion(func)
    Y=tokenized_func(X)

    return X, Y