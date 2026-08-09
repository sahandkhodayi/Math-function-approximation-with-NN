import torch
from sklearn.model_selection import train_test_split
from torch import nn
from Model import model
from Datasets import make_data
from Visual import final_graph
from Trainer import training_phase
import numpy as np

FUNC = "sin(5*x)"      # <-- change this to whatever function you're testing
START, END, POINTS = -10, 10, 2000

model = model(num_frequencies=10)   # bump this up for higher-frequency functions

X, Y = make_data(FUNC, start=START, end=END, step=POINTS)

# keep the max values so we can denormalize predictions back to real scale later
X_max = np.max(np.abs(X))
Y_max = np.max(np.abs(Y))

X_scaled = X / X_max
Y_scaled = Y / Y_max

# converting np arr  ----> torch tensors
x_tensor = torch.from_numpy(X_scaled).float().unsqueeze(1)
y_tensor = torch.from_numpy(Y_scaled).float().unsqueeze(1)

X_train, X_test, y_train, y_test = train_test_split(
    x_tensor, y_tensor, test_size=0.1
)

model.reset()

loss_func = nn.L1Loss()
optim = torch.optim.Adam(params=model.parameters(), lr=0.001)

epochs = 5000

history, _ = training_phase(model=model, epouch=epochs,loss_func= loss_func,
                            optim= optim, X_train=X_train,X_test=X_test,y_test=y_test,y_train=y_train)

model.eval()
with torch.inference_mode():
    y_predict_scaled = model(x_tensor)
    test_loss = loss_func(model(X_test), y_test).item()

print(f"Final test loss: {test_loss:.6f}")

# denormalize back to the function's real scale for a meaningful plot
y_predict = y_predict_scaled.squeeze().numpy() * Y_max

final_graph(X, Y, y_predict, func_name=FUNC)