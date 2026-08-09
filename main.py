import torch
from sklearn.model_selection import train_test_split
from torch import nn
from Model import model
from Datasets import make_data
from Visual import final_graph, animated_graph
from Trainer import training_phase
import numpy as np

model = model()


X, Y = make_data("sin(x)")   # now defaults to 1000 points -> smoother curve

X_scaled = X / np.max(np.abs(X))

Y_scaled = Y / np.max(np.abs(Y))


# converting np arr  ----> torch tensors

x_tensor = torch.from_numpy(X_scaled).float().unsqueeze(1)  # [numbers] ----> [ [1],[2], ...... ]

y_tensor = torch.from_numpy(Y_scaled).float().unsqueeze(1)

X_train, X_test, y_train, y_test = train_test_split(
    x_tensor,
    y_tensor,
    test_size=0.1
)




loss_func = nn.L1Loss()
optim = torch.optim.Adam(params=model.parameters(),
                          lr=0.001)


epochs = 5000

# x_plot=x_tensor tells training_phase to record a prediction snapshot
# every `capture_every` epochs, over the *full* x range, so we can animate
# the fit evolving. This doesn't affect what the model is trained on --
# it still only trains on X_train/y_train.
history, snapshots = training_phase(
    model, epochs, loss_func, optim, X_train, y_train,X_test,y_test,
    x_plot=x_tensor, capture_every=50
)

model.eval()

with torch.inference_mode():
    y_predict = model(x_tensor)




# Watch the network's curve morph from a flat line toward the true function.
# Pass save_path="training.gif" if you want to save it instead of just viewing it.
animated_graph(X_scaled, Y_scaled, snapshots, interval=50)