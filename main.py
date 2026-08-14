import torch
from sklearn.model_selection import train_test_split
from torch import nn
from Model import model
from Datasets import make_data
from Visual import final_graph, animated_graph
from Trainer import training_phase
import numpy as np

print(r"""                 _   _       _   _      _                      _    
                | | | |     | \ | |    | |                    | |   
 _ __ ___   __ _| |_| |__   |  \| | ___| |___      _____  _ __| | __
| '_ ` _ \ / _` | __| '_ \  | . ` |/ _ \ __\ \ /\ / / _ \| '__| |/ /
| | | | | | (_| | |_| | | | | |\  |  __/ |_ \ V  V / (_) | |  |   < 
|_| |_| |_|\__,_|\__|_| |_| \_| \_/\___|\__| \_/\_/ \___/|_|  |_|\_\
                                                                    
                                                                    """)

print("--------------------------------------------------------------------------------")



# test for new name 



FUNC=str(input(" inpout your math function to guess ( please use x as equtions symbol !!)"))     # <-- change this to whatever function you're testing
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

# x_plot=x_tensor makes training_phase grab a full-range prediction snapshot
# every `capture_every` epochs, so we can replay how the fit evolved.
history, snapshots = training_phase(
    model, epochs, loss_func, optim, X_train, y_train,X_test,y_test,
    x_plot=x_tensor, capture_every=50
)

model.eval()
with torch.inference_mode():
    y_predict_scaled = model(x_tensor)
    test_loss = loss_func(model(X_test), y_test).item()

print(f"Final test loss: {test_loss:.6f}")

# denormalize back to the function's real scale for a meaningful plot
y_predict = y_predict_scaled.squeeze().numpy() * Y_max
denorm_snapshots = [(epoch, y * Y_max) for epoch, y in snapshots]

final_graph(X, Y, y_predict, func_name=FUNC)

# Replays how the fit evolved as an inline animated window
animated_graph(X, Y, denorm_snapshots, interval=50, func_name=FUNC)