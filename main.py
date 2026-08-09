
import torch 
from sklearn.model_selection import train_test_split
from torch import nn
from Model import model
from Datasets import make_data
from Visual import final_graph
from Trainer import training_phase
import numpy as np
model=model()


X , Y = make_data("tanh(x)")

X_scaled = X / np.max(np.abs(X))

Y_scaled = Y / np.max(np.abs(Y))




# converting np arr  ----> torch tensors

x_tensor =torch.from_numpy(X_scaled).float().unsqueeze(1) # [numbers ] ----> [  [1],[2], ......  ]                                    

y_tensor = torch.from_numpy(Y_scaled).float().unsqueeze(1)

X_train, X_test, y_train, y_test=train_test_split(x_tensor,
                                                  y_tensor,
                                                  test_size=0.1)

model.reset()


loss_func=nn.L1Loss()
optim=torch.optim.Adam(params=model.parameters(),
                      lr=0.001)



epouch=5000



training_phase(model,5000,loss_func,optim,X_train,y_train)
model.eval()

with torch.inference_mode():
    y_predict = model(x_tensor)


final_graph(X_scaled,Y_scaled,y_predict)