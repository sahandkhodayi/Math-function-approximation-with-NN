
import torch 
from sklearn.model_selection import train_test_split
from torch import nn
from Model import model
from Datasets import make_data
from Visual import final_graph
from Trainer import training_phase

model=model()


X , Y = make_data("x**3")
# converting np arr  ----> torch tensors

x_tensor =torch.from_numpy(X).float().unsqueeze(1) # [numbers ] ----> [  [1],[2], ......  ]                                    

y_tensor = torch.from_numpy(Y).float().unsqueeze(1)

X_train, X_test, y_train, y_test=train_test_split(x_tensor,
                                                  y_tensor,
                                                  test_size=0.3,)

model.reset()


loss_func=nn.L1Loss()
optim=torch.optim.Adam(params=model.parameters(),
                      lr=0.01)



epouch=5000



training_phase(model,5000,loss_func,optim,X_train,y_train)
model.eval()

with torch.inference_mode():
    y_predict = model(x_tensor)


final_graph(X,Y,y_predict)