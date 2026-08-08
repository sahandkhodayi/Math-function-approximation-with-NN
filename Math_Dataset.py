
import torch 
from sklearn.model_selection import train_test_split
from torch import nn
from Model import model
from Datasets import make_data
from Visual import final_graph
model=model()


X , Y = make_data("x**2")
# converting np arr  ----> torch tensors

x_tensor =torch.from_numpy(X).float().unsqueeze(1) # [numbers ] ----> [  [1],[2], ......  ]                                    

y_tensor = torch.from_numpy(Y).float().unsqueeze(1)

X_train, X_test, y_train, y_test=train_test_split(x_tensor,
                                                  y_tensor,
                                                  test_size=0.3,)
X_train = X_train.unsqueeze(1)
y_train = y_train.unsqueeze(1)
y_test=y_test.unsqueeze(1)
X_test=X_test.unsqueeze(1)



loss_func=nn.L1Loss()
optim=torch.optim.Adam(params=model.parameters(),
                      lr=0.01)



epouch=5000
def training_phase(model,epouch,loss_func,X_train,y_train):
    history = []
    for epuch in range(epouch):
        
        model.train()
        y_predict=model(X_train)

        loss=loss_func(y_predict,y_train)

        optim.zero_grad()

        loss.backward()
        
        optim.step()

        history.append(loss.item())
        
        if epuch %1000==0:
            print(f"Epoch: {epuch} | Loss: {loss.item():.6f}")
    return history    



training_phase(model,5000,loss_func,X_train,y_train)
model.eval()

with torch.inference_mode():
    y_predict = model(x_tensor)

final_graph(X,Y,y_predict)