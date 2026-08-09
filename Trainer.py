


def training_phase(model,epouch,loss_func,optim,X_train,y_train):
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

# def predict(model,)