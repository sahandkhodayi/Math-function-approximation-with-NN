import torch


def training_phase(model, epouch, loss_func, optim, X_train, y_train,X_test,y_test,
                    x_plot=None, capture_every=50):
    """
    Trains the model. If x_plot is provided (a tensor covering the full
    x-range you want to visualize), the function periodically switches to
    eval mode, records a prediction snapshot, then switches back to train
    mode -- so you can later animate how the network's fit evolves.

    Returns:
        history:   list of loss values, one per epoch
        snapshots: list of (epoch, y_pred_numpy) tuples, only populated
                   if x_plot was given
    """
    history = []
    snapshots = []

    if x_plot is not None:
        model.eval()
        with torch.inference_mode():
            snapshots.append((0, model(x_plot).squeeze().numpy().copy()))
        model.train()

    for epuch in range(epouch):

        model.train()
        y_predict = model(X_train)

        loss = loss_func(y_predict, y_train)
        test_loss=loss_func(model(X_test), y_test)

        optim.zero_grad()

        loss.backward()

        optim.step()

        history.append(loss.item())

        if epuch % 1000 == 0:
            print(f"Epoch: {epuch} |Train  Loss: {loss.item():.6f}")
            print(f"Epoch: {epuch} | Test Loss: {test_loss.item():.6f}")

        
        
        if x_plot is not None and epuch % capture_every == 0:
            model.eval()
            with torch.inference_mode():
                snapshots.append((epuch, model(x_plot).squeeze().numpy().copy()))
            model.train()

    return history, snapshots

# def predict(model,)