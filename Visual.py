import matplotlib.pyplot as plt



def final_graph(X,Y,y_predict):
    plt.figure(figsize=(10,5))

    plt.plot(
        X,
        Y,
        label="True Function"
    )

    plt.plot(
        X,
        y_predict.squeeze(),
        label="Neural Network"
    )

    plt.legend()

    plt.grid()

    plt.show()