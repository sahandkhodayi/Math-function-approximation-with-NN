import matplotlib.pyplot as plt
import matplotlib.animation as animation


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
    return
def animated_graph(X, Y, snapshots, interval=50, save_path=None):
    """
    Animates how the network's prediction curve evolves during training.
 
    Args:
        X, Y:       the true function's x/y arrays (already scaled)
        snapshots:  list of (epoch, y_pred_numpy) tuples from training_phase
        interval:   delay between frames in milliseconds
        save_path:  optional path (e.g. "training.gif") to save the animation
                    instead of / in addition to displaying it
    """
    fig, ax = plt.subplots(figsize=(10, 5))
 
    ax.plot(X, Y, label="True Function", color="tab:blue")
    nn_line, = ax.plot([], [], label="Neural Network", color="tab:orange")
    epoch_text = ax.text(0.02, 0.95, "", transform=ax.transAxes)
 
    ax.set_xlim(X.min(), X.max())
    y_pad = 0.1 * (Y.max() - Y.min() + 1e-8)
    ax.set_ylim(Y.min() - y_pad, Y.max() + y_pad)
    ax.legend(loc="upper right")
    ax.grid()
 
    def update(frame):
        epoch, y_pred = snapshots[frame]
        nn_line.set_data(X, y_pred)
        epoch_text.set_text(f"Epoch: {epoch}")
        return nn_line, epoch_text
 
    ani = animation.FuncAnimation(
        fig, update, frames=len(snapshots),
        interval=interval, blit=True, repeat=False
    )
 
    if save_path:
        ani.save(save_path, writer="pillow")
        print(f"Saved animation to {save_path}")
 
    plt.show()
    return ani