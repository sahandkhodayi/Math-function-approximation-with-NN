import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib.ticker as ticker


def _style_like_desmos(ax):
    ax.axhline(0, color="#444444", linewidth=1.2, zorder=1)
    ax.axvline(0, color="#444444", linewidth=1.2, zorder=1)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(False)

    ax.grid(True, color="#e3e3e3", linewidth=0.9, zorder=0)
    ax.set_axisbelow(True)

    ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=10))
    ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=8))
    ax.tick_params(colors="#555555")


def final_graph(X, Y, y_predict, func_name=None):
    """
    X, Y:        the TRUE function in its ORIGINAL (denormalized) scale
    y_predict:   the network's prediction, already converted back to the
                 same original scale (multiply by Y_max before calling this)
    func_name:   optional string shown as the plot title, e.g. "sin(5*x)"
    """
    X = np.asarray(X).squeeze()
    Y = np.asarray(Y).squeeze()
    y_predict = np.asarray(y_predict).squeeze()

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.plot(X, Y, label="True Function", color="#2166ac", linewidth=1.6, zorder=3)
    ax.plot(X, y_predict, label="Neural Network", color="#e66101", linewidth=1.6, zorder=3)

    _style_like_desmos(ax)
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)

    if func_name:
        ax.set_title(func_name, fontsize=13, color="#333333")

    plt.tight_layout()
    plt.show()


def animated_graph(X, Y, snapshots, interval=50, save_path=None, func_name=None, show=True):
    """
    snapshots: list of (epoch, y_pred_numpy) tuples captured during training.
    X, Y here can be scaled or denormalized -- just make sure the y values
    in `snapshots` are on the same scale as Y.
    show: set False for CLI runs where you just want the saved file, not a
          blocking window.
    """
    X = np.asarray(X).squeeze()
    Y = np.asarray(Y).squeeze()

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.plot(X, Y, label="True Function", color="#2166ac", linewidth=1.6, zorder=3)
    nn_line, = ax.plot([], [], label="Neural Network", color="#e66101", linewidth=1.6, zorder=3)
    epoch_text = ax.text(0.02, 0.95, "", transform=ax.transAxes, color="#333333")

    ax.set_xlim(X.min(), X.max())
    y_pad = 0.1 * (Y.max() - Y.min() + 1e-8)
    ax.set_ylim(Y.min() - y_pad, Y.max() + y_pad)

    _style_like_desmos(ax)
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)
    if func_name:
        ax.set_title(func_name, fontsize=13, color="#333333")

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

    if show:
        plt.show()
    else:
        plt.close(fig)
    return ani


def live_training_plot(X, Y, func_name=None):
    plt.ion()
    fig, ax = plt.subplots(figsize=(12, 6))

    X = np.asarray(X).squeeze()
    Y = np.asarray(Y).squeeze()

    ax.plot(X, Y, label="True Function", color="#2166ac", linewidth=1.6, zorder=3)
    nn_line, = ax.plot(X, [0] * len(X), label="Neural Network", color="#e66101", linewidth=1.6, zorder=3)
    epoch_text = ax.text(0.02, 0.95, "", transform=ax.transAxes, color="#333333")

    ax.set_xlim(X.min(), X.max())
    y_pad = 0.1 * (Y.max() - Y.min() + 1e-8)
    ax.set_ylim(Y.min() - y_pad, Y.max() + y_pad)

    _style_like_desmos(ax)
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)
    if func_name:
        ax.set_title(func_name, fontsize=13, color="#333333")

    fig.canvas.draw()
    plt.pause(0.001)

    return fig, nn_line, epoch_text


def update_live_plot(fig, nn_line, epoch_text, X, y_pred, epoch, loss):
    loss_str = f"{loss:.5f}" if loss is not None else "starting..."
    nn_line.set_data(X, y_pred)
    epoch_text.set_text(f"Epoch: {epoch} | Loss: {loss_str}")
    fig.canvas.draw()
    fig.canvas.flush_events()
    plt.pause(0.001)