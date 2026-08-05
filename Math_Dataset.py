"""
Function Approximator — simple UI wrapper around YOUR original backend.
Nothing about your model/training math is changed — this just exposes
the knobs (function, hidden size, lr, optimizer, epochs) as UI controls
and plots live while it trains.

Run locally:
    pip install PySide6 torch sympy matplotlib numpy scikit-learn
    python neural_lab_simple.py
"""

import sys
import sympy as sp
import numpy as np
import torch
from torch import nn
from sklearn.model_selection import train_test_split

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QFormLayout,
    QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPushButton, QLabel, QMessageBox
)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

x = sp.Symbol("x")


# ---- your backend, unchanged ------------------------------------------------
def tokenaztion(Token_func):
    Token = sp.sympify(Token_func)
    return sp.lambdify(x, Token, "numpy")


def make_data(func, start=-20, end=20, step=100):
    X = np.linspace(start, end, step)
    Y = func(X)
    return X, Y


class model(nn.Module):
    def __init__(self, Hidden_layer=64, Output=1):
        super().__init__()
        self.layer1 = nn.Linear(1, Hidden_layer)
        self.layer2 = nn.Linear(Hidden_layer, Hidden_layer)
        self.layer3 = nn.Linear(Hidden_layer, Output)
        self.non_linear = nn.Tanh()

    def forward(self, x: torch.tensor):
        return self.layer3(
            self.non_linear(
                self.layer2(
                    self.non_linear(
                        self.layer1(x)
                    )
                )
            )
        )
# ------------------------------------------------------------------------------


class TrainerThread(QThread):
    progress = Signal(int, float, object)  # epoch, loss, y_predict (numpy)
    done = Signal(str)
    failed = Signal(str)

    def __init__(self, net, x_tensor, X_train, y_train, optim_name, lr, epochs, update_every=20):
        super().__init__()
        self.net = net
        self.x_tensor = x_tensor
        self.X_train = X_train
        self.y_train = y_train
        self.optim_name = optim_name
        self.lr = lr
        self.epochs = epochs
        self.update_every = update_every
        self._stop = False

    def stop(self):
        self._stop = True

    def run(self):
        try:
            loss_func = nn.L1Loss()
            if self.optim_name == "Adam":
                optim = torch.optim.Adam(params=self.net.parameters(), lr=self.lr)
            elif self.optim_name == "SGD + Momentum":
                optim = torch.optim.SGD(params=self.net.parameters(), lr=self.lr, momentum=0.9)
            else:
                optim = torch.optim.SGD(params=self.net.parameters(), lr=self.lr)

            for epuch in range(self.epochs):
                if self._stop:
                    break
                self.net.train()
                y_predict = self.net(self.X_train)
                loss = loss_func(y_predict, self.y_train)
                optim.zero_grad()
                loss.backward()
                optim.step()

                if epuch % self.update_every == 0 or epuch == self.epochs - 1:
                    self.net.eval()
                    with torch.inference_mode():
                        full_pred = self.net(self.x_tensor).squeeze().numpy()
                    self.progress.emit(epuch, loss.item(), full_pred)

            self.done.emit("stopped" if self._stop else "done")
        except Exception as e:
            self.failed.emit(str(e))


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Function Approximator")
        self.resize(1100, 700)

        self.net = None
        self.trainer = None
        self.epochs_log, self.loss_log = [], []

        central = QWidget()
        self.setCentralWidget(central)
        layout = QHBoxLayout(central)

        # ---- controls ----
        controls = QWidget()
        controls.setFixedWidth(280)
        form = QFormLayout(controls)

        self.fn_edit = QLineEdit("exp(-x**2+sin(x))*cos(1/x)")
        form.addRow("f(x) =", self.fn_edit)

        self.xmin = QDoubleSpinBox(); self.xmin.setRange(-1000, 1000); self.xmin.setValue(-20)
        self.xmax = QDoubleSpinBox(); self.xmax.setRange(-1000, 1000); self.xmax.setValue(20)
        row = QHBoxLayout(); row.addWidget(self.xmin); row.addWidget(self.xmax)
        form.addRow("x range", row)

        self.npoints = QSpinBox(); self.npoints.setRange(20, 1000); self.npoints.setValue(100)
        form.addRow("Points", self.npoints)

        self.hidden = QSpinBox(); self.hidden.setRange(2, 256); self.hidden.setValue(64)
        form.addRow("Hidden units", self.hidden)

        self.lr = QComboBox(); self.lr.addItems(["0.001", "0.005", "0.01", "0.05", "0.1"])
        self.lr.setCurrentText("0.01")
        form.addRow("Learning rate", self.lr)

        self.optim_box = QComboBox(); self.optim_box.addItems(["Adam", "SGD", "SGD + Momentum"])
        form.addRow("Optimizer", self.optim_box)

        self.epochs = QSpinBox(); self.epochs.setRange(100, 50000); self.epochs.setSingleStep(100)
        self.epochs.setValue(5000)
        form.addRow("Epochs", self.epochs)

        self.epoch_label = QLabel("Epoch: 0 / 0")
        self.loss_label = QLabel("Loss: —")
        form.addRow(self.epoch_label)
        form.addRow(self.loss_label)

        self.train_btn = QPushButton("Train")
        self.stop_btn = QPushButton("Stop"); self.stop_btn.setEnabled(False)
        self.reset_btn = QPushButton("Reset")
        form.addRow(self.train_btn)
        form.addRow(self.stop_btn)
        form.addRow(self.reset_btn)

        self.train_btn.clicked.connect(self.on_train)
        self.stop_btn.clicked.connect(self.on_stop)
        self.reset_btn.clicked.connect(self.on_reset)

        layout.addWidget(controls)

        # ---- plot ----
        self.fig = Figure(figsize=(6, 6))
        self.ax1 = self.fig.add_subplot(211)
        self.ax2 = self.fig.add_subplot(212)
        self.canvas = FigureCanvas(self.fig)
        layout.addWidget(self.canvas, 1)

        self.line_true, = self.ax1.plot([], [], label="True Function")
        self.line_pred, = self.ax1.plot([], [], label="Neural Network")
        self.ax1.legend(); self.ax1.grid()

        self.line_loss, = self.ax2.plot([], [], color="orange")
        self.ax2.grid()
        self.ax2.set_xlabel("epoch")
        self.ax2.set_ylabel("loss")

        self.on_reset()

    def build_dataset(self):
        try:
            f = tokenaztion(self.fn_edit.text().strip())
            X, Y = make_data(f, self.xmin.value(), self.xmax.value(), self.npoints.value())
        except Exception as e:
            QMessageBox.warning(self, "Function error", str(e))
            return False

        x_tensor = torch.from_numpy(X).float().unsqueeze(1)
        y_tensor = torch.from_numpy(Y).float().unsqueeze(1)

        X_train, X_test, y_train, y_test = train_test_split(x_tensor, y_tensor, test_size=0.3)
        X_train = X_train.unsqueeze(1)
        y_train = y_train.unsqueeze(1)

        self.X = X
        self.Y = Y
        self.x_tensor = x_tensor
        self.X_train = X_train
        self.y_train = y_train

        self.line_true.set_data(X, Y)
        self.ax1.relim()
        self.ax1.autoscale_view()
        return True

    def on_reset(self):
        if self.trainer is not None and self.trainer.isRunning():
            return
        self.net = model(Hidden_layer=self.hidden.value())
        self.epochs_log, self.loss_log = [], []
        self.line_loss.set_data([], [])
        if self.build_dataset():
            self.net.eval()
            with torch.inference_mode():
                pred = self.net(self.x_tensor).squeeze().numpy()
            self.line_pred.set_data(self.X, pred)
            self.ax1.relim(); self.ax1.autoscale_view()
        self.epoch_label.setText(f"Epoch: 0 / {self.epochs.value()}")
        self.loss_label.setText("Loss: —")
        self.canvas.draw_idle()

    def on_train(self):
        if self.trainer is not None and self.trainer.isRunning():
            return
        if not self.build_dataset():
            return
        self.train_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.reset_btn.setEnabled(False)

        self.trainer = TrainerThread(
            self.net, self.x_tensor, self.X_train, self.y_train,
            self.optim_box.currentText(), float(self.lr.currentText()), self.epochs.value()
        )
        self.trainer.progress.connect(self.on_progress)
        self.trainer.done.connect(self.on_done)
        self.trainer.failed.connect(self.on_failed)
        self.trainer.start()

    def on_stop(self):
        if self.trainer is not None:
            self.trainer.stop()

    def on_progress(self, epoch, loss, y_pred):
        self.epoch_label.setText(f"Epoch: {epoch} / {self.epochs.value()}")
        self.loss_label.setText(f"Loss: {loss:.6f}")
        self.epochs_log.append(epoch)
        self.loss_log.append(loss)
        self.line_pred.set_data(self.X, y_pred)
        self.ax1.relim(); self.ax1.autoscale_view()
        self.line_loss.set_data(self.epochs_log, self.loss_log)
        self.ax2.relim(); self.ax2.autoscale_view()
        self.canvas.draw_idle()

    def on_done(self, status):
        self.train_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.reset_btn.setEnabled(True)

    def on_failed(self, msg):
        self.train_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.reset_btn.setEnabled(True)
        QMessageBox.critical(self, "Training error", msg)


def main():
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()