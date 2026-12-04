import os
import numpy as np
from skimage.color import rgb2lab
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from cifar10_loader import load_cifar10


class ColorizerCNN(nn.Module):
    """Predicts normalized (a, b) channels in [-1, 1] from normalized L in [-1, 1]."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),

            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(256, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(128, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 2, kernel_size=3, stride=1, padding=1),
            nn.Tanh(),
        )

    def forward(self, l_channel: torch.Tensor) -> torch.Tensor:
        return self.net(l_channel)


def to_lab_tensors(rgb_uint8: np.ndarray):
    rgb_norm = rgb_uint8.astype(np.float32) / 255.0
    lab = rgb2lab(rgb_norm).astype(np.float32)

    L = lab[:, :, :, 0:1] / 50.0 - 1.0
    ab = np.clip(lab[:, :, :, 1:3] / 128.0, -1.0, 1.0)

    L_t = torch.from_numpy(np.transpose(L, (0, 3, 1, 2)))
    ab_t = torch.from_numpy(np.transpose(ab, (0, 3, 1, 2)))
    return L_t, ab_t


def train_and_export(
    epochs: int = 15,
    batch_size: int = 128,
    onnx_out: str = "models/colorizer.onnx",
):
    os.makedirs(os.path.dirname(onnx_out), exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    x_train, _, _, _ = load_cifar10()
    L_t, ab_t = to_lab_tensors(x_train)
    loader = DataLoader(TensorDataset(L_t, ab_t), batch_size=batch_size, shuffle=True)

    model = ColorizerCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.SmoothL1Loss()

    model.train()
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        for batch_L, batch_ab in loader:
            batch_L, batch_ab = batch_L.to(device), batch_ab.to(device)
            optimizer.zero_grad()
            pred = model(batch_L)
            loss = criterion(pred, batch_ab)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * batch_L.size(0)

        print(f"Epoch {epoch:02d}/{epochs:02d} — Loss: {total_loss / len(loader.dataset):.4f}")

    model.eval().cpu()
    dummy_input = torch.randn(1, 1, 64, 64, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy_input,
        onnx_out,
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["input_L"],
        output_names=["output_ab"],
        dynamic_axes={
            "input_L": {2: "height", 3: "width"},
            "output_ab": {2: "height", 3: "width"},
        },
    )
    print(f"Exported ONNX model to {onnx_out}")


if __name__ == "__main__":
    train_and_export()
