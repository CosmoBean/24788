import argparse
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from HW2_utils import load_yaml


class AirFoilDataset(Dataset):
    def __init__(self, data_path: str):
        data = np.load(data_path)
        self.x = torch.tensor(data[:, :5], dtype=torch.float32)
        self.y = torch.tensor(data[:, 5:6], dtype=torch.float32)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


class Model(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, num_hidden_layers: int):
        super().__init__()
        self.nonlinearity = nn.GELU()
        layers = []
        if num_hidden_layers == 0:
            layers.append(nn.Linear(input_dim, output_dim))
        else:
            layers.append(nn.Linear(input_dim, hidden_dim))
            for _ in range(num_hidden_layers - 1):
                layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.Linear(hidden_dim, output_dim))
        self.layers = nn.ModuleList(layers)

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = self.nonlinearity(x)
        return x


def evaluate(model: nn.Module, dataloader: DataLoader, device: str):
    loss_fn = nn.MSELoss(reduction='sum')
    model.eval().to(device)
    total_loss = 0.0
    n_samples = len(dataloader.dataset)
    with torch.inference_mode():
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            y_pred = model(x)
            total_loss += loss_fn(y_pred, y).item()
    return total_loss / n_samples


def main():
    parser = argparse.ArgumentParser(description='Evaluate model loss on a dataset (test/val).')
    parser.add_argument('--data', default='data/val.npy', help='Path to .npy dataset')
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--device', default=None, help='cpu/cuda/mps; default auto')
    args = parser.parse_args()

    if args.device:
        device = args.device
    elif torch.cuda.is_available():
        device = 'cuda'
    elif torch.backends.mps.is_available():
        device = 'mps'
    else:
        device = 'cpu'

    config = load_yaml('model_config.yaml')
    state_dict = torch.load('state_dict.pth', map_location='cpu')

    model = Model(**config)
    model.load_state_dict(state_dict)

    dataset = AirFoilDataset(args.data)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    loss = evaluate(model, dataloader, device)
    print(f'Loss on {args.data}: {loss:.6f}')


if __name__ == '__main__':
    main()
