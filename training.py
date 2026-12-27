import torch
from model import Model
import torch.optim as optim
import argparse
from model_loader import *

parser = argparse.ArgumentParser()
parser.add_argument('-steps', type=int, required=False, default="Did not give iterations", help='Please provide a number of iteration for the training loop')
args = parser.parse_args()
steps = int(args.steps)

batch_size = 512

try:
    model = LoadModel()
except:
    model = Model()

optimizer = optim.AdamW(model.net.parameters(), lr=1e-3)

model.train()

try:
    for i in range(steps):
        batch = torch.rand(batch_size, 3)
        batch.requires_grad_(True)

        optimizer.zero_grad()

        loss, _ = model(batch)

        loss.backward()

        optimizer.step()

        if i % 100 == 0:
            print(f'Step: {i} | Loss: {loss.item():.6f}')

    SaveModel(model)

except KeyboardInterrupt:
    SaveModel(model)