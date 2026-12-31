import torch
from model import Model
import torch.optim as optim
import argparse
from model_loader import *

parser = argparse.ArgumentParser()
parser.add_argument('-steps', type=int, required=False, default="Did not give iterations", help='Please provide a number of iteration for the training loop')
parser.add_argument('-lr', type=int, required=False, default=3, help='Please provide a learning rate')
args = parser.parse_args()
steps = int(args.steps)
learning_rate = 10 ** -int(args.lr)

batch_size = 1024

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

try:
    model = LoadModel()
except:
    model = Model()

model = model.to(device)

optimizer = optim.AdamW(model.net.parameters(), lr=learning_rate)


print(f'Device: {device}')
print(f'Learning rate: {learning_rate}')

model.train()

try:
    for i in range(steps):
        batch = torch.rand(batch_size, 3, device=device)
        batch.requires_grad_(True)

        optimizer.zero_grad()

        loss, _ = model(batch, device=device)

        loss.backward()

        optimizer.step()

        if i % 100 == 0:
            print(f'Step: {i} | Loss: {loss.item():.6f}')

    SaveModel(model)

except KeyboardInterrupt:
    SaveModel(model)