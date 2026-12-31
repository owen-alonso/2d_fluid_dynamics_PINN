import torch
import matplotlib.pyplot as plt
import numpy as np
from model_loader import LoadModel

try:
    model = LoadModel()
except:
    print('No Trained Model')

N = 100

x = torch.linspace(0, 1, N)
y = torch.linspace(0, 1, N)

Y, X = torch.meshgrid(y, x, indexing="ij")

t = 0.5

T = torch.full_like(X, t)

inputs = torch.stack(
    [X.flatten(), Y.flatten(), T.flatten()],
    dim=1
)

device = next(model.parameters()).device
inputs = inputs.to(device)

model.eval()

for param in model.parameters():
    param.requires_grad_(False)

inputs.requires_grad_(True)

_, predictions = model(inputs)


u = predictions[:, 0]
v = predictions[:, 1]
p = predictions[:, 2]

u = u.reshape(N, N).detach().cpu().numpy()
v = v.reshape(N, N).detach().cpu().numpy()
p = p.reshape(N, N).detach().cpu().numpy()

speed = np.sqrt(u**2 + v**2)

fig, ax = plt.subplots(1, 3, figsize=(15, 5))

# Velocity magnitude
c1 = ax[0].contourf(X.numpy(), Y.numpy(), speed, levels=50)
fig.colorbar(c1, ax=ax[0])
ax[0].set_title("Velocity Magnitude")

# Velocity vectors
ax[1].quiver(
    X.numpy()[::4, ::4],
    Y.numpy()[::4, ::4],
    u[::4, ::4],
    v[::4, ::4]
)
ax[1].set_title("Velocity Field")

# Pressure
c2 = ax[2].contourf(X.numpy(), Y.numpy(), p, levels=50)
fig.colorbar(c2, ax=ax[2])
ax[2].set_title("Pressure")

for a in ax:
    a.set_xlabel("x")
    a.set_ylabel("y")
    a.set_aspect("equal")

plt.tight_layout()
plt.show()
