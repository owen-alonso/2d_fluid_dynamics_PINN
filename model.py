import torch
import torch.nn as nn
import torch.autograd as autograd
import torch.optim as optim

def grad(output, input):
    return autograd.grad(
        outputs=[output],
        inputs=[input],
        grad_outputs=torch.ones_like(output),
        create_graph=True
    )[0]

class Model(nn.Module):
    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(3, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 3),
        )

        self.reynolds = 100.0

    def forward(self, input):
        output = self.net(input)

        batch_size = input.size(0)

        u = output[:, 0:1]
        v = output[:, 1:2]
        p = output[:, 2:3]

        u_grad = grad(u, input)
        v_grad = grad(v, input)

        u_t = u_grad[:, 2:3]
        u_x = u_grad[:, 0:1]
        u_y = u_grad[:, 1:2]
        u_xx = grad(u_x, input)[:, 0:1]
        u_yy = grad(u_y, input)[:, 1:2]

        v_t = v_grad[:, 2:3]
        v_x = v_grad[:, 0:1]
        v_y = v_grad[:, 1:2]
        v_xx = grad(v_x, input)[:, 0:1]
        v_yy = grad(v_y, input)[:, 1:2]

        p_grad = grad(p, input)
        p_x = p_grad[:, 0:1]
        p_y = p_grad[:, 1:2]

        r_x = u_t + u * u_x + v * u_y + p_x - (1/self.reynolds) * (u_xx + u_yy)
        r_y = v_t + u * v_x + v * v_y + p_y - (1/self.reynolds) * (v_xx + v_yy)
        r_c = u_x + v_y

        #Boundry Condition

        bc_input1 = torch.concat([torch.rand(batch_size).unsqueeze(1), torch.zeros(batch_size).unsqueeze(1), torch.rand(batch_size).unsqueeze(1)], 1)
        bc_input2 = torch.concat([torch.ones(batch_size).unsqueeze(1), torch.rand(batch_size).unsqueeze(1), torch.rand(batch_size).unsqueeze(1)], 1)
        bc_input3 = torch.concat([torch.zeros(batch_size).unsqueeze(1), torch.rand(batch_size).unsqueeze(1), torch.rand(batch_size).unsqueeze(1)], 1)

        bc_input = torch.concat([bc_input1, bc_input2, bc_input3], 0)

        bc_out = self.net(bc_input)

        u_bc = bc_out[:, 0:1]
        v_bc = bc_out[:, 1:2]

        r_walls = u_bc ** 2 + v_bc ** 2

        #top wall

        top_input = torch.concat([torch.rand(batch_size).unsqueeze(1), torch.ones(batch_size).unsqueeze(1), torch.rand(batch_size).unsqueeze(1)], 1)

        top_out = self.net(top_input)

        u_top = top_out[:, 0:1]
        v_top = top_out[:, 1:2]

        r_top = (u_top - 1) ** 2 + v_top ** 2


        #Initial Condition Loss

        ic_input = torch.concat([torch.rand(batch_size).unsqueeze(1), torch.rand(batch_size).unsqueeze(1), torch.zeros(batch_size).unsqueeze(1)], 1)

        ic_out = self.net(ic_input)

        u_i = ic_out[:, 0:1]
        v_i = ic_out[:, 1:2]

        r_ic = u_i ** 2 + v_i ** 2

        L_x = (r_x ** 2).mean()
        L_y = (r_y ** 2).mean()
        L_c = (r_c ** 2).mean()
        L_bc = r_top.mean() + r_walls.mean()
        L_ic = r_ic.mean()

        total_loss = L_x + L_y + L_c + L_bc + L_ic

        return total_loss, output


batch_size = 512
T_max = 20


model = Model()

optimizer = torch.optim.AdamW(model.net.parameters(), lr=1e-3)

steps = int(input("Steps: "))

model.train()

for i in range(steps):
    batch = torch.rand(batch_size, 3)
    batch[:, 2] *= T_max
    batch.requires_grad_(True)

    optimizer.zero_grad()

    loss, _ = model(batch)

    loss.backward()

    optimizer.step()

    if i % 100 == 0:
        print(f'Loss: {loss.item():.6f}')
