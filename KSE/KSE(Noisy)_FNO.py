import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as nnF
import gc
import time

path_abs = r"C:\Users\chenc\CodeProject\Discrete CGKN\KSE"
device = "cuda:1"
torch.manual_seed(0)
np.random.seed(0)

mpl.use("Qt5Agg")
plt.rc("text", usetex=True)
plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["text.latex.preamble"] = r"\usepackage{amsmath}"


###############################################
################# Data Import #################
###############################################

# Simulation Settings: Lt=5000, Lx=22, dt=0.025, dx=22/2048
Lt = 5000
Lx = 22

# Data Resolution: dt=0.25, dx=22/2048
u = np.load(path_abs + "/Data/KSE_Data.npy")
t = np.arange(0, Lt, 0.25)
gridx = np.arange(0, Lx, 22/2048)

# Sub-Sampling: dt=1, dx=22/128
u = u[::4, ::16]
u = u + 0.2*np.random.randn(*u.shape)
t = t[::4]
gridx = gridx[::16]


# Train / Test
Ntrain = 4000
Ntest = 1000
train_u = torch.from_numpy(u[:Ntrain]).to(torch.float32)
train_t = torch.from_numpy(t[:Ntrain]).to(torch.float32)
test_u = torch.from_numpy(u[-Ntest:]).to(torch.float32)
test_t = torch.from_numpy(t[-Ntest:]).to(torch.float32)


################################################################
################# FNO: Unit Solution Operator  #################
################################################################

class SpectralConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, modes1):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1

        self.scale = (1 / (in_channels*out_channels))
        self.weights1 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes1, dtype=torch.cfloat))

    # Complex multiplication
    def compl_mul1d(self, input, weights):
        # (batch, in_channel, x ), (in_channel, out_channel, x) -> (batch, out_channel, x)
        return torch.einsum("bix,iox->box", input, weights)

    def forward(self, x):
        batchsize = x.shape[0]
        x_ft = torch.fft.rfft(x)
        out_ft = torch.zeros(batchsize, self.out_channels, x.size(-1)//2 + 1,  device=x.device, dtype=torch.cfloat)
        out_ft[:, :, :self.modes1] = self.compl_mul1d(x_ft[:, :, :self.modes1], self.weights1)
        x = torch.fft.irfft(out_ft, n=x.size(-1))
        return x
class MLP(nn.Module):
    def __init__(self, in_channels, out_channels, mid_channels):
        super().__init__()
        self.mlp1 = nn.Conv1d(in_channels, mid_channels, 1)
        self.mlp2 = nn.Conv1d(mid_channels, out_channels, 1)

    def forward(self, x):
        x = self.mlp1(x)
        x = nnF.gelu(x)
        x = self.mlp2(x)
        return x
class SolNet(nn.Module):
    def __init__(self, modes, width):
        super().__init__()

        self.modes1 = modes
        self.width = width
        self.padding = 8

        self.p = nn.Linear(2, self.width)
        self.conv0 = SpectralConv1d(self.width, self.width, self.modes1)
        self.conv1 = SpectralConv1d(self.width, self.width, self.modes1)
        self.conv2 = SpectralConv1d(self.width, self.width, self.modes1)
        self.conv3 = SpectralConv1d(self.width, self.width, self.modes1)
        self.mlp0 = MLP(self.width, self.width, self.width)
        self.mlp1 = MLP(self.width, self.width, self.width)
        self.mlp2 = MLP(self.width, self.width, self.width)
        self.mlp3 = MLP(self.width, self.width, self.width)
        self.w0 = nn.Conv1d(self.width, self.width, 1)
        self.w1 = nn.Conv1d(self.width, self.width, 1)
        self.w2 = nn.Conv1d(self.width, self.width, 1)
        self.w3 = nn.Conv1d(self.width, self.width, 1)
        self.q = MLP(self.width, 1, self.width*2)

    def forward(self, x):
        x = x.reshape(x.shape[0], x.shape[1], 1) # (N, X) --> (N, X, 1)
        grid = self.get_grid(x.shape, x.device)
        x = torch.cat((x, grid), dim=-1)
        x = self.p(x)
        x = x.permute(0, 2, 1)
        x = nnF.pad(x, [0,self.padding])

        x1 = self.conv0(x)
        x1 = self.mlp0(x1)
        x2 = self.w0(x)
        x = x1 + x2
        x = nnF.gelu(x)

        x1 = self.conv1(x)
        x1 = self.mlp1(x1)
        x2 = self.w1(x)
        x = x1 + x2
        x = nnF.gelu(x)

        x1 = self.conv2(x)
        x1 = self.mlp2(x1)
        x2 = self.w2(x)
        x = x1 + x2
        x = nnF.gelu(x)

        x1 = self.conv3(x)
        x1 = self.mlp3(x1)
        x2 = self.w3(x)
        x = x1 + x2

        x = x[..., :-self.padding]
        x = self.q(x)

        x = x.permute(0, 2, 1)
        x = x.reshape(x.shape[0], x.shape[1])
        return x

    def get_grid(self, shape, device):
        batchsize, size_x = shape[0], shape[1]
        gridx = torch.tensor(np.linspace(0, 127.8750, size_x), dtype=torch.float)
        gridx = gridx.reshape(1, size_x, 1).repeat([batchsize, 1, 1])
        return gridx.to(device)


##############################################
################# Train FNO  #################
##############################################

epochs = 2000
batch_size = 200
train_tensor = torch.utils.data.TensorDataset(train_u[:-1], train_u[1:])
train_loader = torch.utils.data.DataLoader(train_tensor, shuffle=True, batch_size=batch_size)
train_num_batches = len(train_loader)
Niters = epochs * train_num_batches
train_loss_forecast_history = []

solnet = SolNet(6, 35).to(device)
optimizer = torch.optim.Adam(solnet.parameters(), lr=1e-3)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=Niters)
for ep in range(1, epochs+1):
    start_time = time.time()

    train_loss_forecast = 0.
    for u, u_next in train_loader:
        u, u_next = u.to(device), u_next.to(device)
        u_pred = solnet(u)
        loss_forecast = nnF.mse_loss(u_next, u_pred)
        # print(torch.cuda.memory_allocated(device=device) / 1024**2)
        loss_forecast.backward()
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

        train_loss_forecast += loss_forecast.item()
    train_loss_forecast /= train_num_batches
    train_loss_forecast_history.append(train_loss_forecast)

    end_time = time.time()
    print("ep", ep,
          " time:", round(end_time - start_time, 4),
          " loss fore:", round(train_loss_forecast, 4))

# torch.save(solnet, path_abs + r"/Models/Model_FNO/KSE_FNO_modes6_width35.pt")
# np.save(path_abs + r"/Models/Model_FNO/KSE_FNO_modes6_width35_train_loss_forecast_history.npy", train_loss_forecast_history)

solnet = torch.load(path_abs + r"/Models/Model_FNO/KSE_FNO_modes6_width35.pt")

# One-step State Prediction
with torch.no_grad():
    test_u_pred = solnet(test_u.to(device)).to("cpu")
nnF.mse_loss(test_u[1:], test_u_pred[:-1]).item()


# Multi-step State Prediction
test_short_steps = 20
test_u_initial = test_u[::test_short_steps].to(device)
test_u_shortPred = torch.zeros(test_short_steps, *test_u_initial.shape).to(device)
test_u_shortPred[0] = test_u_initial
with torch.no_grad():
    for n in range(test_short_steps-1):
        test_u_shortPred[n+1] = solnet(test_u_shortPred[n])
test_u_shortPred = test_u_shortPred.permute(1, 0, 2).reshape(-1, 128)[:Ntest].cpu()
mask = torch.ones(Ntest, dtype=torch.bool)
mask[::test_short_steps] = False
nnF.mse_loss(test_u[mask], test_u_shortPred[mask])
# np.save(path_abs + r"/Data/KSE(Noisy)_FNO_4000initial_20steps", test_u_shortPred[:20])



