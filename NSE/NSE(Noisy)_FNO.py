import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as nnF
import time


path_abs = r"C:\Users\chenc\CodeProject\Discrete CGKN\NSE"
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

# Simulation Settings: Lt=1000, Lx=1, Ly=1, dt=0.001, dx=1/256, dy=1/256
Lt = 1000.
Lx = 1.
Ly = 1.

# Data Resolution: dt=0.01, dx=1/64, dy=1/64
u = np.load(path_abs + "/Data/NSE_Data(Noisy).npy")
t = np.arange(0, Lt, 0.01)
x = np.arange(0, Lx, 1/64)
y = np.arange(0, Ly, 1/64)
gridx, gridy = np.meshgrid(x, y, indexing="ij")


# Train / Test
Ntrain = 80000
Ntest = 20000
train_u_original = torch.from_numpy(u[:Ntrain]).to(torch.float32)
train_t = torch.from_numpy(t[:Ntrain]).to(torch.float32)
test_u_original = torch.from_numpy(u[-Ntest:]).to(torch.float32)
test_t = torch.from_numpy(t[-Ntest:]).to(torch.float32)

# Normalization
class Normalizer:
    def __init__(self, x, eps=1e-9):
        # x is in the shape tensor (N, x, y)
        self.mean = torch.mean(x, dim=0)
        self.std = torch.std(x, dim=0)
        self.eps = eps

    def encode(self, x):
        return (x - self.mean.to(x.device)) / (self.std.to(x.device) + self.eps)

    def decode(self, x):
        return x*(self.std.to(x.device) + self.eps) + self.mean.to(x.device)

normalizer = Normalizer(train_u_original)
train_u = normalizer.encode(train_u_original)
test_u = normalizer.encode(test_u_original)


################################################################
################# FNO: Unit Solution Operator  #################
################################################################

class SpectralConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, modes1, modes2):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2

        self.scale = (1 / (in_channels * out_channels))
        self.weights1 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes1, self.modes2, dtype=torch.cfloat))
        self.weights2 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes1, self.modes2, dtype=torch.cfloat))

    # Complex multiplication
    def compl_mul2d(self, input, weights):
        # (batch, in_channel, x,y ), (in_channel, out_channel, x,y) -> (batch, out_channel, x,y)
        return torch.einsum("bixy,ioxy->boxy", input, weights)

    def forward(self, x):
        batchsize = x.shape[0]
        x_ft = torch.fft.rfft2(x)

        out_ft = torch.zeros(batchsize, self.out_channels,  x.size(-2), x.size(-1)//2 + 1, dtype=torch.cfloat, device=x.device)
        out_ft[:, :, :self.modes1, :self.modes2] = \
            self.compl_mul2d(x_ft[:, :, :self.modes1, :self.modes2], self.weights1)
        out_ft[:, :, -self.modes1:, :self.modes2] = \
            self.compl_mul2d(x_ft[:, :, -self.modes1:, :self.modes2], self.weights2)

        x = torch.fft.irfft2(out_ft, s=(x.size(-2), x.size(-1)))
        return x
class SolNet(nn.Module):
    def __init__(self, modes1, modes2,  width):
        super().__init__()

        self.modes1 = modes1
        self.modes2 = modes2
        self.width = width
        self.padding = 9
        self.fc0 = nn.Linear(3, self.width)

        self.conv0 = SpectralConv2d(self.width, self.width, self.modes1, self.modes2)
        self.conv1 = SpectralConv2d(self.width, self.width, self.modes1, self.modes2)
        self.conv2 = SpectralConv2d(self.width, self.width, self.modes1, self.modes2)
        self.conv3 = SpectralConv2d(self.width, self.width, self.modes1, self.modes2)
        self.w0 = nn.Conv2d(self.width, self.width, 1)
        self.w1 = nn.Conv2d(self.width, self.width, 1)
        self.w2 = nn.Conv2d(self.width, self.width, 1)
        self.w3 = nn.Conv2d(self.width, self.width, 1)

        self.fc1 = nn.Linear(self.width, 128)
        self.fc2 = nn.Linear(128, 1)

    def forward(self, x):
        # x shape (N, X, Y)
        x = x.reshape(x.shape[0], x.shape[1], x.shape[2], 1) # (N, X, Y) --> (N, X, Y, 1)
        grid = self.get_grid(x.shape, x.device)
        x = torch.cat((x, grid), dim=-1)
        x = self.fc0(x)
        x = x.permute(0, 3, 1, 2)
        x = nnF.pad(x, [0,self.padding, 0,self.padding])

        x1 = self.conv0(x)
        x2 = self.w0(x)
        x = x1 + x2
        x = nnF.gelu(x)

        x1 = self.conv1(x)
        x2 = self.w1(x)
        x = x1 + x2
        x = nnF.gelu(x)

        x1 = self.conv2(x)
        x2 = self.w2(x)
        x = x1 + x2
        x = nnF.gelu(x)

        x1 = self.conv3(x)
        x2 = self.w3(x)
        x = x1 + x2

        x = x[..., :-self.padding, :-self.padding]
        x = x.permute(0, 2, 3, 1)
        x = self.fc1(x)
        x = nnF.gelu(x)
        x = self.fc2(x)
        return x.reshape(x.shape[0], x.shape[1], x.shape[2]) # (N, X, Y, 1) --> (N, X, Y)

    def get_grid(self, shape, device):
        batchsize, size_x, size_y = shape[0], shape[1], shape[2]
        gridx = torch.tensor(np.linspace(0, 1, size_x), dtype=torch.float)
        gridx = gridx.reshape(1, size_x, 1, 1).repeat([batchsize, 1, size_y, 1])
        gridy = torch.tensor(np.linspace(0, 1, size_y), dtype=torch.float)
        gridy = gridy.reshape(1, 1, size_y, 1).repeat([batchsize, size_x, 1, 1])
        return torch.cat((gridx, gridy), dim=-1).to(device)

##############################################
################# Train FNO  #################
##############################################

epochs = 2000
batch_size = 1000
train_tensor = torch.utils.data.TensorDataset(train_u[:-1], train_u[1:])
train_loader = torch.utils.data.DataLoader(train_tensor, shuffle=True, batch_size=batch_size)
train_num_batches = len(train_loader)
Niters = epochs * train_num_batches
train_loss_forecast_history = []

solnet = SolNet(8, 8, 20).to(device)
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

# torch.save(solnet, path_abs + r"/Models/Model_FNO/NSE(Noisy)_FNO_modes8_width20.pt")
# np.save(path_abs + r"/Models/Model_FNO/NSE(Noisy)_FNO_modes8_width20_train_loss_forecast_history.npy", train_loss_forecast_history)

solnet = torch.load(path_abs + r"/Models/Model_FNO/NSE(Noisy)_FNO_modes8_width20.pt")

# One-step Prediction
test_batch_size = 1000
test_tensor = torch.utils.data.TensorDataset(test_u)
test_loader = torch.utils.data.DataLoader(test_tensor, shuffle=False, batch_size=test_batch_size)
test_u_pred = torch.zeros_like(test_u)
si = 0
for u in test_loader:
    test_u_batch = u[0].to(device)
    with torch.no_grad():
        test_u_pred[si:si+test_batch_size] = solnet(test_u_batch)
    si += test_batch_size
print(nnF.mse_loss(test_u[1:], test_u_pred[:-1]).item())
test_u_original_pred = normalizer.decode(test_u_pred)
print(nnF.mse_loss(test_u_original[1:], test_u_original_pred[:-1]).item())


# Multi-step Prediction
test_short_steps = 10
mask = torch.ones(Ntest, dtype=torch.bool)
mask[::test_short_steps] = False
test_u_initial = test_u[::test_short_steps]
test_batch_size = 100
test_tensor = torch.utils.data.TensorDataset(test_u_initial)
test_loader = torch.utils.data.DataLoader(test_tensor, shuffle=False, batch_size=test_batch_size)
test_u_shortPred = torch.zeros(test_short_steps*test_u_initial.shape[0], 64, 64)
si = 0
for u in test_loader:
    test_u_initial_batch = u[0].to(device)
    test_u_shortPred_batch = torch.zeros(test_short_steps, *test_u_initial_batch.shape).to(device)
    test_u_shortPred_batch[0] = test_u_initial_batch
    with torch.no_grad():
        for n in range(test_short_steps-1):
            test_u_shortPred_batch[n+1] = solnet(test_u_shortPred_batch[n])
    test_u_shortPred_batch = test_u_shortPred_batch.permute(1, 0, 2, 3).reshape(-1, 64, 64)
    test_u_shortPred[si:si+test_u_shortPred_batch.shape[0]] = test_u_shortPred_batch
    si = si+test_u_shortPred_batch.shape[0]
test_u_shortPred = test_u_shortPred[:Ntest]
print(nnF.mse_loss(test_u[mask], test_u_shortPred[mask]).item())
test_u_original_shortPred = normalizer.decode(test_u_shortPred)
print(nnF.mse_loss(test_u_original[mask], test_u_original_shortPred[mask]).item())



# Multi-step Prediction (Data start from 950)
si = 15000
steps = 11
u_shortPred = torch.zeros(steps, 1, 64, 64).to(device)
u_shortPred[0] = test_u[[si]].to(device)
with torch.no_grad():
    for n in range(steps-1):
        u_shortPred[n+1] = solnet(u_shortPred[n])
u_original_shortPred = normalizer.decode(u_shortPred.squeeze(1).cpu())
# np.save(path_abs + r"/Data/NSE(Noisy)_FNO_950initial_10steps.npy", u_original_shortPred)

