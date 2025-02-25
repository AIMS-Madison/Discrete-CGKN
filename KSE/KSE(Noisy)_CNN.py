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
device = "cuda:0"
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
################# CNN: Unit Solution Operator  #################
################################################################

class SolNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.seq = nn.Sequential(nn.Conv1d(1, 32, 3, 1, 1), nn.SiLU(),
                                 nn.Conv1d(32, 32, 5, 1, 2), nn.SiLU(),
                                 nn.Conv1d(32, 64, 5, 1, 2), nn.SiLU(),
                                 nn.Conv1d(64, 64, 5, 1, 2), nn.SiLU(),
                                 nn.Conv1d(64, 64, 5, 1, 2), nn.SiLU(),
                                 nn.Conv1d(64, 64, 5, 1, 2), nn.SiLU(),
                                 nn.Conv1d(64, 32, 5, 1, 2), nn.SiLU(),
                                 nn.Conv1d(32, 32, 5, 1, 2), nn.SiLU(),
                                 nn.Conv1d(32, 1, 3, 1, 1))
    def forward(self, x):
        x = x.unsqueeze(1)
        out = self.seq(x)
        out = out.squeeze(1)
        return out


##############################################
################# Train CNN  #################
##############################################

epochs = 2000
batch_size = 200
train_tensor = torch.utils.data.TensorDataset(train_u[:-1], train_u[1:])
train_loader = torch.utils.data.DataLoader(train_tensor, shuffle=True, batch_size=batch_size)
train_num_batches = len(train_loader)
Niters = epochs * train_num_batches
train_loss_forecast_history = []

solnet = SolNet().to(device)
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

torch.save(solnet, path_abs + r"/Models/Model_CNN/KSE_CNN.pt")
np.save(path_abs + r"/Models/Model_CNN/KSE_CNN_train_loss_forecast_history.npy", train_loss_forecast_history)

# solnet = torch.load(path_abs + r"/Models/Model_CNN/KSE_CNN.pt").to(device)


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
# np.save(path_abs + r"/Data/KSE(Noisy)_CNN_4000initial_20steps", test_u_shortPred[:20])

