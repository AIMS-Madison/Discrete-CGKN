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

# Sub-Sampling: dt=1, dx=22/256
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

# Observed / Unobserved
indices_u1 = np.arange(0, 128, 16) # 8 points
indices_u2 = np.arange(0, 128)[np.arange(0, 128)%16!=0] # 120 points


########################################################
##################### Interpolation ####################
########################################################

data_8 = test_u[:, indices_u1].unsqueeze(1)
data_113 = nnF.interpolate(data_8, size=113, mode='linear', align_corners=True).squeeze(1)
test_u_interp = torch.cat([data_113, data_113[:, [-1]].repeat([1, 15])], dim=-1)
nnF.mse_loss(test_u, test_u_interp).item()

# np.save(path_abs + "/Data/KSE(Noisy)_Interp.npy", test_u_interp)

