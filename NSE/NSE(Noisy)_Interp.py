import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as nnF
import gc
import time

path_abs = r"C:\Users\chenc\CodeProject\Discrete CGKN\NSE"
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


# Observed / Unobserved
indices_x_u1 = np.arange(0, 64, 8) # 8
indices_y_u1 = np.arange(0, 64, 8) # 8
indices_x_u2 = np.arange(0, 64) # 64
indices_y_u2 = np.arange(0, 64) # 64
indices_gridx_u1, indices_gridy_u1 = np.meshgrid(indices_x_u1, indices_y_u1, indexing="ij")
indices_gridx_u2, indices_gridy_u2 = np.meshgrid(indices_x_u2, indices_y_u2, indexing="ij")

train_u1_original = train_u_original[:, indices_gridx_u1, indices_gridy_u1]
train_u2_original = train_u_original[:, indices_gridx_u2, indices_gridy_u2]
test_u1_original = test_u_original[:, indices_gridx_u1, indices_gridy_u1]
test_u2_original = test_u_original[:, indices_gridx_u2, indices_gridy_u2]


########################################################
##################### Interpolation ####################
########################################################

data_8x8 = test_u1_original.unsqueeze(1)
data_57x57 = nnF.interpolate(data_8x8, size=(57, 57), mode='bicubic', align_corners=True).squeeze(1)
test_u2_interp = torch.zeros_like(test_u2_original)
test_u2_interp[:, :57, :57] = data_57x57
test_u2_interp[:, 57:, :57] = data_57x57[:, -1:, :]
test_u2_interp[:, :57, 57:] = data_57x57[:, :, -1:]
test_u2_interp[:, 57:, 57:] = data_57x57[:, -1:, -1:]
nnF.mse_loss(test_u2_original, test_u2_interp).item()

# np.save(path_abs + "/Data/NSE(Noisy)_Interp.npy", test_u2_interp)

