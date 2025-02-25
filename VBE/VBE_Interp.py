import numpy as np
import scipy as sp
import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as nnF
import gc
import time

path_abs = r"C:\Users\chenc\CodeProject\Discrete CGKN\VBE"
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

# Simulation Settings: N=1100,  Lt=2, Lx=1, dt=0.001, dx=1/1024
Lt = 2.
Lx = 1.

# Data Resolution: dt=0.1, dx=1/64
u = sp.io.loadmat(path_abs + "/Data/VBE_Data.mat")["output"]
t = np.arange(0, Lt, 0.1)
gridx = np.arange(0, Lx, 1/64)

# Train / Test
Ntrain = 1000
Ntest = 100
train_u = torch.from_numpy(u[:Ntrain]).to(torch.float32)
test_u = torch.from_numpy(u[-Ntest:]).to(torch.float32)

# Observed / Unobserved
indices_u1 = np.arange(0, 64, 16) # 4 points
indices_u2 = np.arange(0, 64)[np.arange(0, 64)%16!=0] # 60 points


########################################################
##################### Interpolation ####################
########################################################

data_4 = test_u[:, :, indices_u1]
data_49 = nnF.interpolate(data_4, size=49, mode='linear', align_corners=True)
test_u_interp = torch.cat([ data_49,  data_49[:, :, [-1]].repeat([1, 1, 15])  ], dim=-1)
nnF.mse_loss(test_u, test_u_interp).item()

# np.save(path_abs + "/Data/VBE_Interp.npy", test_u_interp)
