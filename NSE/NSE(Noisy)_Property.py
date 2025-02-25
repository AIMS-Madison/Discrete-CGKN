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




# fig = plt.figure(figsize=(20, 15))
# axs = fig.subplots(10, 10)
# for n in range(100):
#     sns.heatmap(u[n*100], ax=axs.flatten()[n], cmap="icefire", cbar=False)
#     axs.flatten()[n].axis("off")
# fig.tight_layout()


# fig = plt.figure(figsize=(10, 5))
# ax = fig.subplots()
# for i in range(10):
#     for j in range(10):
#         sns.kdeplot(u[:, i*8, j*8], ax=ax)
# fig.tight_layout()



def acf(x, lags):
    i = np.arange(0, lags+1)
    v = np.array([1]+[np.corrcoef(x[:-i], x[i:])[0,1]  for i in range(1, lags+1)])
    return (i, v)


i, v = acf(u[:, 32, 32], lags=100)

plt.plot(i, v, linewidth=3)
plt.tick_params(labelsize=30)
plt.xticks(np.arange(0, 100, 10))



