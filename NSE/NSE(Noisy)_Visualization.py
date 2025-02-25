import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as nnF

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
u = np.load(path_abs + "/Data/NSE_Data.npy")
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
#################### State Forecast ####################
########################################################

test_u_CGKN_SF = np.load(path_abs + "/Data/NSE(Noisy)_CGKN_SF_950initial_10steps.npy")
test_u_DNN_SF = np.load(path_abs + "/Data/NSE(Noisy)_DNN_950initial_10steps.npy")
test_u_CNN_SF = np.load(path_abs + "/Data/NSE(Noisy)_CNN_950initial_10steps.npy")
test_u_FNO_SF = np.load(path_abs + "/Data/NSE(Noisy)_FNO_950initial_10steps.npy")
# test_u_CGKNwithoutDA_SF = np.load(path_abs + r"/Data/NSE(Noisy)_CGKNwithoutDA_SF_950initial_10steps.npy")


# SF Fig
si = 15000
steps = 2
t_lst = ["950.00", "950.02", "950.04", "950.06", "950.08", "950.10"]
fig = plt.figure(figsize=(18, 15))
axs = fig.subplots(5, 6)
for n in range(6):
    axs[0, n].set_title(r"$t="+t_lst[n]+"$", fontsize=30)
    sns.heatmap(test_u_original[si + n*steps], ax=axs[0, n], cbar=False, cmap="icefire", xticklabels=False, yticklabels=False)
    sns.heatmap(test_u_CGKN_SF[n*steps], ax=axs[1, n], cbar=False, cmap="icefire", xticklabels=False, yticklabels=False)
    sns.heatmap(test_u_DNN_SF[n*steps], ax=axs[2, n], cbar=False, cmap="icefire", xticklabels=False, yticklabels=False)
    sns.heatmap(test_u_CNN_SF[n*steps], ax=axs[3, n], cbar=False, cmap="icefire", xticklabels=False, yticklabels=False)
    sns.heatmap(test_u_FNO_SF[n*steps], ax=axs[4, n], cbar=False, cmap="icefire", xticklabels=False,yticklabels=False)
    # sns.heatmap(test_u_CGKNwithoutDA_SF[n*steps], ax=axs[5, n], cbar=False, cmap="icefire", xticklabels=False, yticklabels=False)
axs[0, 0].set_ylabel(r"\textbf{Truth}", fontsize=30)
axs[1, 0].set_ylabel(r"\textbf{CGKN}", fontsize=30)
axs[2, 0].set_ylabel(r"\textbf{DNN}", fontsize=30)
axs[3, 0].set_ylabel(r"\textbf{CNN}", fontsize=30)
axs[4, 0].set_ylabel(r"\textbf{FNO}", fontsize=30)
for ax in axs.flatten():
    ax.set_aspect('equal')
fig.tight_layout()
# fig.savefig(path_abs + "/Figs/NSE(Noisy)_SF_Heatmap.png")
# fig.savefig(path_abs + "/Figs/NSE(Noisy)_SF_Heatmap.pdf")



###########################################################
#################### Data Assimilation ####################
###########################################################

test_u_CGKN_DA = np.load(path_abs + "/Data/NSE(Noisy)_CGKN_DA.npz")
test_u_CGKN_DA_mean = test_u_CGKN_DA["mean"]
test_u_CGKN_DA_std = test_u_CGKN_DA["std"]
test_u_EnKF = np.load(path_abs + "/Data/NSE(Noisy)_EnKF.npz")
test_u_EnKF_DA_mean = test_u_EnKF["mean"]
test_u_EnKF_DA_std = test_u_EnKF["std"]
test_u_interp = np.load(path_abs + "/Data/NSE(Noisy)_Interp.npy")

# DA Fig.1 Heatmap
si = 10000
steps = 2000
t_lst = range(900, 1000+20, 20)
fig = plt.figure(figsize=(18, 12))
axs = fig.subplots(4, 6)
for n in range(5):
    axs[0, n].set_title(r"$t="+str(t_lst[n])+"$", fontsize=30)
    sns.heatmap(test_u_original[si + n*steps], ax=axs[0, n], cbar=False, cmap="icefire", xticklabels=False, yticklabels=False)
    sns.heatmap(test_u_CGKN_DA_mean[si + n*steps], ax=axs[1, n], cbar=False, cmap="icefire", xticklabels=False, yticklabels=False)
    sns.heatmap(test_u_EnKF_DA_mean[si + n*steps], ax=axs[2, n], cbar=False, cmap="icefire", xticklabels=False, yticklabels=False)
    sns.heatmap(test_u_interp[si + n*steps], ax=axs[3, n], cbar=False, cmap="icefire", xticklabels=False, yticklabels=False)
axs[0, -1].set_title(r"$t=" + str(t_lst[-1]) + "$", fontsize=30)
sns.heatmap(test_u_original[-1], ax=axs[0, -1], cbar=False, cmap="icefire", xticklabels=False, yticklabels=False)
sns.heatmap(test_u_CGKN_DA_mean[-1], ax=axs[1, -1], cbar=False, cmap="icefire", xticklabels=False, yticklabels=False)
sns.heatmap(test_u_EnKF_DA_mean[-1], ax=axs[2, -1], cbar=False, cmap="icefire", xticklabels=False, yticklabels=False)
sns.heatmap(test_u_interp[-1], ax=axs[3, -1], cbar=False, cmap="icefire", xticklabels=False, yticklabels=False)
axs[0, 0].set_ylabel(r"\textbf{Truth}", fontsize=30)
axs[1, 0].set_ylabel(r"\textbf{CGKN}", fontsize=30)
axs[2, 0].set_ylabel(r"\textbf{EnKF}", fontsize=30)
axs[3, 0].set_ylabel(r"\textbf{Interpolation}", fontsize=30)
for ax in axs.flatten():
    ax.set_aspect('equal')
fig.tight_layout()
# fig.savefig(path_abs + "/Figs/NSE(Noisy)_DA_Heatmap.png")
# fig.savefig(path_abs + "/Figs/NSE(Noisy)_DA_Heatmap.pdf")


# DA Fig.2 Time Series
si = 11000
ei = 12000
fig = plt.figure(figsize=(12, 10))
axs = fig.subplots(3, 1)
axs[0].plot(test_t[si:ei], test_u_original[si:ei, 36, 36], color="black", label=r"\textbf{Truth}")
axs[0].plot(test_t[si:ei], test_u_CGKN_DA_mean[si:ei, 36, 36], color="red", label=r"\textbf{CGKN}")
axs[0].fill_between(test_t[si:ei], test_u_CGKN_DA_mean[si:ei, 36, 36]-2*test_u_CGKN_DA_std[si:ei, 36, 36], test_u_CGKN_DA_mean[si:ei, 36, 36]+2*test_u_CGKN_DA_std[si:ei, 36, 36], color='grey', alpha=0.5, label=r"\textbf{Uncertainty}")
axs[1].plot(test_t[si:ei], test_u_original[si:ei, 36, 36], color="black")
axs[1].plot(test_t[si:ei], test_u_EnKF_DA_mean[si:ei, 36, 36], color="blue", label=r"\textbf{EnKF}")
axs[1].fill_between(test_t[si:ei], test_u_EnKF_DA_mean[si:ei, 36, 36]-2*test_u_EnKF_DA_std[si:ei, 36, 36], test_u_EnKF_DA_mean[si:ei, 36, 36]+2*test_u_EnKF_DA_std[si:ei, 36, 36], color='grey', alpha=0.5)
axs[2].plot(test_t[si:ei], test_u_original[si:ei, 36, 36], color="black")
axs[2].plot(test_t[si:ei], test_u_interp[si:ei, 36, 36], color="green", label=r"\textbf{Interpolation}")
axs[2].set_xlabel(r"$t$", fontsize=24)
axs[1].set_ylabel(r"$\omega(0.5625, 0.5625, t)$", fontsize=24)
for ax in axs:
    ax.set_xlim([test_t[si], test_t[ei]])
    ax.set_ylim([-60, 60])
    ax.set_yticks([-50, -25, 0, 25, 50])
    ax.tick_params(labelsize=20, length=10, width=1, direction="in", top=True, bottom=True, left=True, right=True)
    for spine in ax.spines.values():
        spine.set_linewidth(1)
fig.tight_layout()
handles1, labels1 = axs[0].get_legend_handles_labels()
handles2, labels2 = axs[1].get_legend_handles_labels()
handles3, labels3 = axs[2].get_legend_handles_labels()
new_handles = [handles1[0], handles3[0],  handles1[1],handles1[2], handles2[0]]
new_labels = [labels1[0], labels3[0], labels1[1],  labels1[2],  labels2[0]]
lege = fig.legend(new_handles, new_labels, fontsize=20, loc="upper center", ncol=3, fancybox=False, edgecolor="black") #, bbox_to_anchor=(0.525, 1)
lege.get_frame().set_linewidth(1)
fig.subplots_adjust(top=0.88)
# fig.savefig(path_abs + "/Figs/NSE(Noisy)_DA_TimeSeries.png")
# fig.savefig(path_abs + "/Figs/NSE(Noisy)_DA_TimeSeries.pdf")


###########################################################
#################### Schematic Diagram ####################
###########################################################

obs_lst = [0, 1, 2, 520]
mask = np.ones((64, 64), dtype=bool)
mask[indices_gridx_u1, indices_gridy_u1] = False
mask[indices_gridx_u1+1, indices_gridy_u1] = False
mask[indices_gridx_u1, indices_gridy_u1+1] = False
mask[indices_gridx_u1+1, indices_gridy_u1+1] = False

for n in range(4):
    fig = plt.figure(figsize=(6, 6))
    ax = fig.subplots()
    sns.heatmap(test_u_original[obs_lst[n]], mask=mask, ax=ax, cbar=False, cmap="icefire", xticklabels=False, yticklabels=False)
    ax.set_aspect('equal')
    fig.tight_layout()
    # fig.savefig(r"C:/Users/chenc/Downloads/Schematic_Obs" + str(obs_lst[n]) + ".png")
    # fig.savefig(r"C:/Users/chenc/Downloads/Schematic_Obs" + str(obs_lst[n]) + ".pdf")


future = np.load(path_abs + "/Data/NSE(Noisy)_CGKN_DA_520testStep_SF_20steps.npy")
for n in range(10):
    fig = plt.figure(figsize=(6, 6))
    ax = fig.subplots()
    sns.heatmap(future[n], ax=ax, cbar=False, cmap="icefire", xticklabels=False, yticklabels=False)
    ax.set_aspect('equal')
    fig.tight_layout()
    # fig.savefig(r"C:/Users/chenc/Downloads/Schematic_SF" + str(n) + ".png")
    # fig.savefig(r"C:/Users/chenc/Downloads/Schematic_SF" + str(n) + ".pdf")


