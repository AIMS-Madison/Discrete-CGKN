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
#################### State Forecast ####################
########################################################

test_u_CGKN_SF = np.load(path_abs + r"/Data/VBE_CGKN_SF.npy")
test_u_DNN_SF = np.load(path_abs + r"/Data/VBE_DNN.npy")
test_u_CNN_SF = np.load(path_abs + r"/Data/VBE_CNN.npy")
test_u_FNO_SF = np.load(path_abs + r"/Data/VBE_FNO.npy")


idx_lst = [0, 40, 80]
step = 4
t_lst = ["0.0", "0.4", "0.8", "1.2", "1.6"]
fig = plt.figure(figsize=(18, 9))
axs = fig.subplots(3, 5)
for i in range(3):
    for j in range(5):
        axs[i, j].plot(gridx, test_u[idx_lst[i], j*step], linewidth=3, color="black", label=r"\textbf{Truth}")
        if j > 0:
            axs[i, j].plot(gridx, test_u_CGKN_SF[idx_lst[i], j*step], linewidth=3, color="red", label=r"\textbf{CGKN}")
            axs[i, j].plot(gridx, test_u_DNN_SF[idx_lst[i], j*step], linewidth=2, color="blue", label=r"\textbf{DNN}")
            axs[i, j].plot(gridx, test_u_CNN_SF[idx_lst[i], j*step], linewidth=2, color="green", label=r"\textbf{CNN}")
            axs[i, j].plot(gridx, test_u_FNO_SF[idx_lst[i], j*step], linewidth=2, color="magenta", label=r"\textbf{FNO}")
        if i == 0:
            axs[i, j].set_title(r"$t=" + t_lst[j] + "$", fontsize=25)
        axs[i, j].set_xlim([gridx[0], gridx[-1]])
        axs[i, j].set_xticks([0, 0.5, 1])
        axs[i, j].tick_params(labelsize=25, length=8, width=1, direction="in", top=True, bottom=True, left=True, right=True)
        for spine in axs[i, j].spines.values():
            spine.set_linewidth(1)
for n in range(3):
    axs[n, 0].set_ylabel(r"$u$", fontsize=25, rotation=0)
for n in range(5):
    axs[-1, n].set_xlabel(r"$x$", fontsize=25)
    axs[0, n].set_ylim([-0.7, 0.7])
    axs[0, n].set_yticks([-0.5, 0., 0.5])
    axs[1, n].set_ylim([-0.4, 0.4])
    axs[1, n].set_yticks([-0.3, 0., 0.3])
    axs[2, n].set_ylim([-0.7, 0.7])
    axs[2, n].set_yticks([-0.5, 0., 0.5])
fig.tight_layout()
handles, labels = axs[0, 1].get_legend_handles_labels()
lege = fig.legend(handles, labels, fontsize=22, loc="upper center", ncol=5, fancybox=False, edgecolor="black") #, bbox_to_anchor=(0.525, 1)
lege.get_frame().set_linewidth(1)
fig.subplots_adjust(top=0.85) # hspace=0.3, wspace=0.22
# fig.savefig(path_abs + "/Figs/VBE_SF_SpatialProfile.png")
# fig.savefig(path_abs + "/Figs/VBE_SF_SpatialProfile.pdf")


###########################################################
#################### Data Assimilation ####################
###########################################################

test_u_CGKN_DA = np.load(path_abs + "/Data/VBE_CGKN_DA.npz")
test_u_CGKN_DA_mean = test_u_CGKN_DA["mean"]
test_u_CGKN_DA_std = test_u_CGKN_DA["std"]
test_u_EnKF = np.load(path_abs + "/Data/VBE_EnKF.npz")
test_u_EnKF_DA_mean = test_u_EnKF["mean"]
test_u_EnKF_DA_std = test_u_EnKF["std"]
test_u_interp = np.load(path_abs + "/Data/VBE_Interp.npy")


# DA Fig.1 Pcolor
idx = 0
si = 0
ei = -1
# vmin = torch.min(test_u[si:ei])
# vmax = torch.max(test_u[si:ei])
vmin = -1
vmax = 1
fig = plt.figure(figsize=(30, 15), constrained_layout=True)
axs = fig.subplots(2, 2)
c = axs[0, 0].pcolor(t[si:ei], gridx, test_u[idx, si:ei].T, cmap='magma', vmin=vmin, vmax=vmax)
axs[0,1].pcolor(t[si:ei], gridx, test_u_CGKN_DA_mean[idx, si:ei].T, cmap='magma', vmin=vmin, vmax=vmax)
axs[1,0].pcolor(t[si:ei], gridx, test_u_EnKF_DA_mean[idx, si:ei].T, cmap='magma', vmin=vmin, vmax=vmax)
axs[1,1].pcolor(t[si:ei], gridx, test_u_interp[idx, si:ei].T, cmap='magma', vmin=vmin, vmax=vmax)
for ax in axs.flatten():
    ax.set_xticks(np.arange(0, 2, 0.25))
    ax.set_yticks(np.arange(0, 1+0.25, 0.25))
    ax.tick_params(labelsize=40, length=15, width=3)
axs[0,0].set_ylabel(r"$x$", fontsize=50, rotation=0, labelpad=20)
axs[0,0].set_title(r"\textbf{Truth}", fontsize=50)
axs[0,1].set_title(r"\textbf{CGKN}", fontsize=50)
axs[0,1].tick_params(labelsize=40, length=15, width=3)
axs[1,0].set_xlabel(r"$t$", fontsize=50)
axs[1,0].set_ylabel(r"$x$", fontsize=50, rotation=0, labelpad=20)
axs[1,0].set_title(r"\textbf{EnKF}", fontsize=50)
axs[1,1].set_xlabel(r"$t$", fontsize=50)
axs[1,1].set_title(r"\textbf{Interpolation}", fontsize=50)
cbar = fig.colorbar(c, ax=axs)
cbar.ax.tick_params(labelsize=40, length=15, width=3)
cbar.set_ticks([-1, -0.75, -0.5, -0.25, 0, 0.25, 0.5, 0.75, 1])
# fig.savefig(path_abs + "/Figs/VBE_DA_Pcolor.png")
# fig.savefig(path_abs + "/Figs/VBE_DA_Pcolor.pdf")




# DA Fig.2 Spatial Profile
idx = 0
si = 0
steps = 2
t_lst = ["0", "0.2", "0.4", "0.6", "0.8"]
fig = plt.figure(figsize=(18, 7))
axs = fig.subplots(2, 5)
for n in range(5):
    axs[0, n].plot(gridx, test_u[idx, si+steps*n], color="black", linewidth=2.5, label=r"\textbf{Truth}")
    axs[0, n].scatter(gridx[indices_u1], test_u_interp[idx, si+steps*n, indices_u1], color="black", s=70, label=r"\textbf{Observed}")
    axs[0, n].plot(gridx, test_u_CGKN_DA_mean[idx, si+steps*n], color="red", linewidth=2, label=r"\textbf{CGKN}")
    axs[0, n].fill_between(gridx, test_u_CGKN_DA_mean[idx, si+steps*n] - 2*test_u_CGKN_DA_std[idx, si+steps*n], test_u_CGKN_DA_mean[idx, si+steps*n] + 2*test_u_CGKN_DA_std[idx, si+steps*n], color='grey', alpha=0.4, label=r"\textbf{Uncertainty}")
    axs[0, n].plot(gridx, test_u_interp[idx, si+steps*n], color="green", linewidth=2, label=r"\textbf{Interpolation}")
    axs[1, n].plot(gridx, test_u[idx, si+steps*n], color="black",linewidth=2.5, label=r"\textbf{Truth}")
    axs[1, n].fill_between(gridx, test_u_EnKF_DA_mean[idx, si+steps*n] - 2*test_u_EnKF_DA_std[idx, si+steps*n], test_u_EnKF_DA_mean[idx, si+steps*n] + 2*test_u_EnKF_DA_std[idx, si+steps*n], color='grey', alpha=0.4, label=r"\textbf{Uncertainty}")
    axs[1, n].scatter(gridx[indices_u1], test_u_interp[idx, si+steps*n, indices_u1], color="black", s=70, label=r"\textbf{Observed}")
    axs[1, n].plot(gridx, test_u_EnKF_DA_mean[idx, si+steps*n], color="blue", linewidth=2, label=r"\textbf{EnKF}")
    axs[1, n].plot(gridx, test_u_interp[idx, si+steps*n], color="green",linewidth=2, label=r"\textbf{Interpolation}")
    axs[0, n].set_title(r"$t=" + t_lst[n] +"$", fontsize=25)
    axs[1, n].set_xlabel(r"$x$", fontsize=25)
axs[0, 0].set_ylabel(r"$u$", fontsize=25, rotation=0)
axs[1, 0].set_ylabel(r"$u$", fontsize=25, rotation=0)
for ax in axs.flatten():
    ax.set_xlim([gridx[0], gridx[-1]])
    ax.set_xticks([0, 0.5, 1])
    ax.set_ylim([-0.8, 0.8])
    ax.set_yticks([-0.5, 0, 0.5])
    ax.tick_params(labelsize=25, length=8, width=1, direction="in", top=True, bottom=True, left=True, right=True)
    for spine in ax.spines.values():
        spine.set_linewidth(1)
fig.tight_layout()
handles1, labels1 = axs[0, 0].get_legend_handles_labels()
handles2, labels2 = axs[1, 0].get_legend_handles_labels()
new_handles = handles1 + [handles2[3]]
new_labels = labels1 + [labels2[3]]
new_handles = [new_handles[n]  for n in [0, 1, 2, 4, 5, 3]]
new_labels = [new_labels[n]  for n in [0, 1, 2, 4, 5, 3]]
lege = fig.legend(new_handles, new_labels, fontsize=22, loc="upper center", ncol=3, fancybox=False, edgecolor="black") #, bbox_to_anchor=(0.525, 1)
lege.get_frame().set_linewidth(1)
fig.subplots_adjust(top=0.75) #, hspace=0.3, wspace=0.22
# fig.savefig(path_abs + "/Figs/VBE_DA_SpatialProfile.png")
# fig.savefig(path_abs + "/Figs/VBE_DA_SpatialProfile.pdf")



# DA Fig.3 Time Series (24, 40, 56)
idx = 0
pos_lst = [24, 40, 56]
si = 0
ei = 20
fig = plt.figure(figsize=(18, 12))
axs = fig.subplots(3, 3)
for j in range(3):
    axs[0, j].plot(t[si:ei], test_u[idx, si:ei, pos_lst[j]], color="black", linewidth=4, label=r"\textbf{Truth}")
    axs[0, j].plot(t[si:ei], test_u_CGKN_DA_mean[idx, si:ei, pos_lst[j]], color="red", linewidth=3, label=r"\textbf{CGKN}")
    axs[0, j].fill_between(t[si:ei], test_u_CGKN_DA_mean[idx, si:ei, pos_lst[j]]-2*test_u_CGKN_DA_std[idx, si:ei, pos_lst[j]], test_u_CGKN_DA_mean[idx, si:ei, pos_lst[j]]+2*test_u_CGKN_DA_std[idx, si:ei, pos_lst[j]], color='grey', alpha=0.5, label=r"\textbf{Uncertainty}")
    axs[1, j].plot(t[si:ei], test_u[idx, si:ei, pos_lst[j]], color="black", linewidth=4)
    axs[1, j].plot(t[si:ei], test_u_EnKF_DA_mean[idx, si:ei, pos_lst[j]], color="blue", linewidth=3, label=r"\textbf{EnKF}")
    axs[1, j].fill_between(t[si:ei], test_u_EnKF_DA_mean[idx, si:ei, pos_lst[j]]-2*test_u_EnKF_DA_std[idx, si:ei, pos_lst[j]], test_u_EnKF_DA_mean[idx, si:ei, pos_lst[j]]+2*test_u_EnKF_DA_std[idx, si:ei, pos_lst[j]], color='grey', alpha=0.5)
    axs[2, j].plot(t[si:ei], test_u[idx, si:ei, pos_lst[j]], color="black", linewidth=4)
    axs[2, j].plot(t[si:ei], test_u_interp[idx, si:ei, pos_lst[j]], color="green", linewidth=3, label=r"\textbf{Interpolation}")
    axs[2, j].set_xlabel(r"$t$", fontsize=30)
for ax in axs.flatten():
    ax.set_xlim([t[si], t[ei-1]])
    ax.set_xticks([0, 0.5, 1, 1.5])
    ax.tick_params(labelsize=30, length=12, width=1, direction="in", top=True, bottom=True, left=True, right=True)
    for spine in ax.spines.values():
        spine.set_linewidth(1)
for i in range(3):
    axs[i, 0].set_ylabel(r"$u(0.375, t)$", fontsize=30)
    axs[i, 1].set_ylabel(r"$u(0.625, t)$", fontsize=30)
    axs[i, 2].set_ylabel(r"$u(0.875, t)$", fontsize=30)
    axs[i, 0].set_ylim([-0.1, 0.7])
    axs[i, 0].set_yticks([0, 0.2, 0.4, 0.6])
    axs[i, 1].set_ylim([-0.7, 0.2])
    axs[i, 1].set_yticks([-0.6, -0.4, -0.2, 0, 0.2])
    axs[i, 2].set_ylim([-0.5, 0.05])
    axs[i, 2].set_yticks([-0.4, -0.2, 0])
fig.tight_layout()
handles1, labels1 = axs[0, 0].get_legend_handles_labels()
handles2, labels2 = axs[1, 0].get_legend_handles_labels()
handles3, labels3 = axs[2, 0].get_legend_handles_labels()
new_handles = [handles1[0], handles3[0], handles1[1], handles1[2], handles2[0]]
new_labels = [labels1[0], labels3[0], labels1[1], labels1[2], labels2[0]]
lege = fig.legend(new_handles, new_labels, fontsize=30, loc="upper center", ncol=3, fancybox=False, edgecolor="black") #, bbox_to_anchor=(0.525, 1)
lege.get_frame().set_linewidth(1)
fig.subplots_adjust(top=0.85, wspace=0.5)
# fig.savefig(path_abs + "/Figs/VBE_DA_TimeSeries.png")
# fig.savefig(path_abs + "/Figs/VBE_DA_TimeSeries.pdf")







# npz = np.load(path_abs + "/Data/(zw)VBE_analy_GPICs.npz")
# mean = npz["mean_analy"].transpose(0, 2, 1)
# std = npz["spread_analy"].transpose(0, 2, 1)
# mean[:, 0, :] = npz["mean_prior"][:, :, 0]
# mean[:, :, indices_u1] = test_u[:, :, indices_u1]
# std[:, :, indices_u1] = 0
# np.savez(path_abs + "/Data/VBE_EnKF.npz", mean=mean, std=std)



