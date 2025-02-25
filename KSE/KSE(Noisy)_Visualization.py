import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as nnF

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
# u = u + 0.2*np.random.randn(*u.shape)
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
#################### State Forecast ####################
########################################################

test_u_CGKN_SF = np.load(path_abs + r"/Data/KSE(Noisy)_CGKN_SF_4000initial_20steps.npy")
test_u_DNN_SF = np.load(path_abs + r"/Data/KSE(Noisy)_DNN_4000initial_20steps.npy")
test_u_CNN_SF = np.load(path_abs + r"/Data/KSE(Noisy)_CNN_4000initial_20steps.npy")
test_u_FNO_SF = np.load(path_abs + r"/Data/KSE(Noisy)_FNO_4000initial_20steps.npy")


# SF Fig
si = 0
ei = 15
t_lst = np.arange(test_t[si], test_t[ei])
fig = plt.figure(figsize=(18, 9))
axs = fig.subplots(3, 5)
for n in range(0, 15):
    axs.flatten()[n].plot(gridx, test_u[si + n], color="black", linewidth=3, label=r"\textbf{Truth}")
    if n > 0:
        axs.flatten()[n].plot(gridx, test_u_CGKN_SF[si + n], color="red", linewidth=3, label=r"\textbf{CGKN}")
        axs.flatten()[n].plot(gridx, test_u_FNO_SF[si + n], color="magenta", linewidth=2.5, label=r"\textbf{FNO}")
        axs.flatten()[n].plot(gridx, test_u_CNN_SF[si + n], color="green", linewidth=2, label=r"\textbf{CNN}")
        axs.flatten()[n].plot(gridx, test_u_DNN_SF[si + n], color="blue", linewidth=1.5, label=r"\textbf{DNN}")
    axs.flatten()[n].set_title(r"$t="+str(int(t_lst[n]))+"$", fontsize=25)
    axs.flatten()[n].set_xlim([gridx[0], gridx[-1]])
    axs.flatten()[n].set_xticks([0, 11, 22])
    axs.flatten()[n].set_ylim([-3.3, 3.3])
    axs.flatten()[n].set_yticks([-2, 0, 2])
    axs.flatten()[n].tick_params(labelsize=25, length=8, width=1, direction="in", top=True, bottom=True, left=True, right=True)
    for spine in axs.flatten()[n].spines.values():
        spine.set_linewidth(1)
for n in range(3):
    axs[n, 0].set_ylabel(r"$u$", fontsize=25, rotation=0)
for n in range(5):
    axs[-1, n].set_xlabel(r"$x$", fontsize=25)
fig.tight_layout()
handles, labels = axs[0, 1].get_legend_handles_labels()
new_handles = [handles[n]  for n in [0, 1, 4, 3, 2]]
new_labels = [labels[n]  for n in [0, 1, 4, 3, 2]]
lege = fig.legend(new_handles, new_labels, fontsize=22, loc="upper center", ncol=5, fancybox=False, edgecolor="black") #, bbox_to_anchor=(0.525, 1)
lege.get_frame().set_linewidth(1)
fig.subplots_adjust(top=0.85) # hspace=0.3, wspace=0.22
# fig.savefig(path_abs + "/Figs/KSE(Noisy)_SF_SpatialProfile.png")
# fig.savefig(path_abs + "/Figs/KSE(Noisy)_SF_SpatialProfile.pdf")



###########################################################
#################### Data Assimilation ####################
###########################################################

test_u_CGKN_DA = np.load(path_abs + "/Data/KSE(Noisy)_CGKN_DA.npz")
test_u_CGKN_DA_mean = test_u_CGKN_DA["mean"]
test_u_CGKN_DA_std = test_u_CGKN_DA["std"]
test_u_EnKF = np.load(path_abs + "/Data/KSE(Noisy)_EnKF.npz")
test_u_EnKF_DA_mean = test_u_EnKF["mean"]
test_u_EnKF_DA_std = test_u_EnKF["std"]
test_u_interp = np.load(path_abs + "/Data/KSE(Noisy)_Interp.npy")


# DA Fig.1 Pcolor
si = 0
ei = 500
vmin = torch.min(test_u[si:ei])
vmax = torch.max(test_u[si:ei])

fig = plt.figure(figsize=(30, 15), constrained_layout=True)
axs = fig.subplots(2, 2)
c = axs[0, 0].pcolor(test_t[si:ei], gridx, test_u[si:ei].T, cmap='magma', vmin=vmin, vmax=vmax)
axs[0,1].pcolor(test_t[si:ei], gridx, test_u_CGKN_DA_mean[si:ei].T, cmap='magma', vmin=vmin, vmax=vmax)
axs[1,0].pcolor(test_t[si:ei], gridx, test_u_EnKF_DA_mean[si:ei].T, cmap='magma', vmin=vmin, vmax=vmax)
axs[1,1].pcolor(test_t[si:ei], gridx, test_u_interp[si:ei].T, cmap='magma', vmin=vmin, vmax=vmax)
axs[0,0].set_ylabel(r"$x$", fontsize=50, rotation=0, labelpad=20)
axs[0,0].set_xticks(range(4000, 4500+100, 100))
axs[0,0].set_yticks(range(1, 23, 4))
axs[0,0].set_title(r"\textbf{Truth}", fontsize=50)
axs[0,0].tick_params(labelsize=40, length=15, width=3)
axs[0,1].set_xticks(range(4000, 4500+100, 100))
axs[0,1].set_yticks(range(1, 23, 4))
axs[0,1].set_title(r"\textbf{CGKN}", fontsize=50)
axs[0,1].tick_params(labelsize=40, length=15, width=3)
axs[1,0].set_xlabel(r"$t$", fontsize=50)
axs[1,0].set_ylabel(r"$x$", fontsize=50, rotation=0, labelpad=20)
axs[1,0].set_xticks(range(4000, 4500+100, 100))
axs[1,0].set_yticks(range(1, 23, 4))
axs[1,0].set_title(r"\textbf{EnKF}", fontsize=50)
axs[1,0].tick_params(labelsize=40, length=15, width=3)
axs[1,1].set_xlabel(r"$t$", fontsize=50)
axs[1,1].set_xticks(range(4000, 4500+100, 100))
axs[1,1].set_yticks(range(1, 23, 4))
axs[1,1].set_title(r"\textbf{Interpolation}", fontsize=50)
axs[1,1].tick_params(labelsize=40, length=15, width=3)
cbar = fig.colorbar(c, ax=axs)
cbar.ax.tick_params(labelsize=40, length=15, width=3)
# fig.savefig(path_abs + "/Figs/KSE(Noisy)_DA_Pcolor.png")
# fig.savefig(path_abs + "/Figs/KSE(Noisy)_DA_Pcolor.pdf")


# DA Fig.2 Spatial Profile
si = 0
steps = 2
t_lst = ["4000", "4002", "4004", "4006", "4008", "4010"]
fig = plt.figure(figsize=(18, 7))
axs = fig.subplots(2, 6)
for n in range(6):
    axs[0, n].plot(gridx, test_u[si+steps*n], color="black", linewidth=2.5, label=r"\textbf{Truth}")
    axs[0, n].scatter(gridx[indices_u1], test_u_interp[si+steps*n, indices_u1], color="black", s=50, label=r"\textbf{Observed}")
    axs[0, n].plot(gridx, test_u_CGKN_DA_mean[si+steps*n], color="red", linewidth=2, label=r"\textbf{CGKN}")
    axs[0, n].fill_between(gridx, test_u_CGKN_DA_mean[si+steps*n] - 2*test_u_CGKN_DA_std[si+steps*n], test_u_CGKN_DA_mean[si+steps*n] + 2*test_u_CGKN_DA_std[si+steps*n], color='grey', alpha=0.5, label=r"\textbf{Uncertainty}")
    axs[0, n].plot(gridx, test_u_interp[si+steps*n], color="green", linewidth=2, label=r"\textbf{Interpolation}")
    axs[1, n].plot(gridx, test_u[si+steps*n], color="black",linewidth=2.5, label=r"\textbf{Truth}")
    axs[1, n].fill_between(gridx, test_u_EnKF_DA_mean[si+steps*n] - 2*test_u_EnKF_DA_std[si+steps*n], test_u_EnKF_DA_mean[si+steps*n] + 2*test_u_EnKF_DA_std[si+steps*n], color='grey', alpha=0.5, label=r"\textbf{Uncertainty}")
    axs[1, n].scatter(gridx[indices_u1], test_u_interp[si+steps*n, indices_u1], color="black", s=50, label=r"\textbf{Observed}")
    axs[1, n].plot(gridx, test_u_EnKF_DA_mean[si+steps*n], color="blue", linewidth=2, label=r"\textbf{EnKF}")
    axs[1, n].plot(gridx, test_u_interp[si+steps*n], color="green",linewidth=2, label=r"\textbf{Interpolation}")
    axs[0, n].set_title(r"$t=" + t_lst[n] +"$", fontsize=25)
    axs[1, n].set_xlabel(r"$x$", fontsize=25)
axs[0, 0].set_ylabel(r"$u$", fontsize=25, rotation=0)
axs[1, 0].set_ylabel(r"$u$", fontsize=25, rotation=0)
for ax in axs.flatten():
    ax.set_xlim([gridx[0], gridx[-1]])
    ax.set_xticks([0, 11, 22])
    ax.set_ylim([-3, 3])
    ax.set_yticks([-2, 0, 2])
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
fig.subplots_adjust(top=0.75, hspace=0.3, wspace=0.22)
# fig.savefig(path_abs + "/Figs/KSE(Noisy)_DA_SpatialProfile.png")
# fig.savefig(path_abs + "/Figs/KSE(Noisy)_DA_SpatialProfile.pdf")



# DA Fig.3 Time Series (position 56)
si = 0
ei = 500
fig = plt.figure(figsize=(12, 10))
axs = fig.subplots(3, 1)
axs[0].plot(test_t[si:ei], test_u[si:ei, 56], color="black", linewidth=4, label=r"\textbf{Truth}")
axs[0].plot(test_t[si:ei], test_u_CGKN_DA_mean[si:ei, 56], color="red", linewidth=1.5, label=r"\textbf{CGKN}")
axs[0].fill_between(test_t[si:ei], test_u_CGKN_DA_mean[si:ei, 56]-2*test_u_CGKN_DA_std[si:ei, 56], test_u_CGKN_DA_mean[si:ei, 56]+2*test_u_CGKN_DA_std[si:ei, 56], color='grey', alpha=0.5, label=r"\textbf{Uncertainty}")
axs[1].plot(test_t[si:ei], test_u[si:ei, 56], color="black", linewidth=4)
axs[1].plot(test_t[si:ei], test_u_EnKF_DA_mean[si:ei, 56], color="blue", linewidth=1.5, label=r"\textbf{EnKF}")
axs[1].fill_between(test_t[si:ei], test_u_EnKF_DA_mean[si:ei, 56]-2*test_u_EnKF_DA_std[si:ei, 56], test_u_EnKF_DA_mean[si:ei, 56]+2*test_u_EnKF_DA_std[si:ei, 56], color='grey', alpha=0.5)
axs[2].plot(test_t[si:ei], test_u[si:ei, 56], color="black", linewidth=4)
axs[2].plot(test_t[si:ei], test_u_interp[si:ei, 56], color="green", linewidth=2, label=r"\textbf{Interpolation}")
axs[2].set_xlabel(r"$t$", fontsize=24)
for ax in axs:
    ax.set_xlim([test_t[si], test_t[ei]])
    ax.set_ylim([-3.3, 3.3])
    ax.set_ylabel(r"$u(9.625, t)$", fontsize=24)
    ax.set_yticks([-2, 0, 2])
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
# fig.savefig(path_abs + "/Figs/KSE(Noisy)_DA_TimeSeries.png")
# fig.savefig(path_abs + "/Figs/KSE(Noisy)_DA_TimeSeries.pdf")
