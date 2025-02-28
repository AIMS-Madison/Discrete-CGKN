import numpy as np
from os.path import dirname, join as pjoin
import scipy as sp
from time import time

def construct_GC_2d(cut, l, ylocs):
    nobs = len(ylocs)
    V = np.zeros((nobs, l))

    for iobs in range(0, nobs):
        yloc = ylocs[iobs]
        for iCut in range(0, l):
            dist = min(abs(iCut - yloc), abs(iCut - l - yloc), abs(iCut + l - yloc))
            r = dist / (0.5 * cut)

            if dist >= cut:
                V[iobs, iCut] = 0.0
            elif 0.5*cut <= dist < cut:
                V[iobs, iCut] = r**5 / 12.0 - r**4 / 2.0 + r**3 * 5.0 / 8.0 + r**2 * 5.0 / 3.0 - 5.0 * r + 4.0 - 2.0 / (3.0 * r)
            else:
                V[iobs, iCut] = r**5 * (-0.25) + r**4 / 2.0 + r**3 * 5.0/8.0 - r**2 * 5.0/3.0 + 1.0

    return V
def eakf(ensemble_size, nobsgrid, zens, Hk, obs_error_var, localize, CMat, zobs):
    rn = 1.0 / (ensemble_size - 1)

    for iobs in range(0, nobsgrid):
        xmean = np.mean(zens, axis=0)  # 1xn
        xprime = zens - xmean
        hxens = (Hk[iobs, :] * zens.T).T  # 40*1
        hxmean = np.mean(hxens, axis=0)
        hxprime = hxens - hxmean
        hpbht = (hxprime.T * hxprime * rn)[0, 0]
        gainfact = (hpbht + obs_error_var) / hpbht * (1.0 - np.sqrt(obs_error_var / (hpbht + obs_error_var)))
        pbht = (xprime.T * hxprime) * rn

        if localize == 1:
            Cvect = CMat[iobs, :]
            kfgain = np.multiply(Cvect.T, (pbht / (hpbht + obs_error_var)))
        else:
            kfgain = pbht / (hpbht + obs_error_var)

        mean_inc = (kfgain * (zobs[0, iobs] - hxmean)).T
        prime_inc = - (gainfact * kfgain * hxprime.T).T

        zens = zens + mean_inc + prime_inc
    return zens
class KSE:
    def __init__(self, dt=0.025, Lx=22, Nx=2048):
        #Simulation Setting: Lx = 22, Lt = 5000, dx=22/2048, dt = 0.025
        self.Lx = Lx
        self.Nx = Nx
        self.dt = dt
        x = Lx*np.arange(0, Nx, 1)/Nx

        kx = np.hstack([np.arange(0,Nx/2,1), np.array([0]), np.arange(-Nx/2+1,0,1)])  # integer wavenumbers: exp(2*pi*i*kx*x/L)
        alpha = 2.*np.pi*kx/Lx              # real wavenumbers:    exp(i*alpha*x)
        D = 1j*alpha                   # D = d/dx operator in Fourier space
        L = alpha**2 - alpha**4        # linear operator -D^2 - D^4 in Fourier space
        self.G = -0.5*D                      # -1/2 D operator in Fourier space
        self.A =  np.ones(Nx) + dt/2*L
        self.B = 1/(np.ones(Nx) - dt/2*L)

    def forward(self, u0, Lt=5000):
        Nx = self.Nx
        G = self.G
        A = self.A
        B = self.B
        dt = self.dt
        Nt = int(Lt/dt)
        nplot = 1
        Nplot = int(Nt/nplot) + 1  # total number of saved time steps
        U = np.zeros((Nplot, Nx))
        U[0,:] = u0 # save initial value u to matrix U

        counter = 1     # counter for saved data
        Nn  = sp.fftpack.fft(u0**2)*G  # -1/2 d/dx(u^2) = -u u_x, collocation calculation
        un = sp.fftpack.fft(u0) # transform data to spectral coeffs
        for n in range(Nt):
            Nn1 = Nn     # shift N^{n-1} <- N^n
            Nn  = G * sp.fftpack.fft(np.real(sp.fftpack.ifft(un)) ** 2) # compute N^n = -u u_x
            un = B * (A * un + 3/2*dt * Nn - dt/2 * Nn1) # CNAB2 formula
            U[counter, :] = np.real(sp.fftpack.ifft(un))
            counter += 1

        U = U[:-1]

        return U

    def forward_ens(self, ens, u0_ens, Nt):
        Nx = self.Nx
        G = self.G
        A = self.A
        B = self.B
        dt = self.dt
        u0_ens = u0_ens.A
        U_ens = np.zeros((ens, Nx))
        for e in range(ens):
            u0 = u0_ens[e, :]
            Nn  = sp.fftpack.fft(u0**2)*G  # -1/2 d/dx(u^2) = -u u_x, collocation calculation
            un = sp.fftpack.fft(u0) # transform data to spectral coeffs
            for n in range(Nt):
                Nn1 = Nn     # shift N^{n-1} <- N^n
                Nn  = G * sp.fftpack.fft(np.real(sp.fftpack.ifft(un)) ** 2) # compute N^n = -u u_x
                un = B * (A * un + 3/2*dt * Nn - dt/2 * Nn1) # CNAB2 formula

            U_ens[e, :] = np.real(sp.fftpack.ifft(un))

        return U_ens


np.random.seed(0)

# --------------------- load data --------------------------
# data_dir = '../Data/'
# datafname = pjoin(data_dir, 'KSE_SubData(Noisy).npy')
# data = np.load(datafname)


path_abs = r"C:\Users\chenc\CodeProject\Discrete CGKN\KSE"
data = np.load(path_abs + "/Data/KSE_SubData(Noisy).npy")

# truth_train = data[:4000,:]
truth_test = data[-1000:,:]
# obs_train = data[:4000,::16]
obs_test = data[-1000:,::16]
ics = data[:4000,:]

# # if for tuning inflation and localization
# truthf = truth_train
# obsf = obs_train
# icsf = ics

# if for test
truthf = truth_test
obsf = obs_test
icsf = ics

# get truth
time_steps = 40000
obs_freq_timestep = 40
obsdens = 16
eva_bg = int(0 * time_steps / obs_freq_timestep)
eva_ed = eva_bg + int(time_steps / obs_freq_timestep)
ztruth = truthf[eva_bg:eva_ed, :]
print('truth size:', truthf.shape)

# get initial condition
zics_total = icsf
n_ics = zics_total.shape[0]
print('ics size:', icsf.shape)

# get observation
zobs_total = obsf[eva_bg:eva_ed, :]
print('obs size:', obsf.shape)

# ------------------ model parameters -----------------
''' default setting
KSE: Lt=1000, Lx=22, dt=0.025, dx=22/128
'''
model_size = 128  # Nx
kse = KSE(Nx=model_size)

# ------------------- observation parameters ------------------
''' default setting
KSE: dt=1, dx=22/256
'''
obs_density = 16
obs_error_var = 0.04

# regular temporal / sptial obs
model_grids = np.arange(0, model_size)
obs_grids = model_grids[model_grids % obs_density == 0]
nobsgrid = len(obs_grids)

R = np.mat(obs_error_var * np.eye(nobsgrid, nobsgrid))

# make forward operator H
Hk = np.mat(np.zeros((nobsgrid, model_size)))
for iobs in range(0, nobsgrid):
    x1 = obs_grids[iobs]
    Hk[iobs, x1] = 1.0

model_times = np.arange(0, time_steps)
obs_times = model_times[model_times % obs_freq_timestep == 0]
nobstime = len(obs_times)

# --------------------- DA parameters -----------------------
# analysis period
iobsbeg = 5
iobsend = int(time_steps/obs_freq_timestep)

# eakf parameters
ensemble_size = 100
ens_mem_beg = 0
ens_mem_end = ens_mem_beg + ensemble_size
inflation_values = [1.05] # provide multiple values if for tuning
localization_values = [16] # provide multiple values if for tuning
ninf = len(inflation_values)
nloc = len(localization_values)
localize = 1

# ---------------------- assimilation -----------------------
prior_mse = np.zeros((nobstime,ninf,nloc))
analy_mse = np.zeros((nobstime,ninf,nloc))
spread_mse = np.zeros((nobstime,ninf,nloc))
prior_err = np.zeros((ninf,nloc))
analy_err = np.zeros((ninf,nloc))

for iinf in range(ninf):
    inflation_value = inflation_values[iinf]
    print('inflation:',inflation_value)

    for iloc in range(nloc):
        localization_value = localization_values[iloc]
        print('localization:',localization_value)

        CMat = np.mat(construct_GC_2d(localization_value, model_size, obs_grids))
        zens = np.mat(zics_total[np.random.randint(n_ics, size=ensemble_size), :])  # ensemble are drawn from ics set
        zeakf_prior = np.zeros((model_size, nobstime))
        zeakf_analy = np.empty((model_size, nobstime))
        prior_spread = np.empty((model_size, nobstime))
        analy_spread = np.empty((model_size, nobstime))

        t0 = time()
        for iassim in range(0, nobstime):
            print(iassim)

            # EnKF step
            obsstep = iassim * obs_freq_timestep + 1
            zens = np.mat(zens)
            zeakf_prior[:, iassim] = np.mean(zens, axis=0)  # prior ensemble mean
            zobs = np.mat(zobs_total[iassim, :])

            # inflation RTPP
            ensmean = np.mean(zens, axis=0)
            ensp = zens - ensmean
            zens = ensmean + ensp * inflation_value

            prior_spread[:, iassim] = np.std(zens, axis=0, ddof=1)

            # serial update
            zens = eakf(ensemble_size, nobsgrid, zens, Hk, obs_error_var, localize, CMat, zobs)

            # save analysis
            zeakf_analy[:, iassim] = np.mean(zens, axis=0)

            # save analysis spread
            analy_spread[:, iassim] = np.std(zens, axis=0, ddof=1)

            # ensemble model advance, but no advance model from the last obs
            if iassim < nobstime - 1:
                zens = kse.forward_ens(ensemble_size, zens, obs_freq_timestep)

        t1 = time() - t0

        zt = ztruth.T
        prior_mse[:, iinf, iloc] = np.mean((zt - zeakf_prior) ** 2, axis=0)
        analy_mse[:, iinf, iloc] = np.mean((zt - zeakf_analy) ** 2, axis=0)
        spread_mse[:, iinf, iloc] = np.mean(analy_spread ** 2, axis=0)
        prior_err[iinf, iloc] = np.mean(prior_mse[iobsbeg - 1: iobsend, iinf, iloc])
        analy_err[iinf, iloc] = np.mean(analy_mse[iobsbeg - 1: iobsend, iinf, iloc])


# save = {
#     'mean_analy': zeakf_analy,
#     'mean_prior': zeakf_prior,
#     'spread_analy': analy_spread,
#     'spread_pior': prior_spread,
#     'mse_prior': prior_mse,
#     'mse_analy': analy_mse,
# }
# np.savez('../Data/kse_analy1.npz', **save)
#
# prior_err = np.nan_to_num(prior_err, nan=999)
# analy_err = np.nan_to_num(analy_err, nan=999)

# # uncomment these if for tuning inflation and localization
# minerr = np.min(prior_err)
# inds = np.where(prior_err == minerr)
# print('min prior error = {0:.6e}, inflation = {1:.3f}, localizaiton = {2:d}'.format(minerr, inflation_values[inds[0][0]], localization_values[inds[1][0]]))
# minerr = np.min(analy_err)
# inds = np.where(analy_err == minerr)
# ind = inds[0][0]
# print('min analy error = {0:.6e}, inflation = {1:.3f}, localizaiton = {2:d}'.format(minerr, inflation_values[inds[0][0]], localization_values[inds[1][0]]))

# uncomment these if for test
# print('prior time mean mse = {0:.6e}, inflation = {1:.3f}, localizaiton = {2:d}'.format(prior_err[0,0], inflation_values[0], localization_values[0]))
# print('analy time mean mse = {0:.6e}, inflation = {1:.3f}, localizaiton = {2:d}'.format(analy_err[0,0], inflation_values[0], localization_values[0]))
# print('prior mse = {0:.6e}, inflation = {1:.3f}, localizaiton = {2:d}'.format(np.mean(((zt - zeakf_prior)[:, iobsbeg:]) ** 2), inflation_values[0], localization_values[0]))
# print('analy mse = {0:.6e}, inflation = {1:.3f}, localizaiton = {2:d}'.format(np.mean(((zt - zeakf_analy)[:, iobsbeg:]) ** 2), inflation_values[0], localization_values[0]))




##########################################
############ Save Data ###################
##########################################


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




mean = zeakf_analy.T
mean[0] = zeakf_prior[:, 0]
mean[:, indices_u1] = test_u[:, indices_u1]
std = analy_spread.T
std[0] = prior_spread[:, 0]
std[:, indices_u1] = 0

nnF.mse_loss( test_u[5:], torch.tensor(mean)[5:] ).item()

# np.savez(path_abs + "/Data/KSE(Noisy)_EnKF.npz", mean=mean, std=std)