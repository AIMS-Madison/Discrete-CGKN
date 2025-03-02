import numpy as np
import scipy as sp
from scipy.integrate import odeint
from scipy.interpolate import interp1d
from scipy.io import loadmat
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
def burger(u,t,k,nu):
    u_hat = np.fft.fft(u)
    u_hat_x = 1j*k*u_hat
    u_hat_xx = -k**2*u_hat
    u_x = np.fft.ifft(u_hat_x)
    u_xx = np.fft.ifft(u_hat_xx)
    u_t = -u*u_x + nu*u_xx

    return u_t.real

class VBE():
    def __init__(self, nu=0.001, L_x=1, N_x=64):
        if N_x > 64:
            self.x_64 = np.linspace(0, L_x, 65)
            self.X_ = np.linspace(0,L_x,N_x+1)
        dx = L_x / N_x
        self.dx = dx
        self.N_x = N_x
        self.nu = nu

    def forward_ens(self, ens, u0_ens, dt=0.001, N_t=100):
        nu = self.nu
        dx = self.dx
        N_x = self.N_x
        u0_ens = u0_ens.A
        U_ens = np.zeros((ens, 64))
        k = 2*np.pi*np.fft.fftfreq(N_x, d=dx)
        L_t = dt * N_t
        T = np.linspace(0,L_t,N_t+1)

        for e in range(ens):
            u0 = u0_ens[e, :]
            if N_x > 64:
                u0_ = np.zeros(65)
                u0_[:64] = u0
                u0_[-1] = u0[0]
                interpolator = interp1d(self.x_64, u0_, kind='linear')
                u0 = interpolator(self.X_)[:-1]

            ut = odeint(burger, u0, T, args=(k,nu,))
            U_ens[e, :] = ut[-1, ::self.N_x//64]

        return U_ens

np.random.seed(0)

# --------------------- load data --------------------------
# data_dir = '../Data/'
# datafname = pjoin(data_dir, 'VBE_Data.npy')
# data = np.load(datafname)

path_abs = r"C:\Users\chenc\CodeProject\Discrete CGKN\VBE"
data = sp.io.loadmat(path_abs + "/Data/VBE_Data.mat")["output"]

# truth_train = data[:1000,:,:]
truth_test = data[-100:,:,:]
# obs_train = data[:1000,:,::16]
obs_test = data[-100:,:,::16]
icsdata = loadmat(path_abs + "/Data/VBE_DA_Init.mat") # Gaussian Process ICs
ics = icsdata['output']


# # if for tuning inflation and localization
# truthf = truth_train
# obsf = obs_train
# icsf = ics

# if for test
truthf = truth_test
obsf = obs_test
icsf = ics

# get truth
time_steps = 200
obs_freq_timestep = 10
eva_bg = int(0 * time_steps / obs_freq_timestep)
eva_ed = eva_bg + int(time_steps / obs_freq_timestep)

# get initial condition
zics_total = icsf

# -------------------- model parameters ---------------------
model_size = 64  # Nx

# ------------------- observation parameters ------------------
obs_density = 16
obs_error_var = 1e-4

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
iobsbeg = 8
iobsend = int(time_steps/obs_freq_timestep)

# eakf parameters
ensemble_size = 100
ens_mem_beg = 1
ens_mem_end = ens_mem_beg + ensemble_size
inflation_values = [1.0] # provide multiple values if for tuning
localization_values = [999] # provide multiple values if for tuning
ninf = len(inflation_values)
nloc = len(localization_values)
localize = 0

Ns = 100 # number of simulations
prior_mse = np.zeros((Ns, nobstime,ninf,nloc))
analy_mse = np.zeros((Ns, nobstime,ninf,nloc))
spread_mse = np.zeros((Ns, nobstime,ninf,nloc))
prior_err = np.zeros((Ns,ninf,nloc))
analy_err = np.zeros((Ns,ninf,nloc))
zeakf_prior = np.zeros((Ns, model_size, nobstime))
zeakf_analy = np.empty((Ns, model_size, nobstime))
prior_spread = np.empty((Ns, model_size, nobstime))
analy_spread = np.empty((Ns, model_size, nobstime))


t0 = time()
for ns in range(Ns):
    print(ns)
    ztruth = truthf[ns, eva_bg:eva_ed, :]
    zobs_total = obsf[ns, eva_bg:eva_ed, :]

    # ------------------ model parameters -----------------
    # if ns == 39 or ns == 67:
    #     model = VBE(N_x=512)
    # else:
    model = VBE(N_x=256)

    # ---------------------- assimilation -----------------------

    for iinf in range(ninf):
        inflation_value = inflation_values[iinf]
        # print('inflation:',inflation_value)

        for iloc in range(nloc):
            localization_value = localization_values[iloc]
            # print('localization:',localization_value)

            CMat = np.mat(construct_GC_2d(localization_value, model_size, obs_grids))
            zens = np.mat(zics_total[np.random.randint(200, size=ensemble_size), :])  # ensemble are drawn from ics set

            for iassim in range(0, nobstime):
                # print(iassim)

                # EnKF step
                obsstep = iassim * obs_freq_timestep + 1
                zens = np.mat(zens)
                zeakf_prior[ns, :, iassim] = np.mean(zens, axis=0)  # prior ensemble mean
                zobs = np.mat(zobs_total[iassim, :])

                # inflation RTPP
                ensmean = np.mean(zens, axis=0)
                ensp = zens - ensmean
                zens = ensmean + ensp * inflation_value

                prior_spread[ns, :, iassim] = np.std(zens, axis=0, ddof=1)

                # serial update
                zens = eakf(ensemble_size, nobsgrid, zens, Hk, obs_error_var, localize, CMat, zobs)

                # save analysis
                zeakf_analy[ns, :, iassim] = np.mean(zens, axis=0)

                # save analysis spread
                analy_spread[ns, :, iassim] = np.std(zens, axis=0, ddof=1)

                # ensemble model advance, but no advance model from the last obs
                if iassim < nobstime - 1:
                    zens = model.forward_ens(ensemble_size, zens, dt=0.01, N_t=obs_freq_timestep)

            zt = ztruth.T
            prior_mse[ns, :, iinf, iloc] = np.mean((zt - zeakf_prior[ns]) ** 2, axis=0)
            analy_mse[ns, :, iinf, iloc] = np.mean((zt - zeakf_analy[ns]) ** 2, axis=0)
            spread_mse[ns, :, iinf, iloc] = np.mean(analy_spread[ns] ** 2, axis=0)
            prior_err[ns, iinf, iloc] = np.mean(((zt - zeakf_prior[ns])[:, iobsbeg:]) ** 2)
            analy_err[ns, iinf, iloc] = np.mean(((zt - zeakf_analy[ns])[:, iobsbeg:]) ** 2)

t1 = time() - t0


# save = {
# 'mean_analy': zeakf_analy,
# 'mean_prior': zeakf_prior,
# 'spread_analy': analy_spread,
# 'spread_pior': prior_spread,
# 'mse_prior_series': prior_mse,
# 'mse_analy_series': analy_mse,
# 'mse_prior': prior_err,
# 'mse_analy': analy_err
# }
# np.savez('../Data/vbe_analy_GPICs.npz', **save)





# prior_err = np.mean(np.nan_to_num(prior_err, nan=999), axis=0)
# analy_err = np.mean(np.nan_to_num(analy_err, nan=999), axis=0)

# # uncomment these if for tuning inflation and localization
# minerr = np.min(prior_err)
# inds = np.where(prior_err == minerr)
# print('min prior error = {0:.6e}, inflation = {1:.3f}, localizaiton = {2:d}'.format(minerr, inflation_values[inds[0][0]], localization_values[inds[1][0]]))
# minerr = np.min(analy_err)
# inds = np.where(analy_err == minerr)
# ind = inds[0][0]
# print('min analy error = {0:.6e}, inflation = {1:.3f}, localizaiton = {2:d}'.format(minerr, inflation_values[inds[0][0]], localization_values[inds[1][0]]))

# uncomment these if for test
# print('prior mse = {0:.6e}, inflation = {1:.3f}, localizaiton = {2:d}'.format(prior_err[0,0], inflation_values[0], localization_values[0]))
# print('analy mse = {0:.6e}, inflation = {1:.3f}, localizaiton = {2:d}'.format(analy_err[0,0], inflation_values[0], localization_values[0]))


##########################################
############ Save Data ###################
##########################################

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



mean = zeakf_analy.transpose(0, 2, 1)
mean[:, 0, :] = zeakf_prior[:, :, 0]
mean[:, :, indices_u1] = test_u[:, :, indices_u1]
std = analy_spread.transpose(0, 2, 1)
std[:, 0, :] = prior_spread[:, :, 0]
std[:, :, indices_u1] = 0

nnF.mse_loss( test_u[:, 8:], torch.tensor(mean)[:, 8:] ).item()

# np.savez(r"C:\Users\chenc\CodeProject\Discrete CGKN\VBE\Data\VBE_EnKF.npz", mean=mean, std=std)
