import numpy as np
from construct_GC_2d import construct_GC_2d
from enkf import stochastic_enkf, eakf
from os.path import dirname, join as pjoin
from scipy.integrate import odeint
from scipy.interpolate import interp1d
from scipy.io import loadmat
from time import time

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
data_dir = '../Data/'
datafname = pjoin(data_dir, 'VBE_Data.npy')
data = np.load(datafname)
truth_train = data[:1000,:]
truth_test = data[-100:,:]
obs_train = data[:1000,::16]
obs_test = data[-100:,::16]
icsdata = loadmat('../Data/VBE_Init.mat') # Gaussian Process ICs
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
    
for ns in tqdm(range(Ns), desc="simulations"):    
    ztruth = truthf[ns, eva_bg:eva_ed, :]
    zobs_total = obsf[ns, eva_bg:eva_ed, :]
    
    # ------------------ model parameters -----------------
    if ns == 39 or ns == 67:
        model = VBE(N_x=512)
    else:
        model = VBE(N_x=256) 
        
    # model = VBE(N_x=256)

    # ---------------------- assimilation -----------------------
    for iinf in range(ninf):
        inflation_value = inflation_values[iinf]
        # print('inflation:',inflation_value)
        
        for iloc in range(nloc):
            localization_value = localization_values[iloc]
            # print('localization:',localization_value)
    
            CMat = np.mat(construct_GC_2d(localization_value, model_size, obs_grids))
            zens = np.mat(zics_total[np.random.randint(200, size=ensemble_size), :])  # ensemble are drawn from ics set
            # zens = np.mat(0.01 * np.random.randn(ensemble_size, model_size)) 

            t0 = time()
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

            t1 = time() - t0

            zt = ztruth.T
            prior_mse[ns, :, iinf, iloc] = np.mean((zt - zeakf_prior[ns]) ** 2, axis=0)
            analy_mse[ns, :, iinf, iloc] = np.mean((zt - zeakf_analy[ns]) ** 2, axis=0)
            spread_mse[ns, :, iinf, iloc] = np.mean(analy_spread[ns] ** 2, axis=0)
            prior_err[ns, iinf, iloc] = np.mean(((zt - zeakf_prior[ns])[:, iobsbeg:]) ** 2)
            analy_err[ns, iinf, iloc] = np.mean(((zt - zeakf_analy[ns])[:, iobsbeg:]) ** 2)

save = {
'mean_analy': zeakf_analy,
'mean_prior': zeakf_prior,
'spread_analy': analy_spread,
'spread_pior': prior_spread,
'mse_prior_series': prior_mse,
'mse_analy_series': analy_mse,
'mse_prior': prior_err,
'mse_analy': analy_err
}
np.savez('../Data/vbe_analy_GPICs.npz', **save)

prior_err = np.mean(np.nan_to_num(prior_err, nan=999), axis=0)
analy_err = np.mean(np.nan_to_num(analy_err, nan=999), axis=0)

# # uncomment these if for tuning inflation and localization
# minerr = np.min(prior_err)
# inds = np.where(prior_err == minerr)
# print('min prior error = {0:.6e}, inflation = {1:.3f}, localizaiton = {2:d}'.format(minerr, inflation_values[inds[0][0]], localization_values[inds[1][0]]))
# minerr = np.min(analy_err)
# inds = np.where(analy_err == minerr)
# ind = inds[0][0]
# print('min analy error = {0:.6e}, inflation = {1:.3f}, localizaiton = {2:d}'.format(minerr, inflation_values[inds[0][0]], localization_values[inds[1][0]]))

# uncomment these if for test
print('prior mse = {0:.6e}, inflation = {1:.3f}, localizaiton = {2:d}'.format(prior_err[0,0], inflation_values[0], localization_values[0]))
print('analy mse = {0:.6e}, inflation = {1:.3f}, localizaiton = {2:d}'.format(analy_err[0,0], inflation_values[0], localization_values[0]))