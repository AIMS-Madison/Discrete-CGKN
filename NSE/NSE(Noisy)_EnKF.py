import numpy as np
from os.path import dirname, join as pjoin
from scipy.interpolate import RegularGridInterpolator
from scipy.fft import rfftfreq, fftfreq, irfft2, rfft2
from time import time
from tqdm import tqdm


def construct_GC_2d_general(cut, mlocs, ylocs):
    """
    Construct the Gaspari and Cohn localization matrix for a 2D field.

    Parameters:
        cut (float): Localization cutoff distance.
        mlocs (list of tuples): 2D coordinates of the model states [(x1, y1), (x2, y2), ...].
        ylocs (list of tuples): 2D coordinates of the observations [(x1, y1), (x2, y2), ...].

    Returns:
        np.ndarray: Localization matrix of shape (len(ylocs), len(mlocs)).
    """
    nobs = len(ylocs)
    nstates = len(mlocs)
    V = np.zeros((nobs, nstates))
    K = int(np.sqrt(len(mlocs)))

    for iobs, yloc in enumerate(ylocs):
        for imodel, mloc in enumerate(mlocs):
            # Compute Euclidean distance
            dist = np.linalg.norm((np.array(mloc) - np.array(yloc) + K // 2) % K - K // 2)
            r = dist / (0.5 * cut)

            if dist >= cut:
                V[iobs, imodel] = 0.0
            elif 0.5 * cut <= dist < cut:
                V[iobs, imodel] = (
                        r ** 5 / 12.0 - r ** 4 / 2.0 + r ** 3 * 5.0 / 8.0 + r ** 2 * 5.0 / 3.0 - 5.0 * r + 4.0 - 2.0 / (
                            3.0 * r)
                )
            else:
                V[iobs, imodel] = (
                        -r ** 5 * 0.25 + r ** 4 / 2.0 + r ** 3 * 5.0 / 8.0 - r ** 2 * 5.0 / 3.0 + 1.0
                )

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

def vor2vel(omega, kx, ky, wavenumbers_norm):
    """
    Recover velocity components (u, v) from vorticity (omega).
    """
    omega_hat = rfft2(omega)
    psi_hat = omega_hat / (wavenumbers_norm ** 2)
    psi_hat[0, 0] = 0.0  # Set mean of stream function to 0
    u_hat = 1j * ky * psi_hat
    v_hat = -1j * kx * psi_hat
    u = irfft2(u_hat)
    v = irfft2(v_hat)
    return u, v

class NSE:
    def __init__(self, N_POINTS_Y=64, ASPECT_RATIO=1., KINEMATIC_VISCOSITY=1.0 / 10000.0, TIME_STEP_LENGTH=0.001,
                 FORCING_WAVENUMBER=8, FORCING_SCALE=100.0):
        # Calculations for dimensions and intervals
        n_points_x = int(ASPECT_RATIO * N_POINTS_Y)
        x_extent = n_points_x / N_POINTS_Y - 1.0e-7
        x_interval = np.linspace(0.0, x_extent, n_points_x)
        y_interval = np.linspace(0.0, 1.0, N_POINTS_Y)

        coordinates_x, coordinates_y = np.meshgrid(x_interval, y_interval)

        wavenumbers_1d_x = rfftfreq(n_points_x) * n_points_x
        wavenumbers_1d_y = fftfreq(N_POINTS_Y) * N_POINTS_Y
        n_fft_points_x = len(wavenumbers_1d_x)
        n_fft_points_y = len(wavenumbers_1d_y)

        kx, ky = np.meshgrid(wavenumbers_1d_x, wavenumbers_1d_y)
        wavenumbers_norm = np.sqrt(kx ** 2 + ky ** 2)

        decay = np.exp(-TIME_STEP_LENGTH * KINEMATIC_VISCOSITY * wavenumbers_norm ** 2)
        wavenumbers_norm[wavenumbers_norm == 0] = 1.0
        normalized_wavenumbers_x = kx / wavenumbers_norm
        normalized_wavenumbers_y = ky / wavenumbers_norm

        force_x = FORCING_SCALE * np.sin(FORCING_WAVENUMBER * np.pi * coordinates_y)

        # Preallocate arrays
        backtraced_coordinates_x = np.zeros((n_points_x, N_POINTS_Y), dtype=np.float32)
        backtraced_coordinates_y = np.zeros((n_points_x, N_POINTS_Y), dtype=np.float32)
        velocity_x = np.zeros((n_points_x, N_POINTS_Y), dtype=np.float32)
        velocity_y = np.zeros((n_points_x, N_POINTS_Y), dtype=np.float32)
        velocity_x_prev = np.zeros((n_points_x, N_POINTS_Y), dtype=np.float32)
        velocity_y_prev = np.zeros((n_points_x, N_POINTS_Y), dtype=np.float32)
        velocity_x_fft = np.zeros((n_fft_points_x, n_fft_points_y), dtype=np.complex64)
        velocity_y_fft = np.zeros((n_fft_points_x, n_fft_points_y), dtype=np.complex64)
        pressure_fft = np.zeros((n_fft_points_x, n_fft_points_y), dtype=np.complex64)
        d_u_d_y_fft = np.zeros((n_fft_points_x, n_fft_points_y), dtype=np.complex64)
        d_v_d_x_fft = np.zeros((n_fft_points_x, n_fft_points_y), dtype=np.complex64)
        curl_fft = np.zeros((n_fft_points_x, n_fft_points_y), dtype=np.complex64)
        culr = np.zeros((n_points_x, N_POINTS_Y), dtype=np.float32)

        # Interpolator
        velocity_interp = RegularGridInterpolator((x_interval, y_interval), velocity_x, method='linear',
                                                  bounds_error=False, fill_value=None)

        self.n_points_x = n_points_x
        self.N_POINTS_Y = N_POINTS_Y
        self.x_extent = x_extent
        self.coordinates_x = coordinates_x
        self.coordinates_y = coordinates_y
        self.kx = kx
        self.ky = ky
        self.wavenumbers_norm = wavenumbers_norm
        self.normalized_wavenumbers_x = normalized_wavenumbers_x
        self.normalized_wavenumbers_y = normalized_wavenumbers_y
        self.force_x = force_x
        self.decay = decay
        self.velocity_x_prev = velocity_x_prev
        self.velocity_y_prev = velocity_y_prev
        self.TIME_STEP_LENGTH = TIME_STEP_LENGTH
        self.velocity_interp = velocity_interp

    def forward(self, velocity_x_prev=None, velocity_y_prev=None, N_TIME_STEPS=10000, RECORD_TIME_STEPS=1000):
        N_POINTS_Y = self.N_POINTS_Y
        n_points_x = self.n_points_x
        force_x = self.force_x
        TIME_STEP_LENGTH = self.TIME_STEP_LENGTH
        coordinates_x = self.coordinates_x
        coordinates_y = self.coordinates_y
        x_extent = self.x_extent
        decay = self.decay
        normalized_wavenumbers_x = self.normalized_wavenumbers_x
        normalized_wavenumbers_y = self.normalized_wavenumbers_y
        kx = self.kx
        ky = self.ky
        velocity_interp = self.velocity_interp
        if velocity_x_prev is None:
            velocity_x_prev = self.velocity_x_prev
        if velocity_y_prev is None:
            velocity_y_prev = self.velocity_y_prev

        curl_history = np.zeros((RECORD_TIME_STEPS, n_points_x, N_POINTS_Y), dtype=np.float32)
        # Timestepping
        for iter in tqdm(range(1, N_TIME_STEPS + 1), desc="Timestepping"):
            # Apply the forces
            velocity_x_prev += force_x * TIME_STEP_LENGTH

            # Self-Advection by backtracing and interpolation
            backtraced_coordinates_x = (coordinates_x - TIME_STEP_LENGTH * velocity_x_prev) % x_extent
            backtraced_coordinates_y = (coordinates_y - TIME_STEP_LENGTH * velocity_y_prev) % 1.0
            backtraced_coordinates_x[backtraced_coordinates_x == 0] = 1
            backtraced_coordinates_y[backtraced_coordinates_y == 0] = 1
            velocity_interp.values = velocity_x_prev
            velocity_x = velocity_interp((backtraced_coordinates_y, backtraced_coordinates_x))
            velocity_interp.values = velocity_y_prev
            velocity_y = velocity_interp((backtraced_coordinates_y, backtraced_coordinates_x))

            # Subtract the mean velocities to stabilize
            velocity_x -= np.mean(velocity_x)
            velocity_y -= np.mean(velocity_y)

            # Transform into Fourier domain and diffuse
            velocity_x_fft = rfft2(velocity_x)
            velocity_y_fft = rfft2(velocity_y)

            # Diffuse by low-pass filtering
            velocity_x_fft *= decay
            velocity_y_fft *= decay

            # Compute the Pseudo-Pressure by Divergence in Fourier Domain
            pressure_fft = velocity_x_fft * normalized_wavenumbers_x + velocity_y_fft * normalized_wavenumbers_y

            # Project the velocities to be incompressible
            velocity_x_fft -= pressure_fft * normalized_wavenumbers_x
            velocity_y_fft -= pressure_fft * normalized_wavenumbers_y

            # Transform back into spatial domain
            velocity_x = irfft2(velocity_x_fft)
            velocity_y = irfft2(velocity_y_fft)

            # Stabilize by subtracting the mean velocities
            velocity_x -= np.mean(velocity_x)
            velocity_y -= np.mean(velocity_y)

            # Advance in time
            velocity_x_prev = velocity_x
            velocity_y_prev = velocity_y

            # Visualize
            d_u_d_y_fft = 1j * ky * velocity_x_fft
            d_v_d_x_fft = 1j * kx * velocity_y_fft
            curl_fft = d_v_d_x_fft - d_u_d_y_fft
            curl = irfft2(curl_fft)

            if iter % (N_TIME_STEPS // RECORD_TIME_STEPS) == 0:
                idx = iter // (N_TIME_STEPS // RECORD_TIME_STEPS)
                # Adjust curl recording based on the exact requirements
                curl_history[idx - 1, :, :] = curl
        return curl_history

    def forward_ens(self, ens, curl_ens, N_TIME_STEPS=10):
        N_POINTS_Y = self.N_POINTS_Y
        n_points_x = self.n_points_x
        force_x = self.force_x
        TIME_STEP_LENGTH = self.TIME_STEP_LENGTH
        coordinates_x = self.coordinates_x
        coordinates_y = self.coordinates_y
        x_extent = self.x_extent
        decay = self.decay
        wavenumbers_norm = self.wavenumbers_norm
        normalized_wavenumbers_x = self.normalized_wavenumbers_x
        normalized_wavenumbers_y = self.normalized_wavenumbers_y
        kx = self.kx
        ky = self.ky
        velocity_interp = self.velocity_interp

        # Timestepping
        for e in range(ens):
            velocity_x_prev, velocity_y_prev = vor2vel(curl_ens[e, :, :], kx, ky, wavenumbers_norm)
            for n in range(N_TIME_STEPS):
                # Apply the forces
                velocity_x_prev += force_x * TIME_STEP_LENGTH

                # Self-Advection by backtracing and interpolation
                backtraced_coordinates_x = (coordinates_x - TIME_STEP_LENGTH * velocity_x_prev) % x_extent
                backtraced_coordinates_y = (coordinates_y - TIME_STEP_LENGTH * velocity_y_prev) % 1.0
                backtraced_coordinates_x[backtraced_coordinates_x == 0] = 1
                backtraced_coordinates_y[backtraced_coordinates_y == 0] = 1
                velocity_interp.values = velocity_x_prev
                velocity_x = velocity_interp((backtraced_coordinates_y, backtraced_coordinates_x))
                velocity_interp.values = velocity_y_prev
                velocity_y = velocity_interp((backtraced_coordinates_y, backtraced_coordinates_x))

                # Subtract the mean velocities to stabilize
                velocity_x -= np.mean(velocity_x)
                velocity_y -= np.mean(velocity_y)

                # Transform into Fourier domain and diffuse
                velocity_x_fft = rfft2(velocity_x)
                velocity_y_fft = rfft2(velocity_y)

                # Diffuse by low-pass filtering
                velocity_x_fft *= decay
                velocity_y_fft *= decay

                # Compute the Pseudo-Pressure by Divergence in Fourier Domain
                pressure_fft = velocity_x_fft * normalized_wavenumbers_x + velocity_y_fft * normalized_wavenumbers_y

                # Project the velocities to be incompressible
                velocity_x_fft -= pressure_fft * normalized_wavenumbers_x
                velocity_y_fft -= pressure_fft * normalized_wavenumbers_y

                # Transform back into spatial domain
                velocity_x = irfft2(velocity_x_fft)
                velocity_y = irfft2(velocity_y_fft)

                # Stabilize by subtracting the mean velocities
                velocity_x -= np.mean(velocity_x)
                velocity_y -= np.mean(velocity_y)

                # Advance in time
                velocity_x_prev = velocity_x
                velocity_y_prev = velocity_y

            # Visualize
            d_u_d_y_fft = 1j * ky * velocity_x_fft
            d_v_d_x_fft = 1j * kx * velocity_y_fft
            curl_fft = d_v_d_x_fft - d_u_d_y_fft
            curl = irfft2(curl_fft)
            curl_ens[e, :, :] = curl

        return curl_ens


np.random.seed(0)

# --------------------- load data --------------------------
# data_dir = '../Data/'
# datafname = pjoin(data_dir, 'NSE_Data(Noisy).npy')
# data = np.load(datafname)

path_abs = r"C:\Users\chenc\CodeProject\Discrete CGKN\NSE"
data = np.load(path_abs + "/Data/NSE_Data(Noisy).npy")
data = np.transpose(data, axes=(0, 2, 1))
# truth_train = data[:80000,:,:]
truth_test = data[-20000:, :, :]
# obs_train = data[:80000,::8, ::8]
obs_test = data[-20000:, ::8, ::8]
ics = data[:80000, :, :]

# # if for tuning inflation and localization
# truthf = truth_train
# obsf = obs_train
# icsf = ics

# if for test
truthf = truth_test
obsf = obs_test
icsf = ics

# get truth
time_steps = 200000
obs_freq_timestep = 10
obsdens = 8
eva_bg = int(0 * time_steps / obs_freq_timestep)
eva_ed = eva_bg + int(time_steps / obs_freq_timestep)
ztruth = truthf[eva_bg:eva_ed, :]
print('truth size:', ztruth.shape)
ztruth = ztruth.reshape((eva_ed - eva_bg, -1))

# get initial condition
zics_total = icsf
n_ics = zics_total.shape[0]
print('ics size:', zics_total.shape)

# get observation
zobs_total = obsf[eva_bg:eva_ed, :]
print('obs size:', zobs_total.shape)
zobs_total = zobs_total.reshape((eva_ed - eva_bg, -1))

# ------------------ model parameters -----------------
Nx = 64
nse = NSE(N_POINTS_Y=Nx, TIME_STEP_LENGTH=0.001)
model_size = Nx * Nx
mlocs = [(ix, iy) for iy in range(Nx) for ix in range(Nx)]

# ------------------- observation parameters ------------------
obs_density = 8
obs_error_var = 2.5

# regular temporal / sptial obs
model_grids = np.arange(0, model_size)
obs_grids = []
ylocs = []
for k in range(8):
    obs_grids += model_grids[k * 8 * 64:k * 8 * 64 + 64:8].tolist()
    ylocs += mlocs[k * 8 * 64:k * 8 * 64 + 64:8]
obs_grids = np.array(obs_grids)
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
iobsbeg = 500
iobsend = int(time_steps / obs_freq_timestep)

# eakf parameters
ensemble_size = 100
ens_mem_beg = 0
ens_mem_end = ens_mem_beg + ensemble_size
inflation_values = [1.1]  # provide multiple values if for tuning
localization_values = [8]  # provide multiple values if for tuning
ninf = len(inflation_values)
nloc = len(localization_values)
localize = 1

# ---------------------- assimilation -----------------------
prior_mse = np.zeros((nobstime, ninf, nloc))
analy_mse = np.zeros((nobstime, ninf, nloc))
spread_mse = np.zeros((nobstime, ninf, nloc))
prior_err = np.zeros((ninf, nloc))
analy_err = np.zeros((ninf, nloc))

for iinf in range(ninf):
    inflation_value = inflation_values[iinf]
    print('inflation:', inflation_value)

    for iloc in range(nloc):
        localization_value = localization_values[iloc]
        print('localization:', localization_value)

        CMat = np.mat(construct_GC_2d_general(localization_value, mlocs, ylocs))
        zens = np.mat(zics_total[np.random.randint(n_ics, size=ensemble_size), :, :].reshape(
            (ensemble_size, -1)))  # ensemble are drawn from ics set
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
            analy_spread[:, iassim] = np.std(zens, axis=0, ddof=1)

            # ensemble model advance, but no advance model from the last obs
            if iassim < nobstime - 1:
                zens = nse.forward_ens(ensemble_size, zens.A.reshape((ensemble_size, Nx, Nx)), obs_freq_timestep)
                zens = zens.reshape((ensemble_size, -1))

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
# np.savez('../Data/nse_analy1.npz', **save)

# prior_err = np.nan_to_num(prior_err, nan=999)
# analy_err = np.nan_to_num(analy_err, nan=999)

# # uncomment these if for tuning inflation and localization
# minerr = np.min(prior_err)
# inds = np.where(prior_err == minerr)
# print('min prior mse = {0:.6e}, inflation = {1:.3f}, localizaiton = {2:d}'.format(minerr, inflation_values[inds[0][0]], localization_values[inds[1][0]]))
# minerr = np.min(analy_err)
# inds = np.where(analy_err == minerr)
# ind = inds[0][0]
# print('min analy mse = {0:.6e}, inflation = {1:.3f}, localizaiton = {2:d}'.format(minerr, inflation_values[inds[0][0]], localization_values[inds[1][0]]))

# # uncomment these if for test
# print('prior time mean mse = {0:.6e}, inflation = {1:.3f}, localizaiton = {2:d}'.format(prior_err[0, 0],
#                                                                                         inflation_values[0],
#                                                                                         localization_values[0]))
# print('analy time mean mse = {0:.6e}, inflation = {1:.3f}, localizaiton = {2:d}'.format(analy_err[0, 0],
#                                                                                         inflation_values[0],
#                                                                                         localization_values[0]))
# print('prior mse = {0:.6e}, inflation = {1:.3f}, localizaiton = {2:d}'.format(
#     np.mean(((zt - zeakf_prior)[:, iobsbeg:]) ** 2), inflation_values[0], localization_values[0]))
# print('analy mse = {0:.6e}, inflation = {1:.3f}, localizaiton = {2:d}'.format(
#     np.mean(((zt - zeakf_analy)[:, iobsbeg:]) ** 2), inflation_values[0], localization_values[0]))

############################################################
####################### Save Data ##########################
############################################################
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as nnF
import time

path_abs = r"C:\Users\chenc\CodeProject\Discrete CGKN\NSE"
device = "cuda:0"
torch.manual_seed(0)
np.random.seed(0)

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

class Normalizer:
    def __init__(self, x, eps=1e-9):
        # x is in the shape tensor (N, x, y)
        self.mean = torch.mean(x, dim=0)
        self.std = torch.std(x, dim=0)
        self.eps = eps

    def encode(self, x):
        return (x - self.mean.to(x.device)) / (self.std.to(x.device) + self.eps)

    def decode(self, x):
        return x*(self.std.to(x.device) + self.eps) + self.mean.to(x.device)
normalizer = Normalizer(train_u_original)
train_u = normalizer.encode(train_u_original)
test_u = normalizer.encode(test_u_original)
train_u1 = train_u[:, indices_gridx_u1, indices_gridy_u1]
train_u2 = train_u[:, indices_gridx_u2, indices_gridy_u2]
test_u1 = test_u[:, indices_gridx_u1, indices_gridy_u1]
test_u2 = test_u[:, indices_gridx_u2, indices_gridy_u2]




mean = zeakf_analy.T.reshape(-1, 64, 64).transpose(0, 2, 1)
std = analy_spread.T.reshape(-1, 64, 64).transpose(0, 2, 1)
nnF.mse_loss(test_u_original, torch.tensor(mean))
# np.savez(path_abs + "/Data/NSE(Noisy)_EnKF.npz", mean=mean, std=std)
