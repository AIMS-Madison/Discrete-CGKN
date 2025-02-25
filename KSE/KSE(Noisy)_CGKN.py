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


############################################################
################# CGKN: AutoEncoder + CGN  #################
############################################################

class AutoEncoder(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(input_size, 100), nn.SiLU(),
                                     nn.Linear(100, 50), nn.SiLU(),
                                     nn.Linear(50, 20), nn.SiLU(),
                                     nn.Linear(20, hidden_size))

        self.decoder = nn.Sequential(nn.Linear(hidden_size, 20), nn.SiLU(),
                                     nn.Linear(20, 50), nn.SiLU(),
                                     nn.Linear(50, 100), nn.SiLU(),
                                     nn.Linear(100, input_size))
class CGN(nn.Module):
    def __init__(self, dim_u1, dim_z):
        super().__init__()
        self.input_size = dim_u1
        self.f1_size = (dim_u1, 1)
        self.g1_size = (dim_u1, dim_z)
        self.f2_size = (dim_z, 1)
        self.g2_size = (dim_z, dim_z)
        self.output_size = np.prod(self.f1_size) + np.prod(self.g1_size) + np.prod(self.f2_size) + np.prod(self.g2_size)
        self.net = nn.Sequential(nn.Linear(self.input_size, 32), nn.SiLU(),
                                 nn.Linear(32, 64), nn.SiLU(),
                                 nn.Linear(64, 64), nn.SiLU(),
                                 nn.Linear(64, 128), nn.SiLU(),
                                 nn.Linear(128, 64), nn.SiLU(),
                                 nn.Linear(64, 64), nn.SiLU(),
                                 nn.Linear(64, 32), nn.SiLU(),
                                 nn.Linear(32, self.output_size))
    def forward(self, x):
        batch_size = x.shape[0]
        out = self.net(x)
        f1 = out[:, :np.prod(self.f1_size)].reshape(batch_size, *self.f1_size)
        g1 = out[:, np.prod(self.f1_size):np.prod(self.f1_size)+np.prod(self.g1_size)].reshape(batch_size, *self.g1_size)
        f2 = out[:, np.prod(self.f1_size)+np.prod(self.g1_size):np.prod(self.f1_size)+np.prod(self.g1_size)+np.prod(self.f2_size)].reshape(batch_size, *self.f2_size)
        g2 = out[:, np.prod(self.f1_size)+np.prod(self.g1_size)+np.prod(self.f2_size):].reshape(batch_size, *self.g2_size)
        return [f1, g1, f2, g2]
class CGKN(nn.Module):
    def __init__(self, autoencoder, cgn):
        super().__init__()
        self.autoencoder = autoencoder
        self.cgn = cgn

    def forward(self, u_extended):
        # Matrix Form Computation
        dim_u1 = self.cgn.input_size
        u1 = u_extended[:, :dim_u1]
        z = u_extended[:, dim_u1:]
        f1, g1, f2, g2 = self.cgn(u1)
        z = z.unsqueeze(-1)
        u1_pred = f1 + g1@z
        z_pred = f2 + g2@z
        return torch.cat([u1_pred.squeeze(-1), z_pred.squeeze(-1)], dim=-1)


########################################################
################# Train cgkn (Stage1)  #################
########################################################
dim_u1 = len(indices_u1)
dim_u2 = len(indices_u2)
dim_z = 12


# Stage1: Train cgkn with loss_forecast + loss_ae + loss_forecast_z
epochs = 10000
batch_size = 500
train_tensor = torch.utils.data.TensorDataset(train_u[:-1], train_u[1:])
train_loader = torch.utils.data.DataLoader(train_tensor, shuffle=True, batch_size=batch_size)
train_num_batches = len(train_loader)
Niters = epochs * train_num_batches
train_loss_forecast_history = []
train_loss_ae_history = []
train_loss_forecast_z_history = []

autoencoder = AutoEncoder(dim_u2, dim_z).to(device)
cgn = CGN(dim_u1, dim_z).to(device)
cgkn = CGKN(autoencoder, cgn).to(device)
optimizer = torch.optim.Adam(cgkn.parameters(), lr=1e-3)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=Niters)
"""
for ep in range(1, epochs+1):
    start_time = time.time()

    train_loss_forecast = 0.
    train_loss_ae = 0.
    train_loss_forecast_z = 0.
    for u, u_next in train_loader:
        u, u_next = u.to(device), u_next.to(device)

        # AutoEncoder
        z = cgkn.autoencoder.encoder(u[:, indices_u2])
        u2_ae = cgkn.autoencoder.decoder(z)
        loss_ae = nnF.mse_loss(u[:, indices_u2], u2_ae)

        #  State Forecast
        u_extended = torch.cat([u[:, indices_u1], z], dim=-1)
        u_extended_pred = cgkn(u_extended)
        u2_pred = cgkn.autoencoder.decoder(u_extended_pred[:, dim_u1:])
        u_pred = torch.zeros_like(u_next)
        u_pred[:, indices_u1] = u_extended_pred[:, :dim_u1]
        u_pred[:, indices_u2] = u2_pred
        loss_forecast = nnF.mse_loss(u_next, u_pred)

        z_next = cgkn.autoencoder.encoder(u_next[:, indices_u2])
        loss_forecast_z = nnF.mse_loss(z_next, u_extended_pred[:, dim_u1:])

        loss_total = loss_forecast + loss_ae + loss_forecast_z
        loss_total.backward()
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

        train_loss_forecast += loss_forecast.item()
        train_loss_ae += loss_ae.item()
        train_loss_forecast_z += loss_forecast_z.item()
    train_loss_forecast /= train_num_batches
    train_loss_ae /= train_num_batches
    train_loss_forecast_z /= train_num_batches
    train_loss_forecast_history.append(train_loss_forecast)
    train_loss_ae_history.append(train_loss_ae)
    train_loss_forecast_z_history.append(train_loss_forecast_z)

    end_time = time.time()
    print("ep", ep,
          " time:", round(end_time - start_time, 4),
          " loss fore:", round(train_loss_forecast, 4),
          " loss ae:", round(train_loss_ae, 4),
          " loss fore z:", round(train_loss_forecast_z, 4))
"""

# torch.save(cgkn, path_abs + r"/Models/Model_CGKN/KSE_CGKN_dimz12_stage1.pt")
# np.save(path_abs + r"/Models/Model_CGKN/KSE_CGKN_dimz12_train_loss_forecast_history_stage1.npy", train_loss_forecast_history)
# np.save(path_abs + r"/Models/Model_CGKN/KSE_CGKN_dimz12_train_loss_ae_history_stage1.npy", train_loss_ae_history)
# np.save(path_abs + r"/Models/Model_CGKN/KSE_CGKN_dimz12_train_loss_forecast_z_history_stage1.npy", train_loss_forecast_z_history)

cgkn = torch.load(path_abs + r"/Models/Model_CGKN/KSE_CGKN_dimz12_stage1.pt").to(device)


# # Model Diagnosis in Physical Space
# cgkn.to("cpu")
# with torch.no_grad():
#     train_z = cgkn.autoencoder.encoder(train_u[:, indices_u2])
# train_u_extended = torch.cat([train_u[:, indices_u1], train_z], dim=-1)
# with torch.no_grad():
#     train_u_extended_pred = cgkn(train_u_extended)
#     train_u2_pred = cgkn.autoencoder.decoder(train_u_extended_pred[:, dim_u1:])
# train_u_pred = torch.zeros_like(train_u)
# train_u_pred[:, indices_u1] = train_u_extended_pred[:, :dim_u1]
# train_u_pred[:, indices_u2] = train_u2_pred
# nnF.mse_loss(train_u[1:], train_u_pred[:-1])
# cgkn.to(device)



#################################################################
################# Noise Coefficient & CGFilter  #################
#################################################################
cgkn.to("cpu")
with torch.no_grad():
    train_z = cgkn.autoencoder.encoder(train_u[:, indices_u2])
train_u_extended = torch.cat([train_u[:, indices_u1], train_z], dim=-1)
with torch.no_grad():
    train_u_extended_pred = cgkn(train_u_extended)
sigma_hat = torch.sqrt( torch.mean( (train_u_extended[1:] - train_u_extended_pred[:-1])**2, dim=0 ) )
sigma_hat[dim_u1:] = 0.1 # sigma2 is set manually
cgkn.to(device)


def CGFilter(cgkn, sigma, u1, mu0, R0):
    # u1: (t, x, 1)
    # mu0: (x, 1)
    # R0: (x, x)
    device = u1.device
    Nt = u1.shape[0]
    dim_u1 = u1.shape[1]
    dim_z = mu0.shape[0]
    s1, s2 = torch.diag(sigma[:dim_u1]), torch.diag(sigma[dim_u1:])
    mu_pred = torch.zeros((Nt, dim_z, 1)).to(device)
    R_pred = torch.zeros((Nt, dim_z, dim_z)).to(device)
    mu_pred[0] = mu0
    R_pred[0] = R0
    for n in range(1, Nt):
        f1, g1, f2, g2 = [e.squeeze(0) for e in cgkn.cgn(u1[n-1].T)]
        mu1 = f2 + g2@mu0 + g2@R0@g1.T@torch.inverse(s1@s1.T+g1@R0@g1.T)@(u1[n]-f1-g1@mu0)
        R1 = g2@R0@g2.T + s2@s2.T - g2@R0@g1.T@torch.inverse(s1@s1.T+g1@R0@g1.T)@g1@R0@g2.T
        mu_pred[n] = mu1
        R_pred[n] = R1
        mu0 = mu1
        R0 = R1
    return (mu_pred, R_pred)


########################################################
################# Train cgkn (Stage2)  #################
########################################################

# Stage 2: Train cgkn with loss_forecast + loss_da + loss_ae + loss_forecast_z
short_steps = 2
long_steps = 1000
cut_point = 5

Niters = 10000
train_batch_size = 500
train_loss_forecast_history = []
train_loss_da_history = []
train_loss_ae_history = []
train_loss_forecast_z_history = []
# Re-initialize Model
autoencoder = AutoEncoder(dim_u2, dim_z).to(device)
cgn = CGN(dim_u1, dim_z).to(device)
cgkn = CGKN(autoencoder, cgn).to(device)
optimizer = torch.optim.Adam(cgkn.parameters(), lr=1e-3)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=Niters)
"""
for itr in range(1, Niters+1):
    start_time = time.time()

    head_indices_short = torch.from_numpy(np.random.choice(Ntrain-short_steps+1, size=train_batch_size, replace=False))
    u_short = torch.stack([train_u[idx:idx + short_steps] for idx in head_indices_short], dim=1).to(device)
    # AutoEncoder
    z_short = cgkn.autoencoder.encoder(u_short[:, :, indices_u2])
    u2_ae_short = cgkn.autoencoder.decoder(z_short)
    loss_ae = nnF.mse_loss(u_short[:, :, indices_u2], u2_ae_short)

    # State Prediction
    u_extended0_short = torch.cat([u_short[0, :, indices_u1], z_short[0]], dim=-1)
    u_extended_pred_short = torch.zeros(short_steps, train_batch_size, dim_u1+dim_z).to(device)
    u_extended_pred_short[0] = u_extended0_short
    for n in range(1, short_steps):
        u_extended1_short = cgkn(u_extended0_short)
        u_extended_pred_short[n] = u_extended1_short
        u_extended0_short = u_extended1_short
    loss_forecast_z = nnF.mse_loss(z_short, u_extended_pred_short[:, :, dim_u1:])

    u2_pred_short = cgkn.autoencoder.decoder(u_extended_pred_short[:, :, dim_u1:])
    u_pred_short = torch.zeros_like(u_short)
    u_pred_short[:, :, indices_u1] = u_extended_pred_short[:, :, :dim_u1]
    u_pred_short[:, :, indices_u2] = u2_pred_short
    loss_forecast = nnF.mse_loss(u_short, u_pred_short)

    # DA
    head_idx_long = torch.from_numpy( np.random.choice(Ntrain-long_steps+1, size=1, replace=False) )
    u_long = train_u[head_idx_long:head_idx_long + long_steps].to(device)
    mu_z_pred_long = CGFilter(cgkn, sigma_hat.to(device), u_long[:, indices_u1].unsqueeze(-1), mu0=torch.zeros(dim_z, 1).to(device), R0=0.01*torch.eye(dim_z).to(device))[0].squeeze(-1)
    mu_pred_long = cgkn.autoencoder.decoder(mu_z_pred_long[cut_point:])
    loss_da = nnF.mse_loss(u_long[cut_point:, indices_u2], mu_pred_long)

    loss_total = loss_forecast + loss_da + loss_ae + loss_forecast_z
    if torch.isnan(loss_total):
        print(itr, "nan")
        continue
    loss_total.backward()
    optimizer.step()
    scheduler.step()
    optimizer.zero_grad()

    train_loss_forecast_history.append(loss_forecast.item())
    train_loss_da_history.append(loss_da.item())
    train_loss_ae_history.append(loss_ae.item())
    train_loss_forecast_z_history.append(loss_forecast_z.item())

    end_time = time.time()
    print("itr", itr,
          " time:", round(end_time-start_time, 4),
          " loss fore:", round(loss_forecast.item(), 4),
          " loss da:", round(loss_da.item(),4),
          " loss ae:", round(loss_ae.item(),4),
          " loss fore z:", round(loss_forecast_z.item(), 4))
"""

# torch.save(cgkn, path_abs + r"/Models/Model_CGKN/KSE_CGKN_dimz12_stage2(FromScratch).pt")
# np.save(path_abs + r"/Models/Model_CGKN/KSE_CGKN_dimz12_train_loss_forecast_history_stage2(FromScratch).npy", train_loss_forecast_history)
# np.save(path_abs + r"/Models/Model_CGKN/KSE_CGKN_dimz12_train_loss_da_history_stage2(FromScratch).npy", train_loss_da_history)
# np.save(path_abs + r"/Models/Model_CGKN/KSE_CGKN_dimz12_train_loss_ae_history_stage2(FromScratch).npy", train_loss_ae_history)
# np.save(path_abs + r"/Models/Model_CGKN/KSE_CGKN_dimz12_train_loss_forecast_z_history_stage2(FromScratch).npy", train_loss_forecast_z_history)

cgkn = torch.load(path_abs + r"/Models/Model_CGKN/KSE_CGKN_dimz12_stage2.pt").to(device)


#####################################################################################
################# DA Uncertainty Quantification via Residual Analysis ###############
#####################################################################################

# Data Assimilation of Train Data
with torch.no_grad():
    train_mu_z_pred, train_R_z_pred = CGFilter(cgkn,
                                               sigma_hat.to(device),
                                               train_u[:, indices_u1].unsqueeze(-1).to(device),
                                               torch.zeros(dim_z, 1).to(device),
                                               0.01 * torch.eye(dim_z).to(device))
    train_mu_pred = cgkn.autoencoder.decoder(train_mu_z_pred.squeeze(-1)).cpu()

del train_mu_z_pred, train_R_z_pred
gc.collect()
torch.cuda.empty_cache()

# Target Variable: Residual (std of posterior mean)
train_mu_std = torch.abs(train_u[cut_point:, indices_u2] - train_mu_pred[cut_point:])

class UncertaintyNet(nn.Module):
    def __init__(self, dim_u1, dim_u2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim_u1, 16), nn.SiLU(),
                                 nn.Linear(16, 32), nn.SiLU(),
                                 nn.Linear(32, 32), nn.SiLU(),
                                 nn.Linear(32, 16), nn.SiLU(),
                                 nn.Linear(16, dim_u2))

    def forward(self, x):
        out = self.net(x)
        return out

epochs = 1000
train_batch_size = 500
train_tensor = torch.utils.data.TensorDataset(train_u[cut_point:, indices_u1], train_mu_std)
train_loader = torch.utils.data.DataLoader(train_tensor, shuffle=True, batch_size=train_batch_size)
train_num_batches = len(train_loader)
Niters = epochs * train_num_batches
train_loss_uncertainty_history = []

uncertainty_net = UncertaintyNet(dim_u1, dim_u2).to(device)
optimizer = torch.optim.Adam(uncertainty_net.parameters(), lr=1e-3)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=Niters)
for ep in range(1, epochs+1):
    start_time = time.time()
    train_loss_uncertainty = 0.
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        out = uncertainty_net(x)
        loss = nnF.mse_loss(y, out)
        loss.backward()
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        train_loss_uncertainty += loss.item()
    train_loss_uncertainty /= train_num_batches
    train_loss_uncertainty_history.append(train_loss_uncertainty)
    end_time = time.time()
    print("ep", ep,
          " time:", round(end_time - start_time, 4),
          " loss uncertainty:", round(train_loss_uncertainty, 4))

# torch.save(uncertainty_net, path_abs + r"/Models/Model_CGKN/KSE_UQNet.pt")
# np.save(path_abs + r"/Models/Model_CGKN/KSE_UQNet_train_loss_uncertainty_history.npy", train_loss_uncertainty_history)

uncertainty_net = torch.load(path_abs + r"/Models/Model_CGKN/KSE_UQNet.pt").to(device)


#############################################
################# Test cgkn #################
#############################################
cgkn.cpu()
uncertainty_net.cpu()
device = next(cgkn.parameters()).device

# CGKN for One-Step Prediction
with torch.no_grad():
    test_z = cgkn.autoencoder.encoder(test_u[:, indices_u2].to(device))
test_u_extended = torch.cat([test_u[:, indices_u1].to(device), test_z], dim=-1)
with torch.no_grad():
    test_u_extended_pred = cgkn(test_u_extended)
    test_u2_pred = cgkn.autoencoder.decoder(test_u_extended_pred[:, dim_u1:])
test_u_pred = torch.zeros_like(test_u)
test_u_pred[:, indices_u1] = test_u_extended_pred[:, :dim_u1].cpu()
test_u_pred[:, indices_u2] = test_u2_pred.cpu()
nnF.mse_loss(test_u[1:], test_u_pred[:-1]).item()


# CGKN for Data Assimilation
st = time.time()
test_mu_pred = torch.zeros(1000, 128)
with torch.no_grad():
    test_mu_z_pred, test_R_z_pred = CGFilter(cgkn,
                                             sigma_hat.to(device),
                                             test_u[:, indices_u1].unsqueeze(-1).to(device),
                                             torch.zeros(dim_z, 1).to(device),
                                             0.01 * torch.eye(dim_z).to(device))
    test_mu_pred[:, indices_u2] = cgkn.autoencoder.decoder(test_mu_z_pred.squeeze(-1)).cpu()
test_mu_pred[:, indices_u1] = test_u[:, indices_u1]
nnF.mse_loss(test_u[cut_point:], test_mu_pred[cut_point:]).item()

# uncertainty_net for Uncertainty Quantification
test_mu_std_pred = torch.zeros(1000, 128)
with torch.no_grad():
    test_mu_std_pred[:, indices_u2] = uncertainty_net(test_u[:, indices_u1].to(device)).cpu()
test_mu_std_pred[:, indices_u1] = 0
et = time.time()
time_DA = et - st
print("DA time:", time_DA)
# np.savez(path_abs + "/Data/KSE(Noisy)_CGKN_DA.npz", mean=test_mu_pred, std=test_mu_std_pred)



# CGKN for State Prediction (Advanced Version)
test_short_steps = 20
test_u_initial = test_u[::test_short_steps]
with torch.no_grad():
    test_z_initial = cgkn.autoencoder.encoder(test_u_initial[:, indices_u2])
test_u_extended_initial = torch.cat([test_u_initial[:, indices_u1], test_z_initial], dim=-1)
test_u_extended_shortPred = torch.zeros(test_short_steps, test_u_initial.shape[0], dim_u1+dim_z) # (t, N, x)
test_u_extended_shortPred[0] = test_u_extended_initial
with torch.no_grad():
    for n in range(test_short_steps-1):
        test_u_extended_shortPred[n+1] = cgkn(test_u_extended_initial)
        test_z_next = test_u_extended_shortPred[n+1, :, dim_u1:]
        test_u2_next = cgkn.autoencoder.decoder(test_z_next)
        test_z_next_ae = cgkn.autoencoder.encoder(test_u2_next)
        test_u_extended_initial = torch.cat([test_u_extended_shortPred[n+1, :, :dim_u1], test_z_next_ae], dim=-1)
    test_u2_shortPred = cgkn.autoencoder.decoder(test_u_extended_shortPred[:, :, dim_u1:])
test_u_shortPred = torch.zeros(test_short_steps, *test_u_initial.shape)
test_u_shortPred[:, :, indices_u1] = test_u_extended_shortPred[:, :, :dim_u1]
test_u_shortPred[:, :, indices_u2] = test_u2_shortPred
test_u_shortPred = test_u_shortPred.permute(1, 0, 2).reshape(-1, 128)[:Ntest]
mask = torch.ones(Ntest, dtype=torch.bool)
mask[::test_short_steps] = False
nnF.mse_loss(test_u[mask], test_u_shortPred[mask])
# np.save(path_abs + r"/Data/KSE(Noisy)_CGKN_SF_4000initial_20steps", test_u_shortPred[:20])



# CGKN: Number of Parameters
len( torch.nn.utils.parameters_to_vector( cgkn.cgn.parameters() ) )
len( torch.nn.utils.parameters_to_vector( cgkn.autoencoder.encoder.parameters() ) )
len( torch.nn.utils.parameters_to_vector( cgkn.autoencoder.decoder.parameters() ) )


# # CGKN for Multi-Step Prediction (Naive)
# test_short_steps = 10
# test_u0 = test_u[::test_short_steps]
# mask = torch.ones(Ntest, dtype=torch.bool)
# mask[::test_short_steps] = False
# with torch.no_grad():
#     test_z0 = cgkn.autoencoder.encoder(test_u0[:, indices_u2])
# test_u_extended0 = torch.cat([test_u0[:, indices_u1], test_z0], dim=-1)
# test_u_extended_shortPred = torch.zeros(test_short_steps, test_u0.shape[0], dim_u1+dim_z) # (t, N, x)
# test_u_extended_shortPred[0] = test_u_extended0
# with torch.no_grad():
#     for n in range(test_short_steps-1):
#         test_u_extended_shortPred[n+1] = cgkn(test_u_extended_shortPred[n])
#     test_u2_shortPred = cgkn.autoencoder.decoder(test_u_extended_shortPred[:, :, dim_u1:])
# test_u_shortPred = torch.zeros(test_short_steps, *test_u0.shape)
# test_u_shortPred[:, :, indices_u1] = test_u_extended_shortPred[:, :, :dim_u1]
# test_u_shortPred[:, :, indices_u2] = test_u2_shortPred
# test_u_shortPred = test_u_shortPred.permute(1, 0, 2).reshape(-1, test_u_shortPred.shape[-1])[:Ntest]
# nnF.mse_loss(test_u[mask], test_u_shortPred[mask]).item()

