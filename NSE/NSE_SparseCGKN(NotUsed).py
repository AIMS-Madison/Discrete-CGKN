# import numpy as np
# import matplotlib as mpl
# import matplotlib.pyplot as plt
# import seaborn as sns
# import torch
# import torch.nn as nn
# import torch.nn.functional as nnF
# import time
#
# path_abs = r"C:\Users\chenc\CodeProject\Discrete CGKN\NSE"
# device = "cuda:1"
# torch.manual_seed(0)
# np.random.seed(0)
#
# mpl.use("Qt5Agg")
# plt.rc("text", usetex=True)
# plt.rcParams["font.family"] = "Times New Roman"
# plt.rcParams["text.latex.preamble"] = r"\usepackage{amsmath}"
#
#
# ###############################################
# ################# Data Import #################
# ###############################################
#
# # Simulation Settings: Lt=1000, Lx=1, Ly=1, dt=0.001, dx=1/256, dy=1/256
# Lt = 1000.
# Lx = 1.
# Ly = 1.
#
# # Data Resolution: dt=0.01, dx=1/64, dy=1/64
# u = np.load(path_abs + "/Data/NSE_Data.npy")
# t = np.arange(0, Lt, 0.01)
# x = np.arange(0, Lx, 1/64)
# y = np.arange(0, Ly, 1/64)
# gridx, gridy = np.meshgrid(x, y)
#
#
# # Train / Test
# Ntrain = 80000
# Ntest = 20000
# train_u_original = torch.from_numpy(u[:Ntrain]).to(torch.float32)
# train_t = torch.from_numpy(t[:Ntrain]).to(torch.float32)
# test_u_original = torch.from_numpy(u[-Ntest:]).to(torch.float32)
# test_t = torch.from_numpy(t[-Ntest:]).to(torch.float32)
#
#
# # Observed / Unobserved
# indices_x_u1 = np.arange(0, 64, 8) # 8
# indices_y_u1 = np.arange(0, 64, 8) # 8
# indices_x_u2 = np.arange(0, 64) # 64
# indices_y_u2 = np.arange(0, 64) # 64
# indices_gridx_u1, indices_gridy_u1 = np.meshgrid(indices_x_u1, indices_y_u1)
# indices_gridx_u2, indices_gridy_u2 = np.meshgrid(indices_x_u2, indices_y_u2)
#
# train_u1_original = train_u_original[:, indices_gridy_u1, indices_gridx_u1]
# train_u2_original = train_u_original[:, indices_gridy_u2, indices_gridx_u2]
# test_u1_original = test_u_original[:, indices_gridy_u1, indices_gridx_u1]
# test_u2_original = test_u_original[:, indices_gridy_u2, indices_gridx_u2]
#
# class Normalizer:
#     def __init__(self, x, eps=1e-9):
#         # x is in the shape tensor (N, x, y)
#         self.mean = torch.mean(x, dim=0)
#         self.std = torch.std(x, dim=0)
#         self.eps = eps
#
#     def encode(self, x):
#         return (x - self.mean) / (self.std + self.eps)
#
#     def decode(self, x):
#         return x*(self.std+self.eps) + self.mean
# normalizer = Normalizer(train_u_original)
# train_u = normalizer.encode(train_u_original)
# test_u = normalizer.encode(test_u_original)
# train_u1 = train_u[:, indices_gridy_u1, indices_gridx_u1]
# train_u2 = train_u[:, indices_gridy_u2, indices_gridx_u2]
# test_u1 = test_u[:, indices_gridy_u1, indices_gridx_u1]
# test_u2 = test_u[:, indices_gridy_u2, indices_gridx_u2]
#
#
# ############################################################
# ################# CGKN: AutoEncoder + CGN  #################
# ############################################################
#
# class SpectralConv2d(nn.Module):
#     def __init__(self, in_channels, out_channels, modes1, modes2):
#         super().__init__()
#
#         self.in_channels = in_channels
#         self.out_channels = out_channels
#         self.modes1 = modes1
#         self.modes2 = modes2
#
#         self.scale = (1 / (in_channels * out_channels))
#         self.weights1 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes1, self.modes2, dtype=torch.cfloat))
#         self.weights2 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes1, self.modes2, dtype=torch.cfloat))
#
#     # Complex multiplication
#     def compl_mul2d(self, input, weights):
#         # (batch, in_channel, x,y ), (in_channel, out_channel, x,y) -> (batch, out_channel, x,y)
#         return torch.einsum("bixy,ioxy->boxy", input, weights)
#
#     def forward(self, x):
#         batchsize = x.shape[0]
#         x_ft = torch.fft.rfft2(x)
#
#         out_ft = torch.zeros(batchsize, self.out_channels,  x.size(-2), x.size(-1)//2 + 1, dtype=torch.cfloat, device=x.device)
#         out_ft[:, :, :self.modes1, :self.modes2] = \
#             self.compl_mul2d(x_ft[:, :, :self.modes1, :self.modes2], self.weights1)
#         out_ft[:, :, -self.modes1:, :self.modes2] = \
#             self.compl_mul2d(x_ft[:, :, -self.modes1:, :self.modes2], self.weights2)
#
#         x = torch.fft.irfft2(out_ft, s=(x.size(-2), x.size(-1)))
#         return x
# class FNO2d(nn.Module):
#     def __init__(self, modes1, modes2,  width):
#         super().__init__()
#
#         self.modes1 = modes1
#         self.modes2 = modes2
#         self.width = width
#         self.padding = 9
#         self.fc0 = nn.Linear(3, self.width)
#
#         self.conv0 = SpectralConv2d(self.width, self.width, self.modes1, self.modes2)
#         self.conv1 = SpectralConv2d(self.width, self.width, self.modes1, self.modes2)
#         self.conv2 = SpectralConv2d(self.width, self.width, self.modes1, self.modes2)
#         self.conv3 = SpectralConv2d(self.width, self.width, self.modes1, self.modes2)
#         self.w0 = nn.Conv2d(self.width, self.width, 1)
#         self.w1 = nn.Conv2d(self.width, self.width, 1)
#         self.w2 = nn.Conv2d(self.width, self.width, 1)
#         self.w3 = nn.Conv2d(self.width, self.width, 1)
#
#         self.fc1 = nn.Linear(self.width, 128)
#         self.fc2 = nn.Linear(128, 1)
#
#     def forward(self, x):
#         # x shape (N, X, Y)
#         x = x.reshape(x.shape[0], x.shape[1], x.shape[2], 1) # (N, X, Y) --> (N, X, Y, 1)
#         grid = self.get_grid(x.shape, x.device)
#         x = torch.cat((x, grid), dim=-1)
#         x = self.fc0(x)
#         x = x.permute(0, 3, 1, 2)
#         x = nnF.pad(x, [0,self.padding, 0,self.padding])
#
#         x1 = self.conv0(x)
#         x2 = self.w0(x)
#         x = x1 + x2
#         x = nnF.gelu(x)
#
#         x1 = self.conv1(x)
#         x2 = self.w1(x)
#         x = x1 + x2
#         x = nnF.gelu(x)
#
#         x1 = self.conv2(x)
#         x2 = self.w2(x)
#         x = x1 + x2
#         x = nnF.gelu(x)
#
#         x1 = self.conv3(x)
#         x2 = self.w3(x)
#         x = x1 + x2
#
#         x = x[..., :-self.padding, :-self.padding]
#         x = x.permute(0, 2, 3, 1)
#         x = self.fc1(x)
#         x = nnF.gelu(x)
#         x = self.fc2(x)
#         return x.reshape(x.shape[0], x.shape[1], x.shape[2]) # (N, X, Y, 1) --> (N, X, Y)
#
#     def get_grid(self, shape, device):
#         batchsize, size_x, size_y = shape[0], shape[1], shape[2]
#         gridx = torch.tensor(np.linspace(0, 1, size_x), dtype=torch.float)
#         gridx = gridx.reshape(1, size_x, 1, 1).repeat([batchsize, 1, size_y, 1])
#         gridy = torch.tensor(np.linspace(0, 1, size_y), dtype=torch.float)
#         gridy = gridy.reshape(1, 1, size_y, 1).repeat([batchsize, size_x, 1, 1])
#         return torch.cat((gridx, gridy), dim=-1).to(device)
# class AutoEncoder(nn.Module):
#     def __init__(self):
#         super().__init__()
#         self.encoder = FNO2d(12, 12, 12)
#         self.decoder = FNO2d(12, 12, 12)
#
# class CGN(nn.Module):
#     def __init__(self, dim_u1, dim_z):
#         super().__init__()
#         self.dim_u1 = dim_u1
#         self.dim_z = dim_z
#         self.local = 2
#
#         boolMat = torch.ones(64, 64, dtype=torch.bool)
#         boolMat_pad = nnF.pad(boolMat, [2, 2, 2, 2], value=False)
#         self.g1_mask = torch.stack([boolMat_pad[i-self.local:i+self.local+1, j-self.local:j+self.local+1] for i in range(2, 66, 8) for j in range(2, 66, 8)], dim=0)
#         self.g2_mask = torch.stack([boolMat_pad[i-self.local:i+self.local+1, j-self.local:j+self.local+1] for i in range(2, 66) for j in range(2, 66)], dim=0)
#
#         self.f1_net = nn.Sequential(nn.Linear(self.dim_u1, 64), nn.SiLU(),
#                                     nn.Linear(64, 128), nn.SiLU(),
#                                     nn.Linear(128, 128), nn.SiLU(),
#                                     nn.Linear(128, 16), nn.SiLU(),
#                                     nn.Linear(16, self.dim_u1))
#         self.g1_net = nn.Sequential(nn.Linear(self.dim_u1, 64), nn.SiLU(),
#                                     nn.Linear(64, 128), nn.SiLU(),
#                                     nn.Linear(128, 128), nn.SiLU(),
#                                     nn.Linear(128, 64), nn.SiLU(),
#                                     nn.Linear(64, 4), nn.SiLU(),
#                                     nn.Linear(4,  torch.sum(self.g1_mask).item()))
#         self.f2_net = nn.Sequential(nn.Linear(self.dim_u1, 64), nn.SiLU(),
#                                     nn.Linear(64, 128), nn.SiLU(),
#                                     nn.Linear(128, 128), nn.SiLU(),
#                                     nn.Linear(128, 64), nn.SiLU(),
#                                     nn.Linear(64, 16), nn.SiLU(),
#                                     nn.Linear(16, self.dim_z))
#         self.g2_net = nn.Sequential(nn.Linear(dim_u1, 64), nn.SiLU(),
#                                     nn.Linear(64, 128), nn.SiLU(),
#                                     nn.Linear(128, 128), nn.SiLU(),
#                                     nn.Linear(128, 64), nn.SiLU(),
#                                     nn.Linear(64, 4), nn.SiLU(),
#                                     nn.Linear(4, torch.sum(self.g2_mask).item()))
#
#     def forward(self, x):
#         device = x.device
#         batch_size = x.shape[0]
#         f1_output = self.f1_net(x)
#         g1_output = self.g1_net(x)
#         f2_output = self.f2_net(x)
#         g2_output = self.g2_net(x)
#         f1_elementwise = f1_output.reshape(batch_size, dim_u1, 1)
#         f2_elementwise = f2_output.reshape(batch_size, dim_z, 1)
#         g1_elementwise = torch.zeros(batch_size, dim_u1, 5, 5).to(device)
#         g1_elementwise[:, self.g1_mask] = g1_output
#         g2_elementwise = torch.zeros(batch_size, dim_z, 5, 5).to(device)
#         g2_elementwise[:, self.g2_mask] = g2_output
#         return [f1_elementwise, g1_elementwise, f2_elementwise, g2_elementwise]
# class CGKN(nn.Module):
#     def __init__(self, autoencoder, cgn):
#         super().__init__()
#         self.autoencoder = autoencoder
#         self.cgn = cgn
#
#     def forward(self, u_extended):
#         batch_size = u_extended.shape[0]
#         u1 = u_extended[:, :self.cgn.dim_u1]
#         z = u_extended[:, self.cgn.dim_u1:].reshape(batch_size, int(self.cgn.dim_z**0.5), int(self.cgn.dim_z**0.5))
#         f1_elementwise, g1_elementwise, f2_elementwise, g2_elementwise = self.cgn(u1)
#
#         # Spatial Information Compilation
#         z_pad = nnF.pad(z, [2, 2, 2, 2])
#         z1_elementwise = torch.stack([z_pad[:, i-self.cgn.local:i+self.cgn.local+1, j-self.cgn.local:j+self.cgn.local+1] for i in range(2, 66, 8) for j in range(2, 66, 8)], dim=1)
#         z2_elementwise = torch.stack([z_pad[:, i-self.cgn.local:i+self.cgn.local+1, j-self.cgn.local:j+self.cgn.local+1] for i in range(2, 66) for j in range(2, 66)], dim=1)
#
#         u1_pred = f1_elementwise.squeeze(-1) + torch.einsum('beij,beij->be', g1_elementwise, z1_elementwise)
#         z_pred = f2_elementwise.squeeze(-1) + torch.einsum('beij,beij->be', g2_elementwise, z2_elementwise)
#
#         output = torch.cat([u1_pred, z_pred], dim=-1)
#         return output
#
#
# # dim_u1 = len(indices_x_u1) * len(indices_y_u1)
# # dim_u2 = len(indices_x_u2) * len(indices_y_u2)
# # dim_z = dim_u2
# #
# # autoencoder = AutoEncoder().to(device)
# # cgn = CGN(dim_u1, dim_z).to(device)
# # cgkn = CGKN(autoencoder, cgn).to(device)
# #
# # cgkn(torch.randn(1000, dim_u1+dim_z).to(device))
# # print(torch.cuda.memory_allocated(device=device) / 1024**2)
#
# ########################################################
# ################# Train cgkn (Stage1)  #################
# ########################################################
# dim_u1 = len(indices_x_u1) * len(indices_y_u1)
# dim_u2 = len(indices_x_u2) * len(indices_y_u2)
# dim_z = dim_u2
#
# # Stage1: Train cgkn with loss_forecast + loss_ae + loss_forecast_z
# epochs = 1000
# batch_size = 500
# train_tensor = torch.utils.data.TensorDataset(train_u[:-1], train_u[1:])
# train_loader = torch.utils.data.DataLoader(train_tensor, shuffle=True, batch_size=batch_size)
# train_num_batches = len(train_loader)
# Niters = epochs * train_num_batches
# train_loss_forecast_history = []
# train_loss_ae_history = []
# train_loss_forecast_z_history = []
#
# autoencoder = AutoEncoder().to(device)
# cgn = CGN(dim_u1, dim_z).to(device)
# cgkn = CGKN(autoencoder, cgn).to(device)
# optimizer = torch.optim.Adam(cgkn.parameters(), lr=1e-3)
# scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=Niters)
# for ep in range(1, epochs+1):
#     start_time = time.time()
#
#     train_loss_forecast = 0.
#     train_loss_ae = 0.
#     train_loss_forecast_z = 0.
#     for u, u_next in train_loader:
#         u, u_next = u.to(device), u_next.to(device)
#         # AutoEncoder
#         u2 = u[:, indices_gridy_u2, indices_gridx_u2]
#         z = cgkn.autoencoder.encoder(u2)
#         u2_ae = cgkn.autoencoder.decoder(z)
#         loss_ae = nnF.mse_loss(u2, u2_ae)
#
#         #  State Forecast
#         z_concat = z.reshape(-1, dim_z)
#         u1 = u[:, indices_gridy_u1, indices_gridx_u1]
#         u1_concat = u1.reshape(-1, dim_u1)
#         u_extended = torch.cat([u1_concat, z_concat], dim=-1)
#         u_extended_pred = cgkn(u_extended)
#         u1_concat_pred = u_extended_pred[:, :dim_u1]
#         z_concat_pred = u_extended_pred[:, dim_u1:]
#         z_pred = z_concat_pred.reshape(-1, int(dim_z**0.5), int(dim_z**0.5))
#         u1_pred = u1_concat_pred.reshape(-1, len(indices_x_u1), len(indices_y_u1))
#         u2_pred = cgkn.autoencoder.decoder(z_pred)
#         u1_next = u_next[:, indices_gridy_u1, indices_gridx_u1]
#         u2_next = u_next[:, indices_gridy_u2, indices_gridx_u2]
#         sse_u1 = nnF.mse_loss(u1_next, u1_pred, reduction="sum")
#         sse_u2 = nnF.mse_loss(u2_next, u2_pred, reduction="sum")
#         loss_forecast = (sse_u1 + sse_u2) / (u.shape[0]*(dim_u1+dim_u2))
#
#         z_next = cgkn.autoencoder.encoder(u2_next)
#         loss_forecast_z = nnF.mse_loss(z_next, z_pred)
#
#         # print(torch.cuda.memory_allocated(device=device) / 1024**2)
#         loss_total = loss_forecast + loss_ae + loss_forecast_z
#         loss_total.backward()
#         optimizer.step()
#         scheduler.step()
#         optimizer.zero_grad()
#
#         train_loss_forecast += loss_forecast.item()
#         train_loss_ae += loss_ae.item()
#         train_loss_forecast_z += loss_forecast_z.item()
#     train_loss_forecast /= train_num_batches
#     train_loss_ae /= train_num_batches
#     train_loss_forecast_z /= train_num_batches
#     train_loss_forecast_history.append(train_loss_forecast)
#     train_loss_ae_history.append(train_loss_ae)
#     train_loss_forecast_z_history.append(train_loss_forecast_z)
#
#     end_time = time.time()
#     print("ep", ep,
#           " time:", round(end_time - start_time, 4),
#           " loss fore:", round(train_loss_forecast, 4),
#           " loss ae:", round(train_loss_ae, 4),
#           " loss fore z:", round(train_loss_forecast_z, 4))
#
# # torch.save(cgkn, path_abs + r"/Models/Model_CGKN/NSE_CGKN_obs8_dimz16_stage1.pt")
# # np.save(path_abs + r"/Models/Model_CGKN/NSE_CGKN_obs8_dimz16_train_loss_forecast_history_stage1.npy", train_loss_forecast_history)
# # np.save(path_abs + r"/Models/Model_CGKN/NSE_CGKN_obs8_dimz16_train_loss_ae_history_stage1.npy", train_loss_ae_history)
# # np.save(path_abs + r"/Models/Model_CGKN/NSE_CGKN_obs8_dimz16_train_loss_forecast_z_history_stage1.npy", train_loss_forecast_z_history)
#
# # cgkn = torch.load(path_abs + r"/Models/Model_CGKN/NSE_CGKN_obs8_dimz16_stage1.pt").to(device)
#
#
# # # Model Diagnosis in Physical Space
# # train_batch_size = 2000
# # train_tensor = torch.utils.data.TensorDataset(train_u)
# # train_loader = torch.utils.data.DataLoader(train_tensor, shuffle=False, batch_size=train_batch_size)
# # train_u1_pred = torch.zeros_like(train_u1)
# # train_u2_pred = torch.zeros_like(train_u2)
# # si = 0
# # for u in train_loader:
# #     train_u_batch = u[0].to(device)
# #     train_u1_batch = train_u_batch[:, indices_gridy_u1, indices_gridx_u1]
# #     train_u2_batch = train_u_batch[:, indices_gridy_u2, indices_gridx_u2]
# #     train_u1_concat_batch = train_u1_batch.reshape(-1, dim_u1)
# #     with torch.no_grad():
# #         train_z_batch = cgkn.autoencoder.encoder(train_u2_batch)
# #         train_z_concat_batch = train_z_batch.reshape(-1, dim_z)
# #         train_u_extended_batch = torch.cat([train_u1_concat_batch, train_z_concat_batch], dim=-1)
# #         train_u_extended_pred_batch = cgkn(train_u_extended_batch )
# #         train_u1_concat_pred_batch = train_u_extended_pred_batch[:, :dim_u1]
# #         train_z_concat_pred_batch = train_u_extended_pred_batch[:, dim_u1:]
# #         train_u1_pred_batch = train_u1_concat_pred_batch.reshape(-1, len(indices_x_u1), len(indices_y_u1))
# #         train_u2_pred_batch = cgkn.autoencoder.decoder(train_z_concat_pred_batch.reshape(-1, int(dim_z**0.5), int(dim_z**0.5) ))
# #     ei = si + train_batch_size
# #     train_u1_pred[si:ei] = train_u1_pred_batch
# #     train_u2_pred[si:ei] = train_u2_pred_batch
# #     si = ei
#
#
# #################################################################
# ################# Noise Coefficient & CGFilter  #################
# #################################################################
# train_batch_size = 200
# train_tensor = torch.utils.data.TensorDataset(train_u)
# train_loader = torch.utils.data.DataLoader(train_tensor, shuffle=False, batch_size=train_batch_size)
# train_u_extended = torch.zeros(Ntrain, dim_u1+dim_z)
# train_u_extended_pred = torch.zeros(Ntrain, dim_u1+dim_z)
# si = 0
# for u in train_loader:
#     train_u_batch = u[0].to(device)
#     train_u1_batch = train_u_batch[:, indices_gridy_u1, indices_gridx_u1]
#     train_u2_batch = train_u_batch[:, indices_gridy_u2, indices_gridx_u2]
#     train_u1_concat_batch = train_u1_batch.reshape(-1, dim_u1)
#     with torch.no_grad():
#         train_z_batch = cgkn.autoencoder.encoder(train_u2_batch)
#         train_z_concat_batch = train_z_batch.reshape(-1, dim_z)
#         train_u_extended_batch = torch.cat([train_u1_concat_batch, train_z_concat_batch], dim=-1)
#         train_u_extended_pred_batch = cgkn(train_u_extended_batch)
#     ei = si + train_batch_size
#     train_u_extended[si:ei] = train_u_extended_batch
#     train_u_extended_pred[si:ei] = train_u_extended_pred_batch
#     si = ei
#     print(si)
# sigma_hat = torch.sqrt( torch.mean( (train_u_extended[1:] - train_u_extended_pred[:-1])**2, dim=0 ) )
# sigma_hat[dim_u1:] = 0.1 # sigma2 is set manually
#
#
# cgkn
# sigma = sigma_hat.to(device)
# u1 = train_u1[:2000].reshape(2000, -1).unsqueeze(-1).to(device)
# mu0 = torch.zeros(dim_z, 1).to(device)
# R0 = 0.01*torch.eye(dim_z).to(device)
# def CGFilter(cgkn, sigma, u1, mu0, R0):
#     # u1: (t, x, 1)
#     # mu0: (x, 1)
#     # R0: (x, x)
#     device = u1.device
#     Nt = u1.shape[0]
#     dim_u1 = u1.shape[1]
#     dim_z = mu0.shape[0]
#     s1 = torch.diag(sigma[:dim_u1])
#     s2 = torch.diag(sigma[dim_u1:])
#     mu_pred = torch.zeros((Nt, dim_z, 1)).to(device)
#     mu_pred[0] = mu0
#     for n in range(1, Nt):
#         f1_elementwise, g1_elementwise, f2_elementwise, g2_elementwise = [e.squeeze(0) for e in cgkn.cgn(u1[n-1].T)]
#         f1 = f1_elementwise
#         f2 = f2_elementwise
#         g1 =
#         g2 =
#
#         mu1 = f2 + g2@mu0 + g2@R0@g1.T@torch.inverse(s1@s1.T+g1@R0@g1.T)@(u1[n]-f1-g1@mu0)
#         R1 = g2@R0@g2.T + s2@s2.T - g2@R0@g1.T@torch.inverse(s1@s1.T+g1@R0@g1.T)@g1@R0@g2.T
#
#         mu_pred[n, i] = mu1
#         mu0 = mu1
#         R0 = R1
#     return mu_pred
#
#
# ########################################################
# ################# Train cgkn (Stage2)  #################
# ########################################################
#
# # Stage 2: Train cgkn with loss_forecast + loss_da + loss_ae + loss_forecast_z
# short_steps = 2
# long_steps = 2000
# cut_point = 500
#
# Niters = 6000
# train_batch_size = 1
# train_loss_forecast_history = []
# train_loss_da_history = []
# train_loss_ae_history = []
# train_loss_forecast_z_history = []
# # # Re-initialize Model
# # autoencoder = AutoEncoder().to(device)
# # cgn = CGN(dim_u1, dim_z).to(device)
# # cgkn = CGKN(autoencoder, cgn).to(device)
# optimizer = torch.optim.Adam(cgkn.parameters(), lr=1e-3)
# scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=Niters)
# for itr in range(1, Niters+1):
#     start_time = time.time()
#
#     head_indices_short = torch.from_numpy(np.random.choice(Ntrain-short_steps+1, size=train_batch_size, replace=False))
#     u_short = torch.stack([train_u[idx:idx + short_steps] for idx in head_indices_short], dim=1).to(device)
#     # AutoEncoder
#     u2_short = u_short[:, :, indices_gridy_u2, indices_gridx_u2]
#     z_short = cgkn.autoencoder.encoder( u2_short.reshape(-1, len(indices_x_u2), len(indices_y_u2)) ).reshape(short_steps, train_batch_size, int(dim_z**0.5), int(dim_z**0.5))
#     u2_ae_short = cgkn.autoencoder.decoder(z_short.reshape(-1, int(dim_z**0.5), int(dim_z**0.5))).reshape(short_steps, train_batch_size, len(indices_x_u2), len(indices_y_u2))
#     loss_ae = nnF.mse_loss(u2_short, u2_ae_short)
#
#     # State Prediction
#     u1_short = u_short[:, :, indices_gridy_u1, indices_gridx_u1]
#     u1_concat_short = u1_short.reshape(short_steps, train_batch_size, dim_u1)
#     z_concat_short = z_short.reshape(short_steps, train_batch_size, dim_z)
#     u_extended0_short = torch.cat([u1_concat_short[0], z_concat_short[0]], dim=-1)
#     u_extended_pred_short = torch.zeros(short_steps, train_batch_size, dim_u1+dim_z).to(device)
#     u_extended_pred_short[0] = u_extended0_short
#     for n in range(1, short_steps):
#         u_extended1_short = cgkn(u_extended0_short)
#         u_extended_pred_short[n] = u_extended1_short
#         u_extended0_short = u_extended1_short
#     z_concat_pred_short = u_extended_pred_short[:, :, dim_u1:]
#     loss_forecast_z = nnF.mse_loss(z_concat_short[1:], z_concat_pred_short[1:])
#
#     u1_concat_pred_short = u_extended_pred_short[:, :, :dim_u1]
#     u1_pred_short = u1_concat_pred_short.reshape(short_steps, train_batch_size, len(indices_x_u1), len(indices_y_u1))
#     z_pred_short = z_concat_pred_short.reshape(short_steps, train_batch_size, int(dim_z ** 0.5), int(dim_z ** 0.5))
#     u2_pred_short = cgkn.autoencoder.decoder(z_pred_short.reshape(-1, int(dim_z ** 0.5), int(dim_z ** 0.5))).reshape(short_steps, train_batch_size, len(indices_x_u2), len(indices_y_u2))
#     sse_u1_short = nnF.mse_loss(u1_short[1:], u1_pred_short[1:], reduction="sum")
#     sse_u2_short = nnF.mse_loss(u2_short[1:], u2_pred_short[1:], reduction="sum")
#     loss_forecast = (sse_u1_short + sse_u2_short) / ((short_steps-1)*train_batch_size*(dim_u1+dim_u2))
#
#     # DA
#     head_idx_long = torch.from_numpy( np.random.choice(Ntrain-long_steps+1, size=1, replace=False) )
#     u_long = train_u[head_idx_long:head_idx_long + long_steps].to(device)
#     u1_long = u_long[:, indices_gridy_u1, indices_gridx_u1]
#     u2_long = u_long[:, indices_gridy_u2, indices_gridx_u2]
#     u1_concat_long = u1_long.reshape(-1, dim_u1)
#     mu_z_concat_pred_long = CGFilter(cgkn, sigma_hat.to(device), u1_concat_long.unsqueeze(-1), mu0=torch.zeros(dim_z, 1).to(device), R0=0.01*torch.eye(dim_z).to(device))[0].squeeze(-1)
#     mu_z_pred_long = mu_z_concat_pred_long.reshape(-1, int(dim_z**0.5), int(dim_z**0.5))
#     mu_pred_long = cgkn.autoencoder.decoder(mu_z_pred_long[cut_point:])
#     loss_da = nnF.mse_loss(u2_long[cut_point:], mu_pred_long)
#
#     loss_total = loss_forecast + loss_da + loss_ae + loss_forecast_z
#     if torch.isnan(loss_total):
#         print(itr, "nan")
#         continue
#
#     print(torch.cuda.memory_allocated(device=device) / 1024**2)
#     loss_total.backward()
#     optimizer.step()
#     scheduler.step()
#     optimizer.zero_grad()
#
#     train_loss_forecast_history.append(loss_forecast.item())
#     train_loss_da_history.append(loss_da.item())
#     train_loss_ae_history.append(loss_ae.item())
#     train_loss_forecast_z_history.append(loss_forecast_z.item())
#
#     end_time = time.time()
#     print("itr", itr,
#           " time:", round(end_time-start_time, 4),
#           " loss fore:", round(loss_forecast.item(), 4),
#           " loss da:", round(loss_da.item(),4),
#           " loss ae:", round(loss_ae.item(),4),
#           " loss fore z:", round(loss_forecast_z.item(), 4))
#
# # torch.save(cgkn, path_abs + r"/Models/Model_CGKN/NSE_CGKN_obs8_dimz16_stage2(Retrain).pt")
# # np.save(path_abs + r"/Models/Model_CGKN/NSE_CGKN_obs8_dimz16_train_loss_forecast_history_stage2(Retrain).npy", train_loss_forecast_history)
# # np.save(path_abs + r"/Models/Model_CGKN/NSE_CGKN_obs8_dimz16_train_loss_ae_history_stage2(Retrain).npy", train_loss_ae_history)
# # np.save(path_abs + r"/Models/Model_CGKN/NSE_CGKN_obs8_dimz16_train_loss_forecast_z_history_stage2(Retrain).npy", train_loss_forecast_z_history)
# # np.save(path_abs + r"/Models/Model_CGKN/NSE_CGKN_obs8_dimz16_train_loss_da_history_stage2(Retrain).npy", train_loss_da_history)
#
# cgkn = torch.load(path_abs + r"/Models/Model_CGKN/NSE_CGKN_obs8_dimz16_stage2(Retrain).pt").to(device)
#
#
# #####################################################################################
# ################# DA Uncertainty Quantification via Residual Analysis ###############
# #####################################################################################
# cgkn.to("cpu")
#
# # Data Assimilation of Train Data
# batch_steps = 10000
# train_mu_pred = torch.zeros(Ntrain, int(dim_u2**0.5), int(dim_u2**0.5))
# test_mu_z0 = torch.zeros(dim_z, 1)
# test_R_z0 = 0.01 * torch.eye(dim_z)
# for si in np.arange(0, Ntrain, batch_steps):
#     with torch.no_grad():
#         train_mu_z_concat_pred_batch, train_mu_R_pred_batch = CGFilter(cgkn,
#                                                                        sigma_hat,
#                                                                        train_u1.reshape(-1, dim_u1).unsqueeze(-1)[si:si+batch_steps],
#                                                                        test_mu_z0,
#                                                                        test_R_z0)
#
#         train_mu_z_pred_batch = train_mu_z_concat_pred_batch.reshape(-1, int(dim_z**0.5), int(dim_z**0.5))
#         train_mu_pred_batch = cgkn.autoencoder.decoder(train_mu_z_pred_batch)
#     train_mu_pred[si:si+batch_steps] = train_mu_pred_batch
#     test_mu_z0 = train_mu_z_concat_pred_batch[-1]
#     test_R_z0 = train_mu_R_pred_batch[-1]
# nnF.mse_loss(train_u2[cut_point:], train_mu_pred[cut_point:]).item()
# train_mu_original_pred = normalizer.decode(train_mu_pred)
# nnF.mse_loss(train_u2_original[cut_point:], train_mu_original_pred[cut_point:]).item()
# cgkn.to(device)
#
# # Target Variable: Residual (std of posterior mean)
# train_mu_std = torch.abs(train_u2_original[cut_point:] - train_mu_original_pred[cut_point:])
#
# class UncertaintyNet(nn.Module):
#     def __init__(self, dim_u1, dim_u2):
#         super().__init__()
#         self.net = nn.Sequential(nn.Linear(dim_u1, 100), nn.SiLU(),
#                                  nn.Linear(100, 100), nn.SiLU(),
#                                  nn.Linear(100, 100), nn.SiLU(),
#                                  nn.Linear(100, 100), nn.SiLU(),
#                                  nn.Linear(100, 100), nn.SiLU(),
#                                  nn.Linear(100, 100), nn.SiLU(),
#                                  nn.Linear(100, dim_u2))
#
#     def forward(self, x):
#         out = self.net(x)
#         return out
#
# epochs = 5000
# train_batch_size = 2000
# train_tensor = torch.utils.data.TensorDataset(train_u1[cut_point:], train_mu_std)
# train_loader = torch.utils.data.DataLoader(train_tensor, shuffle=True, batch_size=train_batch_size)
# train_num_batches = len(train_loader)
# Niters = epochs * train_num_batches
# train_loss_uncertainty_history = []
#
# uncertainty_net = UncertaintyNet(dim_u1, dim_u2).to(device)
# optimizer = torch.optim.Adam(uncertainty_net.parameters(), lr=1e-3)
# scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=Niters)
# for ep in range(1, epochs+1):
#     start_time = time.time()
#     train_loss_uncertainty = 0.
#     for x, y in train_loader:
#         x, y = x.to(device), y.to(device)
#         out = uncertainty_net(x.reshape(x.shape[0], dim_u1))
#         loss = nnF.mse_loss(y.reshape(y.shape[0], dim_u2), out)
#         loss.backward()
#         optimizer.step()
#         scheduler.step()
#         optimizer.zero_grad()
#         train_loss_uncertainty += loss.item()
#     train_loss_uncertainty /= train_num_batches
#     train_loss_uncertainty_history.append(train_loss_uncertainty)
#     end_time = time.time()
#     print("ep", ep,
#           " time:", round(end_time - start_time, 4),
#           " loss uncertainty:", round(train_loss_uncertainty, 4))
#
# # torch.save(uncertainty_net, path_abs + r"/Models/Model_CGKN/NSE_UQ_obs8_dimz16_stage1.pt")
# # np.save(path_abs + r"/Models/Model_CGKN/NSE_UQ_obs16_dimz8_train_loss_uncertainty_history_stage1.npy", train_loss_uncertainty_history)
#
#
# cgkn.to("cpu")
# uncertainty_net.to("cpu")
#
# # CGKN for Multi-Steps State Prediction
# test_short_steps = 2
# mask = torch.ones(Ntest, dtype=torch.bool)
# mask[::test_short_steps] = False
# test_u0 = test_u[::test_short_steps]
# test_u1_0 = test_u0[:, indices_gridy_u1, indices_gridx_u1]
# test_u2_0 = test_u0[:, indices_gridy_u2, indices_gridx_u2]
# test_u1_0_concat = test_u1_0.reshape(test_u1_0.shape[0], dim_u1)
# with torch.no_grad():
#     test_z0 = cgkn.autoencoder.encoder(test_u2_0)
# test_z0_concat = test_z0.reshape(test_z0.shape[0], dim_z)
# test_u_extended0 = torch.cat([test_u1_0_concat, test_z0_concat], dim=-1)
# test_u_extended_shortPred = torch.zeros(test_short_steps, test_u0.shape[0], dim_u1+dim_z) # (t, N, x)
# test_u_extended_shortPred[0] = test_u_extended0
# with torch.no_grad():
#     for n in range(test_short_steps-1):
#         test_u_extended_shortPred[n+1] = cgkn(test_u_extended_shortPred[n])
# test_u1_concat_shortPred = test_u_extended_shortPred[:, :, :dim_u1]
# test_z_concat_shortPred = test_u_extended_shortPred[:, :, dim_u1:]
# test_u1_shortPred = test_u1_concat_shortPred.reshape(test_short_steps, test_u1_concat_shortPred.shape[1], int(dim_u1**0.5), int(dim_u1**0.5))
# test_z_shortPred = test_z_concat_shortPred.reshape(test_short_steps, test_u1_concat_shortPred.shape[1], int(dim_z**0.5), int(dim_z**0.5))
# with torch.no_grad():
#     test_u2_shortPred = cgkn.autoencoder.decoder( test_z_shortPred.reshape(-1, int(dim_z**0.5), int(dim_z**0.5)) ).reshape(test_short_steps, test_z_shortPred.shape[1], int(dim_u2**0.5), int(dim_u2**0.5))
# test_u2_shortPred = test_u2_shortPred.permute(1, 0, 2, 3).reshape(-1, int(dim_u2**0.5), int(dim_u2**0.5))[:Ntest]
# nnF.mse_loss(test_u2[mask], test_u2_shortPred[mask])
# test_u2_original_shortPred = normalizer.decode(test_u2_shortPred)
# nnF.mse_loss(test_u2_original[mask], test_u2_original_shortPred[mask])
#
#
# # CGKN for Data Assimilation
# with torch.no_grad():
#     test_mu_z_concat_pred, _ = CGFilter(cgkn,
#                                         sigma_hat,
#                                         test_u1.reshape(-1, dim_u1).unsqueeze(-1),
#                                         torch.zeros(dim_z, 1),
#                                         0.01 * torch.eye(dim_z))
#     test_mu_z_pred = test_mu_z_concat_pred.reshape(-1, int(dim_z**0.5), int(dim_z**0.5))
#     test_mu_pred = cgkn.autoencoder.decoder(test_mu_z_pred)
# test_mu_pred[:, indices_gridy_u1, indices_gridx_u1] = test_u1
# nnF.mse_loss(test_u2[cut_point:], test_mu_pred[cut_point:]).item()
# test_mu_original_pred = normalizer.decode(test_mu_pred)
# nnF.mse_loss(test_u2_original[cut_point:], test_mu_original_pred[cut_point:]).item()
#
# # uncertainty_net for Uncertainty Quantification
# with torch.no_grad():
#     test_mu_std_pred = uncertainty_net(test_u1.reshape(Ntest, dim_u1)).reshape(Ntest, int(dim_u2**0.5), int(dim_u2**0.5))
#
#
# si = 1800
# ei = 2000
# fig = plt.figure(figsize=(20, 10))
# ax = fig.subplots()
# ax.plot(test_t[si:ei], test_u2_original[si:ei, 30, 30], linewidth=3, color="blue")
# ax.plot(test_t[si:ei], test_u2_original[si:ei, 28, 28], linewidth=3, color="red")
# # ax.fill_between(test_t[si:ei],
# #                 test_mu_original_pred[si:ei, 30, 30] - 2*test_mu_std_pred[si:ei, 30, 30],
# #                 test_mu_original_pred[si:ei, 30, 30] + 2*test_mu_std_pred[si:ei, 30, 30],
# #                 color='grey', alpha=0.5)
# ax.set_xlabel(r"$t$", fontsize=30)
# ax.set_ylabel(r"$\omega$", fontsize=30, rotation=0)
# ax.set_title(r"DA for Spatial Position (31, 31)", fontsize=40)
# ax.tick_params(labelsize=30)
# fig.tight_layout()
#
#
#
# # # CGKN: Number of Parameters
# len( torch.nn.utils.parameters_to_vector( cgkn.cgn.parameters() ) )
# # len( torch.nn.utils.parameters_to_vector( cgkn.autoencoder.encoder.parameters() ) )
# # len( torch.nn.utils.parameters_to_vector( cgkn.autoencoder.decoder.parameters() ) )
#
# torch.sum(torch.nn.utils.parameters_to_vector( AutoEncoder().parameters() ).imag == 0) + torch.sum(torch.nn.utils.parameters_to_vector( AutoEncoder().parameters() ).imag != 0) * 2
#
#
