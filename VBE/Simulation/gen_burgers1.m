rng(0);

% number of realizations to generate
N = 1100;

% parameters for the Gaussian random field
gamma = 2.5;
tau = 7;
sigma = 7^(2);

% viscosity
visc = 0.001; 

% grid size
s = 1024;
steps = 2000;  
tspan = linspace(0, 2, steps);
x = linspace(0, 1, s+1);

output = zeros(N, steps, s);
for j=1:N
    u0 = GRF1(s/2, 0, gamma, tau, sigma, "periodic");
    u = burgers1(u0, tspan, s, visc);
    u0eval = u0(x);
    output(j, 1, :) = u0eval(1:end-1);
    for k=2:steps
        output(j, k, :) = u{k}.values;
    end    
end

% output = output(:, 1:100:2000, 1:16:1024);

% save('VBE_Data.mat', 'output')


