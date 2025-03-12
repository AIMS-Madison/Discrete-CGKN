# The code is adapted from https://github.com/Ceyron/machine-learning-and-simulation/blob/main/english/simulation_scripts/kolmogorov_turbulence.jl

using FFTW
using Plots
using ProgressMeter
using Interpolations
using LinearAlgebra 
using Printf
using Statistics
using NPZ

N_POINTS_Y = 260
ASPECT_RATIO = 1.
KINEMATIC_VISCOSITY = 1.0 / 10000.0
TIME_STEP_LENGTH = 0.001
N_TIME_STEPS = 1000000
RECORD_TIME_STEPS = 100000 


FORCING_WAVENUMBER = 8
FORCING_SCALE = 100.0

n_points_x = Int(ASPECT_RATIO * N_POINTS_Y)
x_extent = n_points_x / N_POINTS_Y - 1.0e-7
x_interval = range(0.0, x_extent, length=n_points_x)
y_interval = range(0.0, 1.0, length=N_POINTS_Y)

coordinates_x = [x for x in x_interval, y in y_interval]
coordinates_y = [y for x in x_interval, y in y_interval]

wavenumbers_1d_x = rfftfreq(n_points_x) .* n_points_x
n_fft_points_x = length(wavenumbers_1d_x)
wavenumbers_1d_y = fftfreq(N_POINTS_Y) .* N_POINTS_Y
n_fft_points_y = length(wavenumbers_1d_y)

wavenumbers_x = [k_x for k_x in wavenumbers_1d_x, k_y in wavenumbers_1d_y]
wavenumbers_y = [k_y for k_x in wavenumbers_1d_x, k_y in wavenumbers_1d_y]
wavenumbers_norm = [norm([k_x, k_y]) for k_x in wavenumbers_1d_x, k_y in wavenumbers_1d_y]

decay = exp.(- TIME_STEP_LENGTH .* KINEMATIC_VISCOSITY .* wavenumbers_norm.^2)
wavenumbers_norm[iszero.(wavenumbers_norm)] .= 1.0
normalized_wavenumbers_x = wavenumbers_x ./ wavenumbers_norm
normalized_wavenumbers_y = wavenumbers_y ./ wavenumbers_norm

force_x = FORCING_SCALE * sin.(FORCING_WAVENUMBER * pi * coordinates_y)

# Preallocate arrays
backtraced_coordinates_x = zeros(Float32, n_points_x, N_POINTS_Y)
backtraced_coordinates_y = zeros(Float32, n_points_x, N_POINTS_Y)

velocity_x = zeros(Float32, n_points_x, N_POINTS_Y)
velocity_y = zeros(Float32, n_points_x, N_POINTS_Y)

velocity_x_prev = zeros(Float32, n_points_x, N_POINTS_Y)
velocity_y_prev = zeros(Float32, n_points_x, N_POINTS_Y)

velocity_x_fft = zeros(Complex{Float32}, n_fft_points_x, n_fft_points_y)
velocity_y_fft = zeros(Complex{Float32}, n_fft_points_x, n_fft_points_y)
pressure_fft = zeros(Complex{Float32}, n_fft_points_x, n_fft_points_y)

d_u_d_y_fft = zeros(Complex{Float32}, n_fft_points_x, n_fft_points_y)
d_v_d_x_fft = zeros(Complex{Float32}, n_fft_points_x, n_fft_points_y)
curl_fft = zeros(Complex{Float32}, n_fft_points_x, n_fft_points_y)
curl = zeros(Float32, n_points_x, N_POINTS_Y)
curl_history = zeros(Float32, RECORD_TIME_STEPS, 64, 64)

interpolator = interpolate(
    (x_interval, y_interval),
    velocity_x,
    Gridded(Linear()),
)


@showprogress "Timestepping ..." for iter in 1:N_TIME_STEPS
    # (1) Apply the forces
    velocity_x_prev .+= force_x * TIME_STEP_LENGTH

    # (2) Self-Advection by backtracing and interpolation
    backtraced_coordinates_x .= mod1.(
        coordinates_x - TIME_STEP_LENGTH * velocity_x_prev,
        x_extent,
    ) 
    backtraced_coordinates_y .= mod1.(
        coordinates_y - TIME_STEP_LENGTH * velocity_y_prev,
        1.0,
    )
    interpolator.coefs .= velocity_x_prev
    velocity_x .= interpolator.(backtraced_coordinates_x, backtraced_coordinates_y)
    interpolator.coefs .= velocity_y_prev
    velocity_y .= interpolator.(backtraced_coordinates_x, backtraced_coordinates_y)

    # (3) Stabilize by subtracting the mean velocities
    velocity_x .-= mean(vec(velocity_x))
    velocity_y .-= mean(vec(velocity_y))

    # (4.1) Transform into Fourier domain
    velocity_x_fft = rfft(velocity_x)
    velocity_y_fft = rfft(velocity_y)

    # (4.2) Diffuse by low-pass filtering
    velocity_x_fft .*= decay
    velocity_y_fft .*= decay

    # (4.3) Compute the Pseudo-Pressure by Divergence in Fourier Domain
    pressure_fft = (
        velocity_x_fft .* normalized_wavenumbers_x
        +
        velocity_y_fft .* normalized_wavenumbers_y
    )

    # (4.4) Project the velocities to be incompressible
    velocity_x_fft -= pressure_fft .* normalized_wavenumbers_x
    velocity_y_fft -= pressure_fft .* normalized_wavenumbers_y

    # (4.5) Transform back into spatial domain
    velocity_x = irfft(velocity_x_fft, n_points_x)
    velocity_y = irfft(velocity_y_fft, n_points_x)

    # (5) Stabilize by subtracting the mean velocities
    velocity_x .-= mean(vec(velocity_x))
    velocity_y .-= mean(vec(velocity_y))

    # (6) Advance in time
    velocity_x_prev = velocity_x
    velocity_y_prev = velocity_y

    # Visualize
    d_u_d_y_fft = im .* wavenumbers_y .* velocity_x_fft
    d_v_d_x_fft = im .* wavenumbers_x .* velocity_y_fft
    curl_fft = d_v_d_x_fft - d_u_d_y_fft
    curl = irfft(curl_fft, n_points_x)

  # curl = sign.(curl) .* sqrt.(abs.(curl) ./ quantile(vec(curl), 0.8))

    if iter % (N_TIME_STEPS/RECORD_TIME_STEPS) == 0
        idx = Int(iter / (N_TIME_STEPS/RECORD_TIME_STEPS))
        curl_history[idx, :, :] .= curl[5:end, 5:end][1:4:end, 1:4:end]

        # display(heatmap(x_interval,y_interval,curl',
        #                 c = :seaborn_icefire_gradient,
        #                 size = (1920, 1080),
        #                 clim = (-5.0, 5.0),
        #                 axis = false,
        #                 showaxis = false,
        #                 legend = :none,
        #                 ticks = false,
        #                 margin = 0.0Plots.mm,
        #                 annotations = (0.06,1.0 - 0.06,Plots.text("$(@sprintf("iter: %05d", iter))",pointsize = 40,color = :white, halign = :left))
        #                )
        #        )

    end

end

NPZ.npzwrite("NSE_Data(Comparison).npy", curl_history)



