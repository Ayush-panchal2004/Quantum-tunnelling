import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from numpy.fft import fft, ifft, fftfreq

# --- 1. PHYSICAL CONSTANTS AND SCALING ---
# For computational simplicity, we use scaled units where:
# h_bar = 1.0 (Planck's constant / 2*pi)
# m = 1.0 (mass of the particle)
H_BAR = 1.0
MASS = 1.0

# --- 2. SIMULATION PARAMETERS ---
N = 512  # Number of spatial grid points
L = 100.0  # Spatial extent (x_max - x_min)
DX = L / N  # Spatial step size
DT = 0.05  # Time step size (chosen for stability and speed)
T_MAX = 50.0  # Total simulation time
FRAMES = int(T_MAX / DT)  # Total number of frames

# Initialize the spatial grid
x = np.linspace(0, L, N, endpoint=False)
# Initialize the momentum grid (k) for Fourier space operations
# This is k = 2 * pi * n / L where n is the frequency index from fftfreq
k = 2 * np.pi * fftfreq(N, DX)

# --- 3. POTENTIAL BARRIER V(x) ---
# Define a finite square potential barrier (V_0 is the height)
V0 = 20.0  # <<< EDITED: Increased V0 to 20.0 to clearly show TUNNELING (E_k < V0)
V_START = 0.6 * L  # Start position of the barrier
V_WIDTH = 0.1 * L  # Width of the barrier


def define_potential(x, V0, x_start, x_width):
    """Creates a finite square potential barrier."""
    V = np.zeros(N, dtype=float)
    barrier_indices = np.where((x >= x_start) & (x <= x_start + x_width))
    V[barrier_indices] = V0
    return V


V = define_potential(x, V0, V_START, V_WIDTH)

# --- 4. INITIAL WAVE PACKET (GAUSSIAN) ---
# The initial wave packet is a Gaussian modulated by a plane wave:
# Psi(x, 0) = A * exp(-(x - x0)^2 / (2*sigma^2)) * exp(i * k0 * x)
X0 = 0.25 * L  # Initial center position of the wave packet
SIGMA = L / 20.0  # Width of the Gaussian wave packet
K0 = 5.0  # Initial wave number (related to momentum p0 = h_bar * k0)
E_KINETIC = H_BAR * K0 ** 2 / (2 * MASS)  # Average initial kinetic energy

# Amplitude A ensures the wavefunction is normalized (integral of |Psi|^2 = 1)
# Normalization factor for Gaussian: A = (1 / (sigma * sqrt(pi)))^(1/2)
A = (1.0 / (SIGMA * np.sqrt(np.pi))) ** 0.5

# Initial Gaussian Wave Function
Psi0 = A * np.exp(-(x - X0) ** 2 / (2.0 * SIGMA ** 2)) * np.exp(1j * K0 * x)
# Normalize the initial state just in case
Psi0 /= np.sqrt(np.sum(np.abs(Psi0) ** 2) * DX)
Psi = Psi0.copy()

# --- 5. SPLIT-STEP FOURIER METHOD (SSFM) OPERATORS ---
# The TDSE is solved by alternating between the potential and kinetic energy operators.

# 5a. Potential (Position) Operator U_V(x, dt) = exp(-i * V(x) * dt / H_BAR)
# We calculate the half-step potential operator for the symmetric SSFM
U_V_HALF = np.exp(-1j * V * (DT / (2.0 * H_BAR)))

# 5b. Kinetic (Momentum) Operator U_T(k, dt) = exp(-i * (h_bar*k^2 / 2m) * dt / H_BAR)
# Note: The H_BAR in the denominator cancels the H_BAR in the numerator of the kinetic term.
# U_T = exp(-i * (H_BAR * k**2 / (2 * MASS)) * DT / H_BAR)
U_T_FULL = np.exp(-1j * (H_BAR * k ** 2 / (2.0 * MASS)) * DT / H_BAR)


def ssvm_step(psi, U_V_half, U_T_full):
    """
    Performs one time step using the symmetric Split-Step Fourier Method.
    1. Half-step potential (Position space)
    2. Full-step kinetic (Momentum space via FFT/IFFT)
    3. Half-step potential (Position space)
    """
    # 1. Half-step Potential (Position space)
    psi = psi * U_V_half

    # 2. Full-step Kinetic (Momentum space)
    psi_k = fft(psi)  # Forward FFT (Position -> Momentum)
    psi_k = psi_k * U_T_full  # Apply Kinetic Operator
    psi = ifft(psi_k)  # Inverse IFFT (Momentum -> Position)

    # 3. Half-step Potential (Position space)
    psi = psi * U_V_half

    return psi


# --- 6. ANIMATION SETUP ---

fig, ax = plt.subplots(figsize=(10, 6))
plt.style.use('dark_background')
fig.suptitle(f"Quantum Wave Packet encountering Potential Barrier ($V_0 = {V0:.2f}, E_k = {E_KINETIC:.2f}$)",
             fontsize=14, color='#a0a0ff')

# Plot the Potential V(x) as a static background
ax.plot(x, V, color='red', linewidth=2, label='Potential $V(x)$')
ax.fill_between(x, 0, V, color='red', alpha=0.2)

# Initialize the plot for the probability density |Psi|^2
line_psi, = ax.plot([], [], color='cyan', linewidth=2, label='Probability Density $|\Psi|^2$')
# Initialize the plot for the real part of Psi (optional, but nice for visual)
line_real, = ax.plot([], [], color='lime', linewidth=1, linestyle='--', alpha=0.5, label='Re($\Psi$)')

# Set axes limits and labels
ax.set_xlim(0, L)
max_prob = np.max(np.abs(Psi0) ** 2) / DX  # Calculate max density for scaling
ax.set_ylim(-0.2 * V0, 1.2 * V0 + max_prob * 1.5)  # Dynamic Y-limit
ax.set_xlabel('Position $x$', fontsize=12)
ax.set_ylabel('Probability Density and Potential', fontsize=12)
ax.legend(loc='upper right')
ax.grid(True, linestyle=':', alpha=0.6)

# Time label
time_text = ax.text(0.05, 0.95, '', transform=ax.transAxes, color='white', fontsize=10)


def init():
    """Initialization function for the animation."""
    line_psi.set_data([], [])
    line_real.set_data([], [])
    time_text.set_text('')
    return line_psi, line_real, time_text


def animate(i):
    """
    The main animation function, called for each frame.
    i is the frame number (not time).
    """
    global Psi

    # Calculate the probability density for plotting: P(x) = |Psi(x)|^2
    Prob_Density = np.abs(Psi) ** 2

    # Check if the wave packet has left the simulation space
    if np.sum(Prob_Density) * DX < 0.01:
        print(f"Stopping early: Wave packet escaped or decayed at t = {i * DT:.2f}")
        return init()  # Return initial state to stop drawing updates

    # Plotting:
    # Scale Probability Density to fit within the potential plot height
    # Max Y value will be around V0 + 1.5 * max_Prob_Density_scaled
    scaling_factor = V0 / (np.max(Prob_Density) * 1.5 + 1e-9)
    Prob_Density_scaled = Prob_Density * scaling_factor

    # Update the lines
    line_psi.set_data(x, Prob_Density_scaled)
    # Scale Real Part of Psi to fit as well
    line_real.set_data(x, np.real(Psi) * scaling_factor * 0.5)

    # Advance the state vector Psi by one time step
    Psi = ssvm_step(Psi, U_V_HALF, U_T_FULL)

    # Update the time display
    current_time = i * DT
    time_text.set_text(f'Time $t$ = {current_time:.2f} (Total Prob: {np.sum(Prob_Density) * DX:.4f})')

    return line_psi, line_real, time_text


# Create the animation object
# interval=50 means 50ms delay between frames
ani = animation.FuncAnimation(fig, animate, frames=FRAMES, init_func=init,
                              interval=50, blit=True, repeat=False)

# To display the animation, you might need to save it or show the plot
# If running in a script, use plt.show()
# If running in a Jupyter/Colab environment, you might need to save it first:
# ani.save('quantum_tunneling.gif', writer='pillow', fps=20)
plt.show()
