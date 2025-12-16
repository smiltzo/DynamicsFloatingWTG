import hydroKinematics as hydro
import kSolve
import waveSpectrum
import numpy as np
import matplotlib.pyplot as plt

# Initial Data
waterDepth = 30.0
monoDiameter = 6.0

# Regular waves data
waveHeight = 6.0
wavePeriod = 12.0

waveNumber = kSolve.get_wave_length(omega=2*np.pi/wavePeriod, h=waterDepth)
waveLength = 2*np.pi / waveNumber
print(f"\nWave length at above conditions is {waveLength[0]:.3f}m\n")

tTot = 360.0                 # Seconds
dt = 0.2                    # Seconds
time = np.arange(dt, tTot, dt)

nPoints = 40                # Points along the vertical line

# Where to compute the hydrodynamics
x = 0.0             # Placeholder for horizontal position
z = np.linspace(-waterDepth, 0, nPoints)              # Get velocity at water surface
waves = hydro.RegularWaves(t=time, x=x, z=z, omega=2*np.pi/wavePeriod, k=waveNumber, H=waveHeight, h=waterDepth)
waves.free_surface_elevation()
waves.horizontal_velocity()
waves.horizontal_acceleration()


# Plot results
plt.style.use('ggplot')
tPlot = waves.t.squeeze()

fig, (ax1, ax2) = plt.subplots(2,1, figsize=(12,7))
ax1.plot(waves.t.T, waves.eta.T, lw=1.5)
ax1.set_ylabel(r"FSE $\eta$ (m)")

ax2.plot(tPlot, waves.u[-1, :], label=r"Velocity $(m/s)$", lw=1.5)
ax2.plot(tPlot, waves.udot[-1, :], label=r"Acceleration $(m/s^2)$", lw=1.5)
ax2.legend()
ax2.set_xlabel(r"Time (s)")
ax2.set_ylabel(r"Horizontal Kinematics $u$, $\dot{u}$")

# fig.tight_layout()
plt.show()

morisonForce, moments = waves.morison_force(Cd=1.0, Cm=2.0, bodyDiameter=monoDiameter)
fig, (ax1, ax2) = plt.subplots(2,1, figsize=(12, 7))
ax1.plot(tPlot, morisonForce, lw=1.75)
ax1.set_ylabel(r"Morison Force (N)")

ax2.plot(tPlot, moments, lw=2)
ax2.set_xlabel(r"Time (s)")
ax2.set_ylabel(r"Overturning Moment (Nm)")
plt.show()


frequency, jonswap = waveSpectrum.jonswap(7.77, 12.43, 1/3600)
fig, ax = plt.subplots(figsize=(9,5))
ax.plot(frequency, jonswap, lw=2)
ax.set_xlabel(r"Frequency $f$ (Hz)")
ax.set_ylabel(r"Jonswap $S_{\sigma}(f)$ (m$^2$/s)")
plt.show()


a = 0