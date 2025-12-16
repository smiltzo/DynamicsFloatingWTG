import numpy as np
import hydroKinematics as hyd
import matplotlib.pyplot as plt
import kSolve
import waveSpectrum

# Initial Data
waterDepth = 30.0
monoDiameter = 6.0

# Regular waves data
waveHeight = 6.0
wavePeriod = 12.0

# Points along the vertical line
nPoints = 40          

Hs, Tp, df = 7.77, 12.43, 1/3600

# Where to compute the hydrodynamics
x = 0.0                                               # Placeholder for horizontal position
z = np.linspace(-waterDepth, 0, nPoints)              # Get velocity at water surface

freq, amp, _ = waveSpectrum.jonswap(Hs, Tp, df)
waves = hyd.IrregularWaves(freq, amp, waterDepth, monoDiameter, z)

waves.free_surface_elevation()
waves.horizontal_velocity()
waves.vertical_velocity()
waves.horizontal_acceleration()
waves.vertical_acceleration()
F_morison, M_morison = waves.morison_force(Cd=1.0, Cm=2.0)
debug = True

plt.style.use('ggplot')
tPlot = waves.t.squeeze()
fig, (ax1, ax2) = plt.subplots(2,1, figsize=(9,5))
ax1.plot(tPlot, waves.u[-1, :], label=r'$\phi_u$')
ax1.plot(tPlot, waves.w[-1, :], label=r'$\phi_w$')
ax1.set_xlabel(r"Time")
ax1.set_ylabel(r"Velocity (m/s)")
ax1.legend()

ax2.plot(tPlot, F_morison, label=r"Force")
ax3 = ax2.twinx()
ax3.plot(tPlot, M_morison, label=r"Moment")
ax2.set_xlabel(r"Time")
ax2.set_ylabel(r"Force (N)")
ax3.set_ylabel(r"Moment (Nm)")
plt.show()

print(f"\nSTandard deviation of the Force: {np.std(F_morison)}\n")
print(f"\nSTandard deviation of the Force: {np.std(M_morison)}\n")