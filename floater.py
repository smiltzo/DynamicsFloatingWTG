import numpy as np

# –––––––––––––––––
# Data
# –––––––––––––––––

mass_floater = 1.0897e7          # kg
z_cm_floater = -105.95        # m
inertia_floater = 1.1627e10   # kg m2
mass_tower = 5.4692e5            # kg
z_cm_tower = 56.40          # m
inertia_tower = 4.2168e8    # kg m2
mass_nacelle = 446_036.0        # kg
mass_rotor = 227_962.0         # kg
z_hub = 119.0                 # m
diameter_spar = 6.0           # m
z_spar_bottom = -120.0              # m
Cm, Cd = 1.0, 0.6
water_density = 1025.0        # kg/m3
g = 9.81
water_depth = 320.0          # m
K_mooring = 667000.0        # N/m
z_mooring = -60.0            # m

# –––––––––––––––––
# Find Center of mass

def center_of_mass():
    mass_array = np.array([mass_floater, mass_tower, mass_nacelle, mass_rotor])
    z_cm_array = np.array([z_cm_floater, z_cm_tower, z_hub, z_hub])
    return np.sum(mass_array * z_cm_array) / np.sum(mass_array)

def total_inertia():
    I1 = mass_floater * z_cm_floater**2
    I2 = mass_tower * z_cm_tower**2
    I3 = mass_nacelle * z_hub**2 + mass_rotor * z_hub**2
    return inertia_floater + inertia_tower + I1 + I2 + I3

print(f"\nCenter of Mass: {center_of_mass():.4f} m\n")