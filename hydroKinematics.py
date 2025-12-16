import numpy as np
import kSolve

class RegularWaves:

    def __init__(self,
                 t: np.ndarray,
                 x: float, z: float | np.ndarray,
                 omega: float, k: float, H: float, h: float) -> None:
        
        # Arrays
        self.x = x

        t = np.asarray(t)
        self.t = t[np.newaxis, :]   

        z = np.atleast_1d(z)             # shape (nz,)
        self.z = z[:, np.newaxis]        # shape (nz, 1)

        # Scalars
        self.omega = omega      # Wave frequency
        self.k = k              # Wave length
        self.H = H              # Wave height
        self.h = h              # Water depth

        # Computed quantities
        self.eta = None
        self.u = None           # Horizontal acceleration
        self.w = None           # Vertical acceleration
        self.udot = None
        self.wdot = None

    def free_surface_elevation(self):
        self.eta = self.H / 2 * np.cos(self.omega * self.t - self.k * self.x)
        return self.eta

    def horizontal_velocity(self):
        self.u = self.omega * self.H / 2 * np.cosh(self.k * (self.z + self.h)) / np.sinh(self.k * self.h) * np.cos(self.omega * self.t - self.k * self.x)
        return self.u

    def vertical_velocity(self):
        self.w = -self.omega * self.H / 2 * np.sinh(self.k * (self.z + self.h)) / np.sinh(self.k * self.h) * np.sin(self.omega * self.t - self.k * self.x)
        return self.w
    
    def horizontal_acceleration(self):
        self.udot = -self.omega**2 * self.H / 2 * np.cosh(self.k * (self.z + self.h)) / np.sinh(self.k * self.h) * np.sin(self.omega * self.t - self.k * self.x)
        return self.udot
        
    def vertical_acceleration(self):
        self.wdot = self.omega**2 * self.H / 2 * np.cosh(self.k * (self.z + self.h)) / np.sinh(self.k * self.h) * np.cos(self.omega * self.t - self.k * self.x)
        return self.wdot

    
    def _drag_force(self, Cd: float, bodyDiameter: float,
                   waterDensity: float = 1030.0) -> float:
        return 0.5 * waterDensity * Cd * bodyDiameter * abs(self.u) * self.u
    
    def _inertia_force(self, Cm: float, bodyDiameter: float, waterDensity: float = 1030.0,
                      nPoints: int = 40) -> float:
        return waterDensity * Cm * (np.pi * bodyDiameter**2)/4 * self.udot
    
    def _element_morison_force(self, Cd: float, Cm: float, bodyDiameter, waterDensity: float = 1030.0) -> float:

        dragForce = self._drag_force(Cd, bodyDiameter, waterDensity)
        inerForce = self._inertia_force(Cm, bodyDiameter, waterDensity)

        return dragForce + inerForce
    
    def morison_force(self, Cd: float, Cm: float, bodyDiameter: float,
                   waterDensity: float = 1030.0, nPoints: int = 40):
        """
        Compute Morison force. Handles both scalar z and array z.
        Ensures horizontal and vertical velocities/accelerations are updated
        for each z-location.
        """

        # z is a scalar 
        if np.isscalar(self.z):

            # Compute fresh velocities + accelerations at this z
            self.horizontal_velocity()
            self.vertical_velocity()
            self.horizontal_acceleration()
            self.vertical_acceleration()

            # Local force
            return self._element_morison_force(Cd, Cm, bodyDiameter, waterDensity)


        # z is an array 
        else:
            z_array = np.asarray(self.z) + self.eta
            forces = np.zeros((z_array.shape[0], self.t.shape[1]))
            moments = np.zeros_like(forces)

            original_z = self.z

            for i, z_i in enumerate(z_array):

                # Update z
                self.z = z_i

                self.horizontal_velocity()
                self.vertical_velocity()
                self.horizontal_acceleration()
                self.vertical_acceleration()

                # Compute local force
                forces[i, :] = self._element_morison_force(
                    Cd, Cm, bodyDiameter, waterDensity
                )
                moments[i, :] = forces[i, :] * z_i

            self.z = original_z

            # Integrate force along the vertical axis
            F_total = np.trapezoid(forces, z_array, axis=0)
            M_total = np.trapezoid(moments, z_array, axis=0)

            return F_total, M_total



class IrregularWaves:

    def __init__(self,
                 frequency: np.ndarray, amplitude: np.ndarray,
                 h: float, D: float,
                 z: float | np.ndarray, x: float | np.ndarray = 0.0,
                 phaseSeed: int = 42):
        self.nSteps = len(frequency)

        # Wave kinematics arrays
        self.f = frequency
        self.a = amplitude
        self.omega =  2 * np.pi * self.f

        # Scalars
        self.h = h
        self.D = D

        # Time
        df = np.mean(np.diff(frequency))
        tTot = 1 / df
        self.t = np.linspace(0, tTot, self.nSteps)

        # Space
        self.x = x
        self.z = z

        # Random phases
        self.phases = np.random.uniform(0, 2*np.pi, self.nSteps)

        # Wave Numbers
        self.waveNumbers = self._get_wave_numbers()

        # Bool
        self.areReshaped = False
        self.areKinematicsReady = False

    def _get_wave_numbers(self) -> np.ndarray:
        k = kSolve.get_wave_length(self.omega, self.h)
        self.waveNumbers = k
        return self.waveNumbers
    
    def _reshape_arrays(self):
        self.omega = self.omega.reshape(-1, 1)
        self.a = self.a.reshape(-1,1)
        self.t = np.atleast_2d(self.t)
        self.phases = self.phases.reshape(-1,1)
        self.waveNumbers = self.waveNumbers.reshape(-1,1)
        self.areReshaped = True

    def _preliminary_kinematics_computation(self) -> np.ndarray:
        if not self.areReshaped:
            self._reshape_arrays()

        z = np.atleast_1d(self.z).reshape(1, -1)
        k = self.waveNumbers
        w = self.omega
        a = self.a
        T = self.t

        self._depth = np.cosh(k * (z + self.h)) / np.sinh(k * self.h)   # (N,nz)
        self._phase = w * T - k * self.x + self.phases

        self.areKinematicsReady = True

    def free_surface_elevation(self) -> np.ndarray:
        if not self.areReshaped:
            self._reshape_arrays()

        phase = self.omega @ self.t + self.phases            
        eta_all = self.a * np.cos(phase)                     # (nf,nt)
        self.eta = np.sum(eta_all, axis=0)                   # sum over frequencies
        return self.eta
    


    def horizontal_velocity(self) -> np.ndarray:
        if not self.areReshaped:
            self._reshape_arrays()

        if not self.areKinematicsReady:
            self._preliminary_kinematics_computation()

        z = np.atleast_1d(self.z).reshape(1, -1)
        k = self.waveNumbers
        w = self.omega
        a = self.a
        T = self.t

        u_all = (np.cos(self._phase) * a * w)[:, :, None] * self._depth[:, None, :]
        self.u = 0.5 * np.sum(u_all, axis=0).T   # (nz,nt)

        if np.isscalar(self.z):
            self.u = self.u.squeeze(0)

        return self.u


    def vertical_velocity(self) -> np.ndarray:
        if not self.areReshaped:
            self._reshape_arrays()

        if not self.areKinematicsReady:
            self._preliminary_kinematics_computation()

        z = np.atleast_1d(self.z).reshape(1, -1)
        k = self.waveNumbers
        w = self.omega
        a = self.a
        T = self.t

        w_all = (np.sin(self._phase) * a * w)[:, :, None] * self._depth[:, None, :]
        self.w = -0.5 * np.sum(w_all, axis=0).T   # (nz,nt)

        if np.isscalar(self.z):
            self.w = self.w.squeeze(0)

        return self.w
    
    def horizontal_acceleration(self):
        if not self.areReshaped:
            self._reshape_arrays()

        if not self.areKinematicsReady:
            self._preliminary_kinematics_computation()

        z = np.atleast_1d(self.z).reshape(1, -1)
        k = self.waveNumbers
        w = self.omega
        a = self.a
        T = self.t

        depth = self._depth
        phase = -np.sin(self._phase)

        udot_all = -0.5 * (phase * a * w**2)[:, :, None] * depth[:, None, :]
        self.udot = np.sum(udot_all, axis=0).T

        if np.isscalar(self.z):
            self.udot = self.udot.squeeze(0)

        return self.udot


    def vertical_acceleration(self):
        if not self.areReshaped:
            self._reshape_arrays()

        if not self.areKinematicsReady:
            self._preliminary_kinematics_computation()

        z = np.atleast_1d(self.z).reshape(1, -1)
        k = self.waveNumbers
        w = self.omega
        a = self.a
        T = self.t
    
        depth = self._depth
        phase = -np.cos(w * T - k * self.x + self.phases.reshape(-1, 1))
    
        wdot_all = (phase * a * w**2)[:, :, None] * depth[:, None, :]
        self.wdot = np.sum(wdot_all, axis=0).T
    
        if np.isscalar(self.z):
            self.wdot = self.wdot.squeeze(0)

        return self.wdot
    
    def _drag_force(self, Cd, D, rho=1030.0):
        return 0.5 * rho * Cd * D * np.abs(self.u) * self.u
    
    
    def _inertia_force(self, Cm, D, rho=1030.0):
        A = np.pi * D**2 / 4
        return rho * Cm * A * self.udot
    
    
    def _element_morison_force(self, Cd, Cm, D, rho=1030.0):
        return self._drag_force(Cd, D, rho) + self._inertia_force(Cm, D, rho)
    
    
    def morison_force(self, Cd, Cm, rho=1030.0):
        self.horizontal_velocity()
        self.horizontal_acceleration()
    
        z = np.atleast_1d(self.z).reshape(-1, 1)
    
        Fz = self._element_morison_force(Cd, Cm, self.D, rho)   # (nz,nt)
        Mz = Fz * z
    
        F_total = np.trapezoid(Fz, z.squeeze(), axis=0)
        M_total = np.trapezoid(Mz, z.squeeze(), axis=0)
    
        return F_total, M_total
        


    
    