# task 1a
"""
from scipy.integrate import ode
import numpy as np
import matplotlib.pyplot as plt

# Define the ODE function
def ode_function(t, v):
    return v * (v - 0.5) * (1 - v)

# Set initial conditions
v0 = [0.49, 0.7]

# Set up the ODE solver
r = ode(ode_function).set_integrator('vode', method='bdf', with_jacobian=True)
r.set_initial_value(v0, t=0)

# Set up time points for simulation
t_end = 125
dt = 0.01
time_points = np.linspace(0, t_end, int(t_end/dt)+1)  # Ensure the correct number of points

# Simulate the ODE
solution = [v0]
while r.successful() and r.t < t_end:
    r.integrate(r.t + dt)
    solution.append(r.y)

# Extract the solution for plotting
solution = np.array(solution)

time_points = time_points[:solution[:,0].shape[0]]

file = open('output.dat','w')


# Plot the results
plt.plot(time_points, solution[:, 0], label='v[0]')
plt.plot(time_points, solution[:, 1], label='v[1]')
plt.xlabel('Time')
plt.ylabel('v')
plt.title('ODE Simulation: v\' = v(v-0.5)(1-v)')
plt.legend()
plt.show()

"""
#task 1b

import numpy as np
import matplotlib.pyplot as plt

def PsiSimple(v, a, b):
    """
    The mapping from the R1 v space to the R2 Simple space.

    Parameters:
    - v: 1-dimensional numpy array, the input point
    - a: scaling factor for the first component
    - b: scaling factor for the second component

    Returns:
    - 2-dimensional numpy array, the mapping onto the R2 space
    """
    x = a * np.cos(np.pi * v)
    y = b * np.sin(np.pi * v)
    return np.array([x, y])

# Example usage:
a = 1
b = 1

# Generate v values in the range [0, 2*pi)
v_values = np.linspace(0, 100, 1000)

# Compute PsiSimple(v) for each v
result_values = np.array([PsiSimple(v, a, b) for v in v_values])

# Plotting
plt.plot(result_values[:, 0], result_values[:, 1], label='PsiSimple(v)')
plt.xlabel('x')
plt.ylabel('y')
plt.title('PsiSimple(v) for Different Values of v')
plt.legend()
plt.show()