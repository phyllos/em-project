import numpy as np
import matplotlib.pyplot as plt
from scipy.special import j1

# ============================================================
# Problem background:
# This script plots the normalized angular distribution for the
# radiation from a circular current loop.
#
# For arbitrary ka, the angular distribution is proportional to
#     J1^2(ka sin(theta))
# where:
#   - J1 is the Bessel function of the first kind, order 1
#   - k = omega / c
#   - a is the loop radius
#
# We normalize the distribution by dividing by its maximum value,
# so the largest value becomes 1:
#
#     F(theta) = J1^2(ka sin(theta)) / max[J1^2(ka sin(theta))]
#
# This makes it easier to compare shapes for different ka.
#
# Physical meaning of ka:
#   ka = 2*pi*a / lambda
# It tells us how large the loop is compared with the wavelength.
#
# Special cases:
#   - ka << 1 : small-loop limit, behaves like a magnetic dipole
#               and the pattern approaches sin^2(theta)
#   - ka = 1.8412 : close to the first maximum of J1(x)
#   - ka = 3.8317 : first zero of J1(x), so the equatorial
#                   direction becomes a node
# ============================================================

# For a polar plot, we usually plot from 0 to 2*pi
theta = np.linspace(0, 2 * np.pi, 2000)

def normalized_pattern(ka, theta_array):
    """
    Return the normalized angular distribution:
        F(theta) = J1^2(ka sin(theta)) / max_theta[J1^2(ka sin(theta))]
    
    Parameters
    ----------
    ka : float
        Dimensionless size parameter ka = omega*a/c.
    theta_array : numpy array
        Angular values used for plotting.
    """
    values = j1(ka * np.sin(theta_array))**2
    max_value = np.max(values)

    # Avoid division by zero just in case
    if max_value == 0:
        return values

    return values / max_value


# ------------------------------------------------------------
# Choose several representative ka values
# 0.1 represents the ka << 1 limit
# ------------------------------------------------------------
ka_values = [0.1, 1.8412, 3.8317]
labels = [
    r"$ka \ll 1$  (shown as $ka=0.1$)",
    r"$ka = 1.8412$",
    r"$ka = 3.8317$"
]

# ------------------------------------------------------------
# Create polar plot
# ------------------------------------------------------------
fig = plt.figure(figsize=(7, 7))
ax = fig.add_subplot(111, projection="polar")

for ka, label in zip(ka_values, labels):
    F = normalized_pattern(ka, theta)
    ax.plot(theta, F, linewidth=2, label=label)

# ------------------------------------------------------------
# Figure formatting
# ------------------------------------------------------------
ax.set_title(
    "Normalized Angular Distribution of a Circular Current Loop\n"
    r"$F(\theta)=J_1^2(ka\sin\theta)/\max[J_1^2(ka\sin\theta)]$",
    pad=20
)

# Set radial axis range
ax.set_rmax(1.05)
ax.set_rticks([0.25, 0.50, 0.75, 1.00])

# Legend
ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15))

plt.tight_layout()
plt.show()


