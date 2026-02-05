# hpc-photonic-crystal-simulation
# -----------------------------
# Version 5 – 3D TM Band Structure using MPI
# -----------------------------
import meep as mp
from meep import mpb
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-GUI backend for MPI
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpi4py import MPI
import time

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()  # Total MPI processes

# Lattice and geometry
a = 1
r = 0.2
eps = 12
resolution = 32
num_bands = 12

lattice = mp.Lattice(
    basis1=mp.Vector3(1, 0, 0),
    basis2=mp.Vector3(0.5, np.sqrt(3)/2, 0),
    size=mp.Vector3(1, 1, 0)
)

geometry = [mp.Cylinder(radius=r, height=mp.inf, material=mp.Medium(epsilon=eps))]

# k-grid for 3D band surface

kx_vals = np.linspace(0, 1, 30)
ky_vals = np.linspace(0, 1, 30)
kx_grid, ky_grid = np.meshgrid(kx_vals, ky_vals)

# Divide k-points among MPI processes
k_points_list = [(i, j) for i in range(len(kx_vals)) for j in range(len(ky_vals))]
my_k_points = k_points_list[rank::size]  # Simple round-robin distribution

# Compute TM frequencies

start_time = time.time()
freqs_grid = np.zeros((len(kx_vals), len(ky_vals), num_bands))

for (i, j) in my_k_points:
    k_point = mp.Vector3(kx_vals[i], ky_vals[j], 0)
    ms = mpb.ModeSolver(
        geometry=geometry,
        geometry_lattice=lattice,
        k_points=[k_point],
        resolution=resolution,
        num_bands=num_bands
    )
    ms.run_tm()
    freqs_grid[i, j, :] = ms.all_freqs[0]


# Gather results from all processes

freqs_grid_total = np.zeros_like(freqs_grid)
comm.Reduce(freqs_grid, freqs_grid_total, op=MPI.SUM, root=0)


# Plot 3D band structure (only rank 0)

if rank == 0:
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection='3d')

    for b in range(num_bands):
        ax.plot_surface(kx_grid, ky_grid, freqs_grid_total[:, :, b],
                        cmap='viridis', alpha=0.7)

    ax.set_xlabel("kx (fractional)")
    ax.set_ylabel("ky (fractional)")
    ax.set_zlabel("Frequency (c/a)")
    ax.set_title("Triangular Lattice Photonic Crystal 3D Band Structure (TM) – MPI")
    plt.tight_layout()
    plt.savefig("triangular_band_3D_tm_v5_mpi.png", dpi=300)
    print("Saved: triangular_band_3D_tm_v5_mpi.png")

end_time = time.time()
if rank == 0:
    print(f"Total elapsed run time = {end_time - start_time:.4f} s")

