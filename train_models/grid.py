"""Index map between the parameter dof vector (8321) and an image, used by the convolutional networks (needs the dolfin env).

The parameter mesh is 64x64 squares with crossed diagonals: 65^2 vertices + 64^2 square centres = 8321 dofs.
Image (2, 65, 65): channel 0 = vertex values, channel 1 = centre values (cell (i, j) -> pixel (i, j); last row/col stay 0).
Saves GRID = flat index of every dof into the 2*65*65 image.      python grid.py
"""
import numpy as np

from paths import GRID

H = 65


def dof_grid(Vh):
    X = Vh.tabulate_dof_coordinates()
    lo, hi = X.min(0), X.max(0)                                         # the (PML) box of the parameter mesh
    g = np.round((X - lo) / (hi - lo) * 2 * (H - 1)).astype(int)         # half-cell integer coordinates, 0 .. 128
    assert np.abs((X - lo) / (hi - lo) * 2 * (H - 1) - g).max() < 1e-6, "dofs are not on the expected half-cell lattice"
    centre = (g[:, 0] % 2 == 1) & (g[:, 1] % 2 == 1)
    assert ((g % 2 == 0).all(1) | centre).all()
    ix, iy = g[:, 0] // 2, g[:, 1] // 2                                  # floor: centre (2i+1, 2j+1) -> (i, j)
    idx = centre * H * H + iy * H + ix
    assert len(np.unique(idx)) == len(idx) == 8321
    return idx


if __name__ == "__main__":
    from pde import load_pde
    idx = dof_grid(load_pde().prior.Vh)
    np.save(GRID, idx)
    print("saved", GRID, idx.shape)
