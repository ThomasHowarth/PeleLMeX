## Soret Isothermal wall test

2D case of periodic channel with isothermal walls and Soret effects enabled. Test to ensure zero species flux at walls.

With EB (`USE_EB=TRUE`), `isothermal-soret-pipe.inp` (2D, a channel between two
EB walls) and `isothermal-soret-pipe-3d.inp` (3D, a pipe along x) run the same
check with isothermal EB walls, where the species get inhomogeneous Neumann
conditions on the EB (the wall temperature follows the `eb2` geometry).
The Fickian EB flux then balances the Soret and Wbar EB fluxes, so each species
is conserved only if the three are consistent: dropping the Soret EB flux makes
H2 drift by about 3e-8 in 10 steps, far above the 1e-13 tolerance. Leaving out
all three (the zero-flux treatment used before EB Neumann conditions) also
conserves the species, so this check cannot catch wrong normal gradients that
keep the net EB flux at zero.
