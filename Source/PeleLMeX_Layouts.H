#ifndef PELELM_LAYOUTS_H
#define PELELM_LAYOUTS_H

// Component layouts of PeleLMeX's multi-component containers other than the
// state (whose layout is PeleLMeX_Index.H). Use these names rather than
// NUM_SPECIES + k offsets: the same offset means different things in
// different containers. Unscoped enums in namespaces, rather than constexpr
// variables, so that device code never ODR-uses them.

#include <mechanism.H>
#include <PeleLMeX_Index.H>

// Code copies, advects and redistributes these state ranges as single
// blocks: velocity + density, species + rhoH, rhoH + T + rhoRT (+ nE + phiV).
// Guards edits to PeleLMeX_Index.H that would split a block.
static_assert(VELX == 0 && DENSITY == AMREX_SPACEDIM, "velocity, density");
static_assert(
  FIRSTSPEC == DENSITY + 1 && RHOH == FIRSTSPEC + NUM_SPECIES &&
    TEMP == RHOH + 1 && RHORT == TEMP + 1,
  "density, species, rhoH, T, rhoRT must be contiguous");
#ifdef PELE_USE_PLASMA
static_assert(NE == RHORT + 1 && PHIV == NE + 1, "nE, phiV must follow rhoRT");
#endif

// Diffusion terms (Dn, Dnp1, Dhat) and diffusion fluxes
namespace DiffComp {
enum : int {
  Spec = 0,                   // [0, NUM_SPECIES): species
  Temp = NUM_SPECIES,         // temperature: - lambda grad T
  DiffDiff = NUM_SPECIES + 1, // differential diffusion: sum_k h_k Flux_k
  NComp = NUM_SPECIES + 2
};
} // namespace DiffComp

// Cell-centred transport coefficients (LevelData::diff_cc)
namespace TransComp {
enum : int {
  RhoD = 0,                // [0, NUM_SPECIES): species diffusivities
  Lambda = NUM_SPECIES,    // thermal conductivity
  Mu = NUM_SPECIES + 1,    // viscosity
  Soret = NUM_SPECIES + 2, // [Soret, Soret + NUM_SPECIES): with use_soret
  NComp = NUM_SPECIES + 2, // without use_soret
  NCompSoret = 2 * NUM_SPECIES + 2
};
constexpr int
nComp(bool use_soret)
{
  return use_soret ? NCompSoret : NComp;
}
} // namespace TransComp

// Scalar advection edge states: density, species, rhoH, T, in state order
namespace AdvEdgeComp {
enum : int {
  Rho = 0,
  RhoY = FIRSTSPEC - DENSITY, // [RhoY, RhoY + NUM_SPECIES)
  RhoH = RHOH - DENSITY,
  Temp = TEMP - DENSITY,
  NComp = TEMP - DENSITY + 1
};
} // namespace AdvEdgeComp

// Scalar advection fluxes and their divergence: species, rhoH, in state order
// (the state range [FIRSTSPEC, RHOH])
namespace AdvFluxComp {
enum : int {
  RhoY = 0, // [0, NUM_SPECIES)
  RhoH = RHOH - FIRSTSPEC,
  NComp = RHOH - FIRSTSPEC + 1
};
} // namespace AdvFluxComp

// Chemistry state: the state slice [FIRSTSPEC, RHORT]
namespace ChemComp {
enum : int {
  RhoY = 0, // [0, NUM_SPECIES)
  RhoH = RHOH - FIRSTSPEC,
  Temp = TEMP - FIRSTSPEC,
  NComp = RHORT - FIRSTSPEC + 1
};
} // namespace ChemComp

// External forcing of the chemistry
namespace ForceComp {
enum : int {
  RhoY = 0, // [0, NUM_SPECIES)
  RhoH = NUM_SPECIES,
#ifdef PELE_USE_PLASMA
  nE = NUM_SPECIES + 1,
  NComp = NUM_SPECIES + 2
#else
  NComp = NUM_SPECIES + 1
#endif
};
} // namespace ForceComp

#endif
