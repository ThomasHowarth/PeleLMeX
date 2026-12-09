#ifndef PELELM_PROB_H
#define PELELM_PROB_H

#include <AMReX_Geometry.H>
#include <AMReX_FArrayBox.H>
#include <AMReX_SPACE.H>

#include <PeleLMeX_ProblemSpecificFunctions.H>
#include "PeleLMeX_Index.H"
#include "PMFData.H"
#include "PelePhysics.H"

struct MyProbParm : public ProbParmDefault
{
  amrex::Real Vin = 10.0;
  amrex::Real Thigh = 700.0;
  amrex::Real Tlow = 300.0;
  amrex::Real phi = 1.0;
  // EB pipe (EB builds, from the eb2 inputs): walls at y = pipe_center[0] +-
  // pipe_radius (in 3D a cylinder along x centred at (y, z) = pipe_center),
  // isothermal with T linear in y from Tlow (bottom) to Thigh (top), the
  // initial temperature profile. pipe_radius <= 0: the domain walls.
  amrex::Real pipe_radius = 0.0;
  amrex::Real pipe_center[2] = {0.0, 0.0};

  int bathID{-1};
  int fuelID{-1};
  int oxidID{-1};
};

// Temperature linear in y between the walls: those of the EB pipe, or the
// domain y boundaries
AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
amrex::Real
wall_temperature_profile(
  const amrex::Real y,
  amrex::GeometryData const& geomdata,
  MyProbParm const& prob_parm)
{
  amrex::Real y_low = geomdata.ProbLo()[1];
  amrex::Real Ly = geomdata.ProbHi()[1] - y_low;
  if (prob_parm.pipe_radius > 0.0) {
    y_low = prob_parm.pipe_center[0] - prob_parm.pipe_radius;
    Ly = 2.0 * prob_parm.pipe_radius;
  }
  const amrex::Real f = amrex::Clamp((y - y_low) / Ly, 0.0, 1.0);
  // Same operation order as the original channel profile
  return f * (prob_parm.Thigh - prob_parm.Tlow) + prob_parm.Tlow;
}

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
void
set_Y_from_Phi(MyProbParm const& prob_parm, amrex::Real Y[])
{
  amrex::Real phi = prob_parm.phi;
  auto eos = pele::physics::PhysicsType::eos();
  amrex::Real Xt[NUM_SPECIES] = {0.0};
  amrex::Real a = 0.0;
  switch (prob_parm.fuelID) {
#if defined(H2_ID)
  case H2_ID:
    a = 0.5;
    break;
#endif
#if defined(CH4_ID)
  case CH4_ID:
    a = 2.0;
    break;
#endif
  default:
    amrex::Abort("fuelID not defined");
  }

  Xt[prob_parm.oxidID] = 1.0 / (1.0 + phi / a + 0.79 / 0.21);
  Xt[prob_parm.fuelID] = phi * Xt[prob_parm.oxidID] / a;
  Xt[prob_parm.bathID] = 1.0 - Xt[prob_parm.oxidID] - Xt[prob_parm.fuelID];

  eos.X2Y(Xt, Y);
}

struct MyProblemSpecificFunctions : public DefaultProblemSpecificFunctions
{
  AMREX_GPU_DEVICE
  AMREX_FORCE_INLINE
  static void initdata(
    int i,
    int j,
    int k,
    int /*is_incompressible*/,
    amrex::Array4<amrex::Real> const& state,
    amrex::Array4<amrex::Real> const& /*aux*/,
    amrex::GeometryData const& geomdata,
    MyProbParm const& prob_parm,
    pele::physics::PMF::PmfData::DataContainer const* /*pmf_data*/)
  {
    const amrex::Real* prob_lo = geomdata.ProbLo();
    const amrex::Real* dx = geomdata.CellSize();

    const amrex::Real y = prob_lo[1] + (j + 0.5) * dx[1];

    auto eos = pele::physics::PhysicsType::eos();
    amrex::Real massfrac[NUM_SPECIES] = {0.0};

    set_Y_from_Phi(prob_parm, massfrac);

    state(i, j, k, TEMP) = wall_temperature_profile(y, geomdata, prob_parm);

    state(i, j, k, VELX) = prob_parm.Vin;
    state(i, j, k, VELY) = 0.0;

    amrex::Real rho_cgs, P_cgs;
    P_cgs = prob_parm.P_mean * 10.0;

    eos.PYT2R(P_cgs, massfrac, state(i, j, k, TEMP), rho_cgs);
    state(i, j, k, DENSITY) = rho_cgs * 1.0e3; // CGS -> MKS conversion

    eos.TY2H(state(i, j, k, TEMP), massfrac, state(i, j, k, RHOH));
    state(i, j, k, RHOH) *=
      1.0e-4 * state(i, j, k, DENSITY); // CGS -> MKS conversion

    for (int n = 0; n < NUM_SPECIES; n++) {
      state(i, j, k, FIRSTSPEC + n) = massfrac[n] * state(i, j, k, DENSITY);
    }
  }

  AMREX_GPU_DEVICE
  AMREX_FORCE_INLINE
  static void bcnormal(
    const amrex::Real* /*x[AMREX_SPACEDIM]*/,
    const amrex::CellData<amrex::Real>& /*s_in*/,
    amrex::Real s_ext[NVAR],
    const int /*idir*/,
    const int sgn,
    const amrex::Real /*time*/,
    amrex::GeometryData const& /*geomdata*/,
    MyProbParm const& prob_parm,
    pele::physics::PMF::PmfData::DataContainer const* /*pmf_data*/)
  {
    if (sgn == 1) {
      s_ext[TEMP] = prob_parm.Tlow;
    } else if (sgn == -1) {
      s_ext[TEMP] = prob_parm.Thigh;
    }
  }

#ifdef AMREX_USE_EB
  // EB pipe walls: isothermal, T linear in y
  AMREX_GPU_DEVICE
  AMREX_FORCE_INLINE
  static void bcnormal_eb(
    const amrex::Real xEBface[AMREX_SPACEDIM],
    const amrex::Real* /*xEBfaceNormal[AMREX_SPACEDIM]*/,
    const amrex::CellData<const amrex::Real>& /*s_in*/,
    amrex::Real s_ext[NVAR],
    const amrex::Real /*time*/,
    amrex::GeometryData const& geomdata,
    MyProbParm const& prob_parm)
  {
    s_ext[TEMP] = wall_temperature_profile(xEBface[1], geomdata, prob_parm);
  }

  AMREX_GPU_DEVICE
  AMREX_FORCE_INLINE
  static void bctype_eb(
    const amrex::Real /*xEBface*/[AMREX_SPACEDIM],
    int& EBflagType,
    amrex::Real& EBfaceFrac,
    amrex::GeometryData const& /*geomdata*/,
    MyProbParm const& /*prob_parm*/)
  {
    EBflagType = pelelmex::BCTypeEB::wall_isot;
    EBfaceFrac = 1.0;
  }
#endif
};

using ProblemSpecificFunctions = MyProblemSpecificFunctions;
using ProbParm = MyProbParm;
#endif
