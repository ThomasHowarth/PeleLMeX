#include <PeleLMeX.H>
#include <AMReX_ParmParse.H>

void
PeleLM::readProbParm()
{
  amrex::ParmParse pp("prob");

  pp.query("P_mean", PeleLM::prob_parm->P_mean);
  pp.query("Vin", PeleLM::prob_parm->Vin);
  pp.query("Thigh", PeleLM::prob_parm->Thigh);
  pp.query("Tlow", PeleLM::prob_parm->Tlow);
  pp.query("phi", PeleLM::prob_parm->phi);
#ifdef AMREX_USE_EB
  // EB pipe walls, from the EB geometry: a box between y = box_lo and
  // box_hi (2D channel) or a cylinder along x (3D pipe); otherwise the
  // domain walls (pipe_radius = 0)
  amrex::ParmParse pp_eb("eb2");
  std::string geom_type;
  pp_eb.query("geom_type", geom_type);
  if (geom_type == "box") {
    amrex::Vector<amrex::Real> lo;
    amrex::Vector<amrex::Real> hi;
    pp_eb.getarr("box_lo", lo);
    pp_eb.getarr("box_hi", hi);
    PeleLM::prob_parm->pipe_center[0] = 0.5 * (lo[1] + hi[1]);
    PeleLM::prob_parm->pipe_radius = 0.5 * (hi[1] - lo[1]);
  } else if (geom_type == "cylinder") {
    amrex::Vector<amrex::Real> center;
    pp_eb.getarr("cylinder_center", center);
    pp_eb.get("cylinder_radius", PeleLM::prob_parm->pipe_radius);
    PeleLM::prob_parm->pipe_center[0] = center[1];
    PeleLM::prob_parm->pipe_center[1] = center[AMREX_SPACEDIM - 1];
  }
#endif

  PeleLM::prob_parm->bathID = N2_ID;
  PeleLM::prob_parm->oxidID = O2_ID;
  // get the fuel name from the peleLM.fuel_name declaration
  amrex::ParmParse pp_pele("peleLM");
  std::string fuelName = "";
  pp_pele.get("fuel_name", fuelName);
#if defined(H2_ID)
  if (fuelName == "H2") {
    PeleLM::prob_parm->fuelID = H2_ID;
  } else
#endif
#if defined(CH4_ID)
    if (fuelName == "CH4") {
    PeleLM::prob_parm->fuelID = CH4_ID;
  } else
#endif
  {
    amrex::Abort("fuel_name not recognised!");
  }
}

void
PeleLM::freeProbParm()
{
}
