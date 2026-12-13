// PeleLM's calls into the case (pelelmex_prob.H, which PeleLMeX.H includes
// here), for the sources that compile without it (PELELMEX_CASE_INDEPENDENT)
#include <PeleLMeX.H>

// The problem parameters, read from the inputs and copied to the device; the
// ambient pressure starts at P_mean (overwritten on restart)
void
PeleLM::setupProbParm()
{
  prob_parm = new ProbParm{};
  prob_parm_d =
    static_cast<ProbParm*>(amrex::The_Arena()->alloc(sizeof(ProbParm)));
  readProbParm();
  m_pOld = prob_parm->P_mean;
  m_pNew = prob_parm->P_mean;
  amrex::Gpu::copy(
    amrex::Gpu::hostToDevice, prob_parm, prob_parm + 1, prob_parm_d);
}

void
PeleLM::destroyProbParm()
{
  freeProbParm();
  delete prob_parm;
  amrex::The_Arena()->free(prob_parm_d);
}

amrex::Real
PeleLM::probParmPMean() const
{
  return prob_parm->P_mean;
}

void
PeleLM::problemPostAdvance()
{
  // Collect state MultiFabs and geometries for all levels
  amrex::Vector<amrex::MultiFab*> state_mf(finest_level + 1);
  amrex::Vector<const amrex::Geometry*> geom_vec(finest_level + 1);
  for (int lev = 0; lev <= finest_level; ++lev) {
    auto* ldata_p = getLevelDataPtr(lev, AmrNewTime);
    state_mf[lev] = &(ldata_p->state);
    geom_vec[lev] = &(geom[lev]);
  }
  ProblemSpecificFunctions::postAdvance(
    m_cur_time + m_dt, m_dt, finest_level, state_mf, geom_vec, *prob_parm,
    prob_parm_d);
}

void
PeleLM::problemModifyExtSources(
  const TimeStamp& a_timestamp_old, const TimeStamp& a_timestamp_new)
{
  for (int lev = 0; lev <= finest_level; ++lev) {
    auto* ldata_p_old = getLevelDataPtr(lev, a_timestamp_old);
    auto* ldata_p_new = getLevelDataPtr(lev, a_timestamp_new);
    auto& ext_src = m_extSource[lev];
    ProblemSpecificFunctions::modify_ext_sources(
      getTime(lev, a_timestamp_old), m_dt, ldata_p_old->state,
      ldata_p_new->state, ext_src, geom[lev].data(), prob_parm_d);
  }
}

void
PeleLM::problemPatchFlowVariables(int a_lev, amrex::MultiFab& a_state)
{
  // On the host: the host copy, not prob_parm_d
  ProblemSpecificFunctions::patchFlowVariables(
    geom[a_lev], *prob_parm, a_state);
}

#if NUM_ODE > 0
void
PeleLM::problemSetOdeNames()
{
  ProblemSpecificFunctions::set_ode_names(m_ode_names);
}
#endif
