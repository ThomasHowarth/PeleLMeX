#!/usr/bin/env bash
# The turbulent-inflow tests that are more than one run of an input
# (Tests/CMakeLists.txt registers them; each runs in its own directory):
#
#   file        the HIT turbulence file the cases inject (TurbFileHIT/TurbTEST),
#               made with PelePhysics' generator (gen_hit_ic.py, PeleTurb)
#   overlap     two overlapping injections of the same file give the field
#               of one (input.3d_twoInjsOverlap against input.3d)
#   constantmap the injected field follows physical, not computational,
#               transverse positions: a ConstantMap run against its unmapped
#               reference (same physical mesh), plane by plane and field by
#               field
#   roundtrip   a turbulence file extracted from a mesh-mapped run (its
#               inflow ghost layer) reproduces the source planes on the same
#               mesh, and on a uniform mesh and a refined level the source
#               interpolated at the physical positions
#   covo        inflow from a periodic run's plot file and from its planes
#               (PeriodicCases: a convected vortex)
#
# Usage: regtest_checks.sh <test> <PeleLMeX-TurbInflow> <PeleLMeX-PeriodicCases>
# <PeleTurb> <fcompare>, the executables as arguments so that CI's ctest_targets.py
# finds them in the test command. Environment (set by the test): MPI (the
# MPI launcher with its options) and POSTFLAGS (MPIEXEC_POSTFLAGS), both
# empty without MPI; OPTS (run-time options for every run: FPE traps,
# unused-input abort), PYTHON, SRC (this directory), COVO_SRC
# (PeriodicCases), TURBGEN (the generator's directory).
set -euo pipefail

RUN="${MPI} $2 ${POSTFLAGS}"
COVO_RUN="${MPI} $3 ${POSTFLAGS}"
PELETURB="$4"
FCOMPARE="$5"

common="peleLM.num_init_iter=1 amr.n_cell=32 32 32"

# The inputs, by name in the test directory: some include others by a path
# relative to where the run starts (FILE = input.3d)
ln -sf "${SRC}"/input.3d* "${COVO_SRC}"/input.3d_CoVo* .

case "$1" in
file)
  rm -rf TurbFileHIT TurbTEST hit_ic_*
  "${PYTHON}" "${TURBGEN}/gen_hit_ic.py" -k0 4 -N 32 -Nk 256
  "${PELETURB}" "${TURBGEN}/input" hit_file=hit_ic_4_32.dat input_ncell=32 \
    amrex.abort_on_unused_inputs=1
  mkdir TurbFileHIT
  mv TurbTEST TurbFileHIT/
  ;;
overlap)
  rm -rf plt* pltoverlap*
  ${RUN} "input.3d" ${OPTS} ${common} amr.max_step=2 amr.plot_int=2 \
    amr.check_int=-1
  # The overlapping injections leave inputs of the single one unread
  ${RUN} "input.3d_twoInjsOverlap" ${OPTS} ${common} amr.max_step=2 \
    amr.plot_int=2 amr.check_int=-1 amrex.abort_on_unused_inputs=0
  "${FCOMPARE}" plt00002 pltoverlap00002
  ;;
constantmap)
  rm -rf pltCM_* pltCMref_* planeCM*
  ${RUN} "input.3d_ConstantMap" ${OPTS} peleLM.num_init_iter=1 \
    amr.plot_int=2 amr.plot_file=pltCM_
  ${RUN} "input.3d_ConstantMap_ref" ${OPTS} peleLM.num_init_iter=1 \
    amr.plot_int=2 amr.plot_file=pltCMref_
  "${PYTHON}" "${SRC}/compare_inflow_plane.py" planeCMref_000001 planeCM_000001 \
    --map constant --beta 2 --require 0.99
  # Every mapped operator to round-off, the derives included (gradp up to
  # its known fac scaling)
  "${PYTHON}" "${SRC}/../MeshMappingConvergence/compare_plotfiles.py" \
    pltCMref_00002 pltCM_00002 --fac 2,1,1 --tol 1e-10
  ;;
roundtrip)
  rm -rf ghostTanh_* ghostRT_* ghostXM_* ghostRTamr_* TurbTanhRT
  ${RUN} "input.3d_TanhStretch_gen" ${OPTS} peleLM.num_init_iter=1
  "${PELETURB}" type=diag_frame_planes ofile=TurbTanhRT \
    ifiles=$(ls -d ghostTanh_*) normal=2 level=0 periodicity="0 1 0" \
    geometry.mesh_mapping=TanhStretchMap TanhStretchMap.beta="2.0 0.0 0.0"
  # Same mesh: the source planes to round-off
  ${RUN} "input.3d_TanhStretch_rt" ${OPTS} peleLM.num_init_iter=1
  "${PYTHON}" "${SRC}/check_inflow_roundtrip.py" ghostTanh_000002 ghostRT_000002 \
    --tol 1e-12
  # Uniform mesh: the source interpolated in the file's Xi at the physical
  # cell centres
  ${RUN} "input.3d_Uniform_xmap" ${OPTS} peleLM.num_init_iter=1
  "${PYTHON}" "${SRC}/check_inflow_roundtrip.py" ghostTanh_000002 ghostXM_000002 \
    --source-map tanh --beta 2.0 --tol 1e-10
  # Two levels, the inflow face refined: level 0 exact, level 1 interpolated
  ${RUN} "input.3d_TanhStretch_rt_amr" ${OPTS} peleLM.num_init_iter=1
  "${PYTHON}" "${SRC}/check_inflow_roundtrip.py" ghostTanh_000002 ghostRTamr_000002 \
    --tol 1e-12
  "${PYTHON}" "${SRC}/check_inflow_roundtrip.py" ghostTanh_000002 ghostRTamr_000002 \
    --level 1 --source-map tanh --target-map tanh --beta 2.0 --tol 1e-10
  ;;
covo)
  rm -rf plt* oplane PltInflow PlaneInflow
  ${COVO_RUN} "input.3d_CoVo_InflowGen" ${OPTS} amr.max_step=100
  "${PELETURB}" type=periodic_plt ofile=PltInflow ifile=plt00000 normal=0 \
    level=1 periodicity="1 1 1"
  "${PELETURB}" type=diag_frame_planes ofile=PlaneInflow \
    ifiles=$(ls -d oplane/plt*) normal=0 level=0 periodicity="1 1 1"
  ${COVO_RUN} "input.3d_CoVo_PlaneInput" ${OPTS} amr.max_step=80 \
    amrex.abort_on_unused_inputs=0
  ${COVO_RUN} "input.3d_CoVo_PltInput" ${OPTS} amr.max_step=120 \
    amrex.abort_on_unused_inputs=0
  ;;
*)
  echo "regtest_checks.sh: unknown test '$1'" >&2
  exit 2
  ;;
esac
