# Evaluate-mode cases: PeleLMeX's terms (advection, diffusion, reactions,
# projections) evaluated once on an initial state, without time stepping.
# DodecaneLu: the dodecane_lu mechanism, the only large one in the tests.
if(NOT PELE_ENABLE_EB AND PELE_DIM EQUAL 3)
  add_subdirectory(DodecaneLu)
endif()
