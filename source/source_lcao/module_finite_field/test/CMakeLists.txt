abacus_disable_feature_definitions(__MLALGO __CUDA __ROCM)

AddTest(
  TARGET MODULE_LCAO_finite_field_lcao_test
  LIBS hcontainer parameter device base container orb numerical_atomic_orbitals
  SOURCES
    test_finite_field_lcao.cpp
    test_ao_link_integrals.cpp
    test_finite_field_lcao_link_io.cpp
    ../ao_link_integrals.cpp
    ../finite_field_lcao_link_io.cpp
    ../../test/tmp_mocks.cpp
    ${ABACUS_SOURCE_DIR}/source_hamilt/module_finite_field/finite_field_matrix.cpp
)

if(ENABLE_MPI)
  add_test(NAME MODULE_LCAO_finite_field_link_io_mpi
    COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2
      $<TARGET_FILE:MODULE_LCAO_finite_field_lcao_test>
      --gtest_filter=FiniteFieldLinkCacheMpi.ChangesProcessCount)
endif()
