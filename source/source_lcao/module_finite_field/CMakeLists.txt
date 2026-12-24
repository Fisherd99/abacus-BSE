target_sources(hamilt_lcao PRIVATE
    finite_field_lcao.cpp
    finite_field_lcao_link_io.cpp
    ao_link_integrals.cpp
)

if(BUILD_TESTING)
    add_subdirectory(test)
endif()
