# Optional standalone probes for the Python checks in this directory.
foreach(probe IN ITEMS probe invariants operator_audit phase3 coupled cooling_controls losses/source losses/bath_source)
    get_filename_component(name "${probe}" NAME)
    add_executable(bk_${name} EXCLUDE_FROM_ALL "${probe}.cpp")
    target_link_libraries(bk_${name} PRIVATE dream)
    target_compile_features(bk_${name} PRIVATE cxx_std_17)
endforeach()
add_custom_target(bk_checks DEPENDS bk_probe bk_invariants bk_operator_audit bk_phase3 bk_coupled bk_cooling_controls bk_source bk_bath_source dreami)
