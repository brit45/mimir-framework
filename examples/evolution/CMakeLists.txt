find_package(OpenGL REQUIRED)
add_executable(mimir_evolution main.cpp)
target_link_libraries(mimir_evolution PRIVATE OpenGL::GL mimir_core SFML::Graphics SFML::Window SFML::System)
set_target_properties(mimir_evolution PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

target_compile_definitions(mimir_evolution PRIVATE MIMIR_EVOLUTION_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}")

add_executable(mimir_evolution_geometry_test EXCLUDE_FROM_ALL tests/test_tissue_geometry.cpp)
target_compile_features(mimir_evolution_geometry_test PRIVATE cxx_std_17)
set_target_properties(mimir_evolution_geometry_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

add_executable(mimir_evolution_age_test EXCLUDE_FROM_ALL tests/test_entity_age.cpp)
target_compile_features(mimir_evolution_age_test PRIVATE cxx_std_17)
target_include_directories(mimir_evolution_age_test PRIVATE "${PROJECT_SOURCE_DIR}/src")
set_target_properties(mimir_evolution_age_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

add_executable(mimir_evolution_atlas_test EXCLUDE_FROM_ALL tests/test_human_atlas.cpp)
target_compile_features(mimir_evolution_atlas_test PRIVATE cxx_std_17)
target_include_directories(mimir_evolution_atlas_test PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_compile_definitions(mimir_evolution_atlas_test PRIVATE MIMIR_EVOLUTION_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
set_target_properties(mimir_evolution_atlas_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

add_executable(mimir_evolution_architectures_test EXCLUDE_FROM_ALL tests/test_anatomy_architectures.cpp)
target_link_libraries(mimir_evolution_architectures_test PRIVATE mimir_core)
set_target_properties(mimir_evolution_architectures_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
