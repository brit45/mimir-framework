cmake_minimum_required(VERSION 3.16)
project(MimirLibraryConsumer LANGUAGES CXX)

find_package(Mimir CONFIG REQUIRED)
if(NOT TARGET Mimir::Core)
    message(FATAL_ERROR "Mimir package did not expose Mimir::Core")
endif()
if(DEFINED MIMIR_EXPECTED_TYPE)
    get_target_property(mimir_type Mimir::Core TYPE)
    if(NOT mimir_type STREQUAL MIMIR_EXPECTED_TYPE)
        message(FATAL_ERROR "Expected ${MIMIR_EXPECTED_TYPE}, got ${mimir_type}")
    endif()
endif()

add_executable(mimir_library_consumer main.cpp)
target_link_libraries(mimir_library_consumer PRIVATE Mimir::Core)
# The exported target must supply its C++ standard, public headers, definitions
# and transitive dependencies without the consumer naming any of them.
set_target_properties(mimir_library_consumer PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG "${CMAKE_BINARY_DIR}/bin"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}/bin"
    RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${CMAKE_BINARY_DIR}/bin"
    RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL "${CMAKE_BINARY_DIR}/bin")
