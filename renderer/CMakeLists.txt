cmake_minimum_required(VERSION 3.20)
project(AidsHarnessNative CXX C)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O2 -DNDEBUG")
set(CMAKE_C_FLAGS_RELEASE "-O2 -DNDEBUG")
# No fast-math and no FMA contraction: accumulation payloads are compared bit for bit across builds.
add_compile_options(-ffp-contract=off -fno-fast-math -fexcess-precision=standard -w)

get_filename_component(LIB ${CMAKE_CURRENT_SOURCE_DIR}/../.. ABSOLUTE)
get_filename_component(HARNESS ${LIB}/../HarnessApp ABSOLUTE)
set(TP ${LIB}/Libraries/includes)

find_package(SDL3 REQUIRED CONFIG)
find_package(OpenGL REQUIRED)

add_library(glad STATIC ${LIB}/glad.c)
target_include_directories(glad PUBLIC ${TP})

add_library(imgui STATIC ${LIB}/imgui.cpp ${LIB}/imgui_draw.cpp ${LIB}/imgui_tables.cpp ${LIB}/imgui_widgets.cpp)
target_include_directories(imgui PUBLIC ${TP} ${TP}/imgui)

add_library(aidslib STATIC
  ${LIB}/src/platform/sdl/Window.cpp
  ${LIB}/src/render/gl/RenderDeviceGL.cpp
  ${LIB}/src/render/pathtracer/PathTracerGL.cpp)
target_include_directories(aidslib PUBLIC ${LIB} ${LIB}/src ${LIB}/src/platform/sdl ${LIB}/src/render/gl
  ${LIB}/src/render/pathtracer ${TP} ${TP}/imgui ${TP}/imgui/backends)
target_link_libraries(aidslib PUBLIC SDL3::SDL3 OpenGL::GL glad imgui)

add_executable(HarnessApp ${HARNESS}/main.cpp ${HARNESS}/harness_io.cpp ${HARNESS}/manifest_run.cpp
  ${HARNESS}/genmanifest.cpp ${TP}/tinyexr/miniz.c)
target_include_directories(HarnessApp PRIVATE ${HARNESS} ${TP}/tinyexr)
target_compile_definitions(HarnessApp PRIVATE _CRT_SECURE_NO_WARNINGS)
target_link_libraries(HarnessApp PRIVATE aidslib)
set_target_properties(HarnessApp PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${HARNESS}/build/linux)
