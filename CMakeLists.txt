cmake_minimum_required(VERSION 3.24)
project(eoir_tracker VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
option(EOIR_TENSORRT "Build the Windows TensorRT application" ON)
find_package(OpenCV 4 REQUIRED COMPONENTS core imgproc imgcodecs highgui videoio)

add_executable(show_image cpp/apps/show_image.cpp)
target_link_libraries(show_image PRIVATE ${OpenCV_LIBS})

add_library(eoir cpp/src/yolo.cpp cpp/src/bytetrack.cpp cpp/src/crop.cpp)
target_include_directories(eoir PUBLIC cpp/include ${OpenCV_INCLUDE_DIRS})
target_link_libraries(eoir PUBLIC ${OpenCV_LIBS})

include(CTest)
if(BUILD_TESTING)
    add_executable(eoir_tests cpp/tests/test.cpp)
    target_link_libraries(eoir_tests PRIVATE eoir)
    add_test(NAME pipeline COMMAND eoir_tests)
endif()

if(EOIR_TENSORRT)
    set(CUDA_RUNTIME_DIR "${PROJECT_SOURCE_DIR}/.venv/Lib/site-packages/nvidia/cuda_runtime" CACHE PATH "CUDA runtime")
    set(CUDA_CRT_DIR "D:/deps/cuda-mini/include" CACHE PATH "Folder containing crt/")
    set(TRT_INCLUDE "${PROJECT_SOURCE_DIR}/build/deps/tensorrt/include" CACHE PATH "TensorRT headers")

    # The Windows wheel ships the DLL without an import library. Only the runtime factory is linked.
    set(TRT_LIB "${CMAKE_BINARY_DIR}/nvinfer_10.lib")
    file(WRITE "${CMAKE_BINARY_DIR}/nvinfer.def" "LIBRARY nvinfer_10.dll\nEXPORTS\ncreateInferRuntime_INTERNAL\n")
    execute_process(COMMAND "${CMAKE_AR}" /nologo /machine:x64 /def:nvinfer.def /out:nvinfer_10.lib
                    WORKING_DIRECTORY "${CMAKE_BINARY_DIR}" COMMAND_ERROR_IS_FATAL ANY)

    add_executable(thermal_tracker cpp/apps/track.cpp cpp/src/detector.cpp)
    target_include_directories(thermal_tracker PRIVATE "${TRT_INCLUDE}" "${CUDA_RUNTIME_DIR}/include" "${CUDA_CRT_DIR}")
    target_link_libraries(thermal_tracker PRIVATE eoir "${TRT_LIB}" "${CUDA_RUNTIME_DIR}/lib/x64/cudart.lib")
    add_custom_command(TARGET thermal_tracker POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "${CUDA_RUNTIME_DIR}/bin/cudart64_12.dll"
                "$<TARGET_FILE_DIR:thermal_tracker>" VERBATIM)
endif()
