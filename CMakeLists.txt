cmake_minimum_required(VERSION 3.16)
project(littoral VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(ZLIB REQUIRED)
find_package(OpenMP)

add_executable(littoral src/littoral/_native/main.cpp)
target_include_directories(littoral PRIVATE src/littoral/_native)
target_compile_options(littoral PRIVATE -O3 -Wall -Wextra -Werror)
target_link_libraries(littoral PRIVATE ZLIB::ZLIB)

if(OpenMP_CXX_FOUND)
    target_link_libraries(littoral PRIVATE OpenMP::OpenMP_CXX)
endif()

install(TARGETS littoral RUNTIME DESTINATION bin)
