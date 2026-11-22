# Keep C++ and Metal deployment targets aligned with Rust for portable packages.
set(CMAKE_OSX_DEPLOYMENT_TARGET "$ENV{MACOSX_DEPLOYMENT_TARGET}" CACHE STRING "Minimum macOS version" FORCE)
