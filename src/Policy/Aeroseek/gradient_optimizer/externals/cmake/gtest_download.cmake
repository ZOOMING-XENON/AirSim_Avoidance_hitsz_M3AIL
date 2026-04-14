cmake_minimum_required(VERSION 3.0.0)

project(googletest-download NONE)

include(ExternalProject)
ExternalProject_Add(googletest
  GIT_REPOSITORY    https://github.com/google/googletest.git
  GIT_TAG           main
  GIT_CONFIG        "http.proxy=http://127.0.0.1:7897"
                    "https.proxy=http://127.0.0.1:7897"
  SOURCE_DIR        "${PROJECT_SOURCE_DIR}/externals/pkgs/googletest-src"
  BINARY_DIR        "${PROJECT_SOURCE_DIR}/externals/pkgs/googletest-build"
  CONFIGURE_COMMAND ""
  BUILD_COMMAND     ""
  INSTALL_COMMAND   ""
  TEST_COMMAND      ""
  UPDATE_DISCONNECTED ON
)
