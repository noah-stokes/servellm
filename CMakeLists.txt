cmake_minimum_required(VERSION 3.20)
project(servellm LANGUAGES CXX)
add_library(servellm SHARED native/attention.cpp)
target_compile_features(servellm PRIVATE cxx_std_20)
