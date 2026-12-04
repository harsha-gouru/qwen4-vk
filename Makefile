CXX      := g++
CXXFLAGS := -O3 -fopenmp -std=c++17 -Wall -Wextra -Wno-missing-field-initializers
LDFLAGS  := -lvulkan -lpthread
GLSLC    := glslc
GLSLFLAGS:= --target-env=vulkan1.3 -O

SHADERS  := $(wildcard shaders/*.comp)
SPVS     := $(SHADERS:.comp=.spv)

.PHONY: all shaders clean

all: shaders qwen4_vk

shaders: $(SPVS)

shaders/%.spv: shaders/%.comp
	$(GLSLC) $(GLSLFLAGS) $< -o $@

qwen4_vk: qwen4_vk.cpp vk_abi.h
	$(CXX) $(CXXFLAGS) qwen4_vk.cpp $(LDFLAGS) -o $@

clean:
	rm -f qwen4_vk shaders/*.spv
