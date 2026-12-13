CXX ?= g++
OUT ?= .
CXXFLAGS ?= -O2
CXXFLAGS += -std=c++17 -pthread
.PHONY: test cuda hip hip-production cuda-production cuda-deferred cuda-deferred-production
test:
	$(CXX) $(CXXFLAGS) test_tracker.cc -o $(OUT)/test-passive-tracker
	$(OUT)/test-passive-tracker
	$(CXX) $(CXXFLAGS) test_transparent.cc -o $(OUT)/test-transparent-handoff
	$(OUT)/test-transparent-handoff
cuda:
	$(CXX) $(CXXFLAGS) -shared -fPIC -I$(CUDA_HOME)/include shim.cc service.cc -ldl -o $(OUT)/libccld_passive_cuda.so
cuda-production:
	$(CXX) $(CXXFLAGS) -shared -fPIC -DHANDOFF_PRODUCTION -I$(CUDA_HOME)/include shim.cc service.cc -ldl -o $(OUT)/libccld_passive_cuda.so
cuda-deferred:
	$(CXX) $(CXXFLAGS) -shared -fPIC -DHANDOFF_LAZY_CUDA -I$(CUDA_HOME)/include shim.cc service.cc -ldl -o $(OUT)/libccld_passive_cuda.so
cuda-deferred-production:
	$(CXX) $(CXXFLAGS) -shared -fPIC -DHANDOFF_LAZY_CUDA -DHANDOFF_PRODUCTION -I$(CUDA_HOME)/include shim.cc service.cc -ldl -o $(OUT)/libccld_passive_cuda.so
hip:
	$(CXX) $(CXXFLAGS) -shared -fPIC -DHANDOFF_HIP -D__HIP_PLATFORM_AMD__=1 -I$(DTK_HOME)/hip/include shim.cc service.cc -ldl -o $(OUT)/libccld_passive_hip.so
hip-production:
	$(CXX) $(CXXFLAGS) -O3 -shared -fPIC -DHANDOFF_HIP -DHANDOFF_PRODUCTION -D__HIP_PLATFORM_AMD__=1 -I$(DTK_HOME)/hip/include shim.cc service.cc -ldl -o $(OUT)/libccld_passive_hip.so

.PHONY: dp-reader
dp-reader:
	$(CXX) $(CXXFLAGS) -O3 -fPIC -shared dp_reader.cc -o $(OUT)/libccld_dp_reader.so
