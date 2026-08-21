sudo CUDACXX="/usr/local/cuda/bin/nvcc" cmake -B build -DGGML_VULKAN=1 -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="89" && sudo cmake --build build --config Release

