extern "C" __global__ void increment(const unsigned char* src, unsigned char* dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        dst[i] = src[i] + 1;
}
