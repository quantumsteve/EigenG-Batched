#include <cmath>
#include <cstdio>
#include <vector>

#include "eigen_GPU_batch.hpp"

int main()
{
  constexpr int n = 4;
  constexpr int nm = 4;
  std::vector<float> matrix = {
      4, 1, 0, 0,
      1, 3, 1, 0,
      0, 1, 2, 1,
      0, 0, 1, 1};
  std::vector<float> eigenvalues(n);
  size_t workspace_size = 0;
  if (eigen_GPU_batch_BufferSize(
          1, nm, n, n, matrix.data(), eigenvalues.data(),
          &workspace_size) != gpuSuccess) return 1;
  std::vector<float> workspace(workspace_size / sizeof(float));
  eigen_GPU_batch(1, nm, n, n, matrix.data(), eigenvalues.data(),
                  workspace.data(), nullptr);
  for (int i = 0; i < n; ++i) {
    std::printf("%.6f%s", eigenvalues[i], i + 1 == n ? "\n" : " ");
  }
  return std::is_sorted(eigenvalues.begin(), eigenvalues.end()) ? 0 : 1;
}
