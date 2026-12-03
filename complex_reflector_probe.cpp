#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>
#include "eigen_GPU_batch.h"

using C = gpuFloatComplex;

static C mul(C a, C b) {
  return {a.x*b.x-a.y*b.y, a.x*b.y+a.y*b.x};
}
static C add(C a, C b) { return {a.x+b.x,a.y+b.y}; }
static C conj(C a) { return {a.x,-a.y}; }
static C scale(C a,float b) { return {a.x*b,a.y*b}; }

int main() {
  constexpr int sizes[]={2,3,4,8,16,32};
  std::mt19937 rng(424242);
  std::uniform_real_distribution<float> rnd(-1,1);
  for(int n:sizes) {
    int nm=n+1;
    std::vector<C>a(size_t(nm)*n),u(size_t(n)*n),z(size_t(n)*n);
    std::vector<float>d(n),e(n),beta(n);
    for(int col=0;col<n;++col)for(int row=0;row<=col;++row) {
      C x={rnd(rng),row==col?0:rnd(rng)};
      a[row+size_t(col)*nm]=x; a[col+size_t(row)*nm]=conj(x);
    }
    std::vector<C>original=a;
    if(eigen_GPU_batch_complex_reflector_probe(
        nm,n,a.data(),d.data(),e.data(),u.data(),beta.data()))return 1;

    std::vector<float> zd(size_t(n)*n);
    int status=eigen_GPU_batch_ql_probe(n,d.data(),e.data(),zd.data());
    if(status)return 2;
    for(int i=0;i<n*n;++i)z[i]={zd[i],0};
    std::vector<C>q_matrix(size_t(n)*n);
    for(int i=0;i<n;++i)q_matrix[i+size_t(i)*n]={1,0};
    for(int col=n-1;col>=1;--col)
      for(int row=0;row<n;++row) {
        C projection={0,0};
        for(int k=0;k<col;++k)
          projection=add(projection,mul(
              q_matrix[row+size_t(k)*n],u[k+size_t(col-1)*n]));
        for(int c=0;c<col;++c)
          q_matrix[row+size_t(c)*n]=add(
              q_matrix[row+size_t(c)*n],
              scale(mul(projection,conj(u[c+size_t(col-1)*n])),
                    -beta[col-1]));
      }
    std::vector<C> row_phase(n,{1,0});
    for(int i=0;i<n-1;++i) {
      const C alpha=u[i+1+size_t(i)*n];
      const float magnitude=std::hypot(alpha.x,alpha.y);
      const C step=magnitude==0 ? C{1,0} :
          C{alpha.x/magnitude,-alpha.y/magnitude};
      row_phase[i+1]=mul(row_phase[i],step);
    }
    for(int col=0;col<n;++col)
      for(int row=0;row<n;++row)
        q_matrix[row+size_t(col)*n]=
            mul(q_matrix[row+size_t(col)*n],row_phase[col]);
    std::vector<C> real_z=z;
    for(int eig=0;eig<n;++eig)
      for(int row=0;row<n;++row) {
        C value={0,0};
        for(int col=0;col<n;++col)
          value=add(value,mul(
              q_matrix[row+size_t(col)*n],
              real_z[col+size_t(eig)*n]));
        z[row+size_t(eig)*n]=value;
      }

    float residual=0,unitary=0;
    for(int col=0;col<n;++col) {
      for(int row=0;row<n;++row) {
        C az={0,0};
        for(int k=0;k<n;++k) {
          C ak=row<=k?original[row+size_t(k)*nm]:
                       conj(original[k+size_t(row)*nm]);
          az=add(az,mul(ak,z[k+size_t(col)*n]));
        }
        az.x-=d[col]*z[row+size_t(col)*n].x;
        az.y-=d[col]*z[row+size_t(col)*n].y;
        residual=std::max(residual,std::hypot(az.x,az.y));
      }
      for(int other=0;other<n;++other) {
        C dot={0,0};
        for(int row=0;row<n;++row)
          dot=add(dot,mul(conj(z[row+size_t(col)*n]),
                            z[row+size_t(other)*n]));
        dot.x-=col==other?1:0;
        unitary=std::max(unitary,std::hypot(dot.x,dot.y));
      }
    }
    std::printf("N=%d complex staged residual=%.3e unitarity=%.3e\n",
                n,residual,unitary);
    if(!std::isfinite(residual)||residual>0.05f*n||unitary>0.02f)return 3;
  }
  return 0;
}
