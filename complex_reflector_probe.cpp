#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include "eigen_GPU_batch.h"

using C = gpuFloatComplex;
static C mul(C a,C b){return {a.x*b.x-a.y*b.y,a.x*b.y+a.y*b.x};}
static C add(C a,C b){return {a.x+b.x,a.y+b.y};}
static C conj(C a){return {a.x,-a.y};}

int main() {
  constexpr int sizes[] = {2,3,4,8,16,32};
  std::mt19937 rng(424242);
  std::uniform_real_distribution<float> rnd(-1,1);
  for(int n:sizes) {
    int nm=n+1;
    std::vector<C> a(size_t(nm)*n);
    for(int c=0;c<n;++c) for(int r=0;r<=c;++r) {
      C x={rnd(rng),r==c?0:rnd(rng)};
      a[r+size_t(c)*nm]=x; a[c+size_t(r)*nm]=conj(x);
    }
    std::vector<C> original=a,dummy_ref(size_t(n)*n);
    std::vector<float>d(n),e(n),beta(n);
    if(eigen_GPU_batch_complex_reflector_probe(
        nm,n,a.data(),d.data(),e.data(),dummy_ref.data(),beta.data())) return 1;
    std::vector<C>q(size_t(n)*n);
    for(int i=0;i<n;++i)q[i+size_t(i)*n]={1,0};
    for(int col=n-1;col>=1;--col) {
      const float b=beta[col-1];
      for(int r=0;r<n;++r) {
        C projection={0,0};
        for(int k=0;k<col;++k)
          projection=add(projection,mul(q[r+size_t(k)*n],
              dummy_ref[k+size_t(col-1)*n]));
        for(int c=0;c<col;++c) {
          q[r+size_t(c)*n]=add(q[r+size_t(c)*n],
              mul({-b,0},mul(projection,
                  conj(dummy_ref[c+size_t(col-1)*n]))));
        }
      }
    }
    std::vector<C> column_phase(n,{1.0f,0.0f});
    for(int i=0;i<n-1;++i) {
      const C alpha=dummy_ref[i+1+size_t(i)*n];
      const float magnitude=std::hypot(alpha.x,alpha.y);
      const C phase_step=magnitude==0 ? C{1,0} :
          C{alpha.x/magnitude,-alpha.y/magnitude};
      column_phase[i+1]=mul(column_phase[i],phase_step);
    }
    for(int col=0;col<n;++col)
      for(int row=0;row<n;++row)
        q[row+size_t(col)*n]=mul(q[row+size_t(col)*n],column_phase[col]);

    float err=0;
    for(int c=0;c<n;++c)for(int r=0;r<n;++r) {
      C value={0,0};
      for(int k=0;k<n;++k){ C aq={0,0};
        for(int l=0;l<n;++l) {
          C matrix_value = k <= l ?
              original[k+size_t(l)*nm] :
              conj(original[l+size_t(k)*nm]);
          aq=add(aq,mul(matrix_value,q[l+size_t(c)*n]));
        }
        value=add(value,mul(conj(q[k+size_t(r)*n]),aq));
      }
      C expected = {0,0};
      if (r==c) expected={d[r],0};
      else if (r+1==c || c+1==r) {
        const C alpha=dummy_ref[std::min(r,c)+1+
            static_cast<size_t>(std::min(r,c))*n];
        expected={std::hypot(alpha.x,alpha.y),0.0f};
      }
      else if (abs(r-c)>1) expected={0,0};
      const float position_error =
          std::hypot(value.x-expected.x,value.y-expected.y);
      if (n <= 4 && position_error > 0.05f)
        std::fprintf(stderr, "N%d pos %d,%d got=(%g,%g) expected=(%g,%g)\n",
                     n,r,c,value.x,value.y,expected.x,expected.y);
      if (n == 2 && position_error > 1e-4f)
        std::fprintf(stderr, "pos %d,%d got=(%g,%g) expected=(%g,%g)\n",
                     r,c,value.x,value.y,expected.x,expected.y);
      err=std::max(err,position_error);
    }
    std::printf("N=%d complex reflector error=%.3e\n",n,err);
    if(!std::isfinite(err)||err>0.05f*n)return 2;
  }
}
