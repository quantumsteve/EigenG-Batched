#include <metal_stdlib>
using namespace metal;

struct params_t { uint nm; uint n; };
inline float2 mul2(float2 a,float2 b){return float2(a.x*b.x-a.y*b.y,a.x*b.y+a.y*b.x);}
inline float2 conj2(float2 a){return float2(a.x,-a.y);}

kernel void eigen_complex_reflector_probe(
 device float2 *a [[buffer(0)]], device float *d [[buffer(1)]],
 device float *e [[buffer(2)]], device float2 *reflectors [[buffer(3)]],
 device float *betas [[buffer(4)]], device float2 *p [[buffer(5)]],
 constant params_t &params [[buffer(6)]],
 uint lane [[thread_position_in_threadgroup]]) {
 if(lane!=0)return;
 const uint n=params.n,nm=params.nm;
 for(uint i=0;i<n;++i)a[i+size_t(i)*nm].y=0;
 for(int col=int(n)-1;col>=1;--col){
   const uint len=uint(col);
   device float2 *u=reflectors+size_t(col-1)*n;
   float norm2=0;
   for(uint r=0;r<len;++r){u[r]=a[r+size_t(col)*nm];norm2+=dot(u[r],u[r]);}
   const float last=length(u[len-1]);
   const float2 phase=last==0?float2(1,0):u[len-1]/last;
   const float norm=sqrt(norm2);
   const float2 alpha=-norm*phase;
   e[col-1]=norm;
   u[len]=alpha;
   if(norm2==0){betas[col-1]=0;p[0]=0;continue;}
   u[len-1]-=alpha;
   float u_norm=0.0f;
   for(uint r=0;r<len;++r) u_norm+=dot(u[r],u[r]);
   const float beta=2.0f/u_norm;
   betas[col-1]=beta;
   // Left: A <- H A
   for(uint c=0;c<len;++c){
     float2 dotu=0;
     for(uint k=0;k<len;++k)dotu+=mul2(conj2(u[k]),a[k+size_t(c)*nm]);
     for(uint r=0;r<len;++r)
       a[r+size_t(c)*nm]-=mul2(dotu*beta,u[r]);
   }
   // Right: A <- A H^H
   for(uint r=0;r<len;++r){
     float2 dotu=0;
     for(uint k=0;k<len;++k)dotu+=mul2(a[r+size_t(k)*nm],u[k]);
     for(uint c=0;c<len;++c)
       a[r+size_t(c)*nm]-=mul2(dotu,conj2(u[c]))*beta;
   }
 }
 for(uint i=0;i<n;++i)d[i]=a[i+size_t(i)*nm].x;
 e[n-1]=0;
}
