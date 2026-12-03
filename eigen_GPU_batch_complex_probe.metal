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
     for(uint c=0;c<len;++c) a[r+size_t(c)*nm]-=mul2(dotu,conj2(u[c]))*beta;
   }
 }
 for(uint i=0;i<n;++i)d[i]=a[i+size_t(i)*nm].x;
 e[n-1]=0;
}

kernel void eigen_complex_householder_staged(
    device float2 *a [[buffer(0)]],
    device float *d [[buffer(1)]],
    device float *e [[buffer(2)]],
    device float2 *reflectors [[buffer(3)]],
    device float *betas [[buffer(4)]],
    device float2 *alphas [[buffer(5)]],
    device float2 *work [[buffer(6)]],
    constant params_t &params [[buffer(7)]],
    uint lane [[thread_position_in_threadgroup]],
    uint batch [[threadgroup_position_in_grid]])
{
  constexpr uint THREADS=256;
  const uint n=params.n,nm=params.nm;
  a+=size_t(batch)*nm*n;
  d+=size_t(batch)*n;
  e+=size_t(batch)*n;
  reflectors+=size_t(batch)*n*n;
  betas+=size_t(batch)*n;
  alphas+=size_t(batch)*n;
  work+=size_t(batch)*n*n;
  threadgroup float reduction[THREADS];
  threadgroup float real_state[1];
  threadgroup float2 complex_state[1];
  for(uint i=lane;i<n;i+=THREADS)a[i+size_t(i)*nm].y=0;
  threadgroup_barrier(mem_flags::mem_device);
  for(int col=int(n)-1;col>=1;--col){
    const uint len=uint(col);
    device float2 *u=reflectors+size_t(col-1)*n;
    float norm2=0;
    for(uint r=lane;r<len;r+=THREADS){u[r]=a[r+size_t(col)*nm];norm2+=dot(u[r],u[r]);}
    reduction[lane]=norm2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint stride=THREADS/2;stride;stride>>=1){
      if(lane<stride)reduction[lane]+=reduction[lane+stride];
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if(lane==0){
      const float last=length(u[len-1]);
      const float norm=sqrt(reduction[0]);
      complex_state[0]=(last==0?float2(1,0):u[len-1]/last)*(-norm);
      real_state[0]=norm;
      e[col-1]=norm;
      alphas[col-1]=complex_state[0];
    }
    threadgroup_barrier(mem_flags::mem_device);
    norm2=reduction[0];
    if(norm2==0){betas[col-1]=0;continue;}
    if(lane==0)u[len-1]-=complex_state[0];
    threadgroup_barrier(mem_flags::mem_device);
    float u2=0;
    for(uint r=lane;r<len;r+=THREADS)u2+=dot(u[r],u[r]);
    reduction[lane]=u2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint stride=THREADS/2;stride;stride>>=1){
      if(lane<stride)reduction[lane]+=reduction[lane+stride];
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if(lane==0){real_state[0]=2.0f/reduction[0];betas[col-1]=real_state[0];}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float beta=real_state[0];
    for(uint r=lane;r<len;r+=THREADS)
      for(uint c=0;c<len;++c) {
        float2 x=a[min(r,c)+size_t(max(r,c))*nm];
        work[r+size_t(c)*n]=r<=c?x:conj2(x);
      }
    threadgroup_barrier(mem_flags::mem_device);
    for(uint c=lane;c<len;c+=THREADS){
      float2 projection=0;
      for(uint r=0;r<len;++r)
        projection+=mul2(conj2(u[r]),work[r+size_t(c)*n]);
      for(uint r=0;r<len;++r)
        work[r+size_t(c)*n]-=mul2(projection*beta,u[r]);
    }
    threadgroup_barrier(mem_flags::mem_device);
    for(uint r=lane;r<len;r+=THREADS){
      float2 projection=0;
      for(uint c=0;c<len;++c)
        projection+=mul2(work[r+size_t(c)*n],u[c]);
      for(uint c=0;c<len;++c)
        work[r+size_t(c)*n]-=mul2(projection,conj2(u[c]))*beta;
    }
    for(uint r=0;r<len;++r)
      for(uint c=r;c<len;++c)
        a[r+size_t(c)*nm]=work[r+size_t(c)*n];
  }
  threadgroup_barrier(mem_flags::mem_device);
  for(uint i=lane;i<n;i+=THREADS)d[i]=a[i+size_t(i)*nm].x;
  if(lane==0)e[n-1]=0;
}

kernel void eigen_complex_prepare_staged(
    device const float *real_z [[buffer(0)]],
    device float2 *complex_z [[buffer(1)]],
    constant params_t &params [[buffer(2)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint2 position [[thread_position_in_grid]])
{
  const size_t count=size_t(params.n)*params.n;
  const uint index=position.x;
  if(index>=count)return;
  const uint batch=group.y;
  complex_z[size_t(batch)*count+index]=
      float2(real_z[size_t(batch)*count+index],0);
}

kernel void eigen_complex_backtransform_staged(
    device const float2 *reflectors [[buffer(0)]],
    device const float *betas [[buffer(1)]],
    device const float2 *real_z [[buffer(2)]],
    device const float2 *alphas [[buffer(3)]],
    device float2 *q [[buffer(4)]],
    device float2 *result [[buffer(5)]],
    constant params_t &params [[buffer(6)]],
    uint lane [[thread_position_in_threadgroup]],
    uint batch [[threadgroup_position_in_grid]])
{
  const uint n=params.n;
  reflectors+=size_t(batch)*n*n;
  betas+=size_t(batch)*n;
  real_z+=size_t(batch)*n*n;
  alphas+=size_t(batch)*n;
  q+=size_t(batch)*n*n;
  result+=size_t(batch)*n*n;
  for(uint index=lane;index<n*n;index+=256)
    q[index]=(index%n==index/n)?float2(1,0):float2(0,0);
  threadgroup_barrier(mem_flags::mem_device);
  for(int col=int(n)-1;col>=1;--col){
    for(uint row=lane;row<n;row+=256){
      float2 projection=0;
      for(int k=0;k<col;++k)
        projection+=mul2(q[row+size_t(k)*n],
            reflectors[k+size_t(col-1)*n]);
      for(int c=0;c<col;++c)
        q[row+size_t(c)*n]-=mul2(projection,
            conj2(reflectors[c+size_t(col-1)*n]))*betas[col-1];
    }
    threadgroup_barrier(mem_flags::mem_device);
  }
  threadgroup_barrier(mem_flags::mem_device);
  if(lane==0){
    for(int col=0;col<int(n);++col){
      float2 phase=float2(1,0);
      for(int i=0;i<col;++i){
        float2 alpha=alphas[i];
        phase=mul2(phase,conj2(alpha/length(alpha)));
      }
      for(int row=0;row<int(n);++row)
        q[row+size_t(col)*n]=mul2(q[row+size_t(col)*n],phase);
    }
  }
  threadgroup_barrier(mem_flags::mem_device);
  for(uint eig=lane;eig<n;eig+=256)
    for(uint row=0;row<n;++row){
      float2 value=0;
      for(uint col=0;col<n;++col)
        value+=mul2(q[row+size_t(col)*n],real_z[col+size_t(eig)*n]);
      result[row+size_t(eig)*n]=value;
    }
}
