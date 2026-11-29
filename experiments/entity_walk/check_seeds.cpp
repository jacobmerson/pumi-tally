#include <Omega_h_file.hpp>
#include <Omega_h_array.hpp>
#include <Omega_h_mesh.hpp>
#include <fstream>
#include <array>
#include <algorithm>
#include <vector>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
using V=std::array<long double,3>;
long double determinant(V a,V b,V c){return a[0]*(b[1]*c[2]-b[2]*c[1])-a[1]*(b[0]*c[2]-b[2]*c[0])+a[2]*(b[0]*c[1]-b[1]*c[0]);}
int main(int argc,char**argv){
 Omega_h::Library lib(&argc,&argv);auto mesh=Omega_h::binary::read(argv[1],&lib);
 Omega_h::HostRead<Omega_h::LO> tv(mesh.ask_down(3,0).ab2b);Omega_h::HostRead<double> xyz(mesh.coords());
 std::ifstream seeds(argv[2],std::ios::binary),rays(argv[3],std::ios::binary);char magic[9];std::uint64_t n,m;double expected;
 seeds.read(magic,8);seeds.read(reinterpret_cast<char*>(&n),8);rays.read(magic,9);rays.read(reinterpret_cast<char*>(&m),8);rays.read(reinterpret_cast<char*>(&expected),8);if(n!=m)throw std::runtime_error("counts");
 std::vector<int> ids(n);std::vector<double> positions(3*n);seeds.read(reinterpret_cast<char*>(ids.data()),4*n);rays.read(reinterpret_cast<char*>(positions.data()),24*n);if(!seeds||!rays)throw std::runtime_error("input");
 long double minimum=1;std::size_t bad=0;
 for(std::size_t i=0;i<n;++i){V e[3],p;int a=tv[4*ids[i]];for(int d=0;d<3;++d){p[d]=(long double)positions[3*i+d]-xyz[3*a+d];for(int k=0;k<3;++k)e[k][d]=(long double)xyz[3*tv[4*ids[i]+k+1]+d]-xyz[3*a+d];}long double det=determinant(e[0],e[1],e[2]);if(det==0)throw std::runtime_error("degenerate");long double b[4];b[1]=determinant(p,e[1],e[2])/det;b[2]=determinant(e[0],p,e[2])/det;b[3]=determinant(e[0],e[1],p)/det;b[0]=1-b[1]-b[2]-b[3];for(auto v:b){minimum=std::min(minimum,v);if(v<0||v>1)++bad;}}
 std::printf("SEED_CHECK particles=%llu invalid=%zu min_barycentric=%.18Lg\n",(unsigned long long)n,bad,minimum);return bad?1:0;
}
