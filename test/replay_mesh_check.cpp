#include <Omega_h_build.hpp>
#include <Omega_h_file.hpp>
#include <Omega_h_library.hpp>
#include <Omega_h_mesh.hpp>
#include <Omega_h_array.hpp>
#include <cmath>
#include <cstdio>
#include <string>

int main(int argc,char** argv) {
  Omega_h::Library library(&argc,&argv);
  if(argc!=3) return 2;
  const std::string mode=argv[1];
  if(mode=="create") {
    auto mesh=Omega_h::build_box(library.world(),OMEGA_H_SIMPLEX,
                                1.,1.,1.,1,1,1,false);
    Omega_h::binary::write(argv[2],&mesh);
    return 0;
  }
  if(mode!="verify" && mode!="verify-reactivation") return 2;
  auto mesh=Omega_h::binary::read(argv[2],&library);
  const Omega_h::HostRead<double> flux(mesh.get_array<double>(3,"flux"));
  const Omega_h::HostRead<double> volume(mesh.get_array<double>(3,"volume"));
  // The same six-tet box and +x trajectory used by the existing driver test.
  // Segment lengths in cells 2,3,4 are .3,.1,.5; active weights sum to six.
  const double original[6]={0.,0.,1.8,.6,3.,0.};
  const double reactivated[6]={0.,0.,1.6,.4,1.5,0.};
  const double* expected=mode=="verify-reactivation"?reactivated:original;
  const double expected_sum=mode=="verify-reactivation"?3.5:5.4;
  if(mesh.nelems()!=6) return 3;
  double sum=0;
  bool cells_ok=true;
  for(int e=0;e<mesh.nelems();++e) {
    const double actual=flux[e]*volume[e];
    sum+=actual;
    cells_ok=cells_ok && std::isfinite(actual) && std::abs(actual-expected[e])<1e-10;
    std::printf("CELL_SCORE cell=%d actual=%.17g expected=%.17g\n",e,actual,expected[e]);
  }
  std::printf("INTEGRATED_FLUX actual=%.17g expected=%.17g\n",sum,expected_sum);
  return cells_ok && std::isfinite(sum)&&std::abs(sum-expected_sum)<1e-10 ? 0:1;
}
