// Generate the same synthetic corpus as the walker-only experiments, then
// replay it through the real public PUMI-Tally driver in a separate process.
#include <string>
#ifdef PUMITALLY_PROFILE_ONE_CALL
#include <cuda_profiler_api.h>
#include <cuda_runtime_api.h>
#endif
#include <pumitally/PumiTally.h>
#include <Omega_h_library.hpp>
#include <Omega_h_file.hpp>
#include <Omega_h_mesh.hpp>
#include <particle_structs.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <vector>
namespace o=Omega_h;
using DS=pumipic::DPS<pumipic::MemberTypes<double[3],double[3],int>>;
#include "walk_corpus.hpp"

template<class T> void write(std::ofstream& out,const std::vector<T>& values) {
  out.write(reinterpret_cast<const char*>(values.data()),values.size()*sizeof(T));
}
template<class T> void read(std::ifstream& in,std::vector<T>& values) {
  in.read(reinterpret_cast<char*>(values.data()),values.size()*sizeof(T));
  if(!in) throw std::runtime_error("truncated replay input");
}
int main(int argc,char** argv) {
  try {
    if(argc<2) throw std::runtime_error("expected generate or bench");
    const std::string mode=argv[1];
    if(mode=="generate") {
      if(argc!=7&&argc!=8) throw std::runtime_error("generate mesh.osh oracle count mfp/diameter output.bin [input|cell]");
      const std::string ordering=argc==8?argv[7]:"input";
      if(ordering!="input"&&ordering!="cell") throw std::runtime_error("unknown particle ordering");
      const int count=std::stoi(argv[4]);const double ratio=std::stod(argv[5]);
      if(count<=0 || count>INT32_MAX/3 || !(ratio>0)) return 2;
      o::Library library(&argc,&argv);
      auto mesh=o::binary::read(argv[2],&library);
      HostMesh host(mesh,argv[3]);
      if(!host.oracle.box) throw std::runtime_error("replay validation requires the established box oracle");
      std::vector<double> origin(3*count),target(3*count),weights(count);
      std::vector<int8_t> flying(count,1);
      std::vector<int> cells(count);
      std::vector<double> local_diameter(count);
      double expected=0;
      for(int id=0;id<count;++id) {
        const auto ray=host.ray(id,true,ratio);
        cells[id]=ray.seed;local_diameter[id]=ray.diameter;
        double length2=0;
        for(int d=0;d<3;++d) {
          origin[3*id+d]=ray.a[d];target[3*id+d]=ray.b[d];
          const double delta=ray.b[d]-ray.a[d];length2+=delta*delta;
        }
        weights[id]=.25+uniform(std::uint64_t(id)+217701);
        // Include inactive particles in the real input/staging path.
        flying[id]=(id%11)!=0;
        if(flying[id]) expected+=weights[id]*std::sqrt(length2)*host.first_exit(ray);
      }
      auto fingerprint=[&] {
        std::array<std::uint64_t,2> result{};
        for(int id=0;id<count;++id) {
          std::uint64_t h=1469598103934665603ULL;
          for(int d=0;d<3;++d) {h=(h^bits(origin[3*id+d]))*1099511628211ULL;h=(h^bits(target[3*id+d]))*1099511628211ULL;}
          h=(h^bits(weights[id]))*1099511628211ULL;
          h=mix(h^std::uint64_t(flying[id]));result[0]^=h;result[1]+=h;
        }
        return result;
      };
      const auto before=fingerprint();
      if(ordering=="cell") {
        std::vector<int> order(count);std::iota(order.begin(),order.end(),0);
        std::stable_sort(order.begin(),order.end(),[&](int a,int b){return cells[a]<cells[b];});
        std::vector<double> new_origin(3*count),new_target(3*count),new_weights(count);
        std::vector<int8_t> new_flying(count);
        for(int id=0;id<count;++id) {
          const int old=order[id];
          for(int d=0;d<3;++d) {new_origin[3*id+d]=origin[3*old+d];new_target[3*id+d]=target[3*old+d];}
          new_weights[id]=weights[old];new_flying[id]=flying[old];
        }
        origin.swap(new_origin);target.swap(new_target);weights.swap(new_weights);flying.swap(new_flying);
      }
      if(before!=fingerprint()) throw std::runtime_error("particle ordering changed the flight multiset");
      std::printf("REPLAY_ORDER %s multiset_xor=%llu multiset_sum=%llu\n",ordering.c_str(),
                  static_cast<unsigned long long>(before[0]),static_cast<unsigned long long>(before[1]));
      std::ofstream out(argv[6],std::ios::binary);
      const std::uint64_t n=count;out.write("PTREPLAY1",9);
      out.write(reinterpret_cast<const char*>(&n),sizeof(n));
      out.write(reinterpret_cast<const char*>(&expected),sizeof(expected));
      write(out,origin);write(out,target);write(out,weights);write(out,flying);
      if(!out) throw std::runtime_error("failed to write replay input");
      if(const char* path=std::getenv("PUMITALLY_REPLAY_META")) {
        if(ordering!="input")throw std::runtime_error("Replay metadata requires input ordering");
        std::ofstream meta(path,std::ios::binary);meta.write("PMETA001",8);
        meta.write(reinterpret_cast<const char*>(&n),sizeof(n));
        write(meta,cells);write(meta,local_diameter);
        if(!meta)throw std::runtime_error("failed to write replay metadata");
      }
      std::printf("REPLAY_INPUT particles=%d ratio=%.17g mean_diameter=%.17g expected_flux=%.17g\n",count,ratio,host.mean_diameter,expected);
      return 0;
    }
    if(mode!="bench"||(argc!=5&&argc!=6)) throw std::runtime_error("bench mesh.osh input.bin repetitions [resident|reincarnate]");
    const std::string replay_mode=argc==6?argv[5]:"resident";
    if(replay_mode!="resident"&&replay_mode!="reincarnate") throw std::runtime_error("unknown replay mode");
    std::printf("REPLAY_MODE %s\n",replay_mode.c_str());
    const int repetitions=std::stoi(argv[4]);if(repetitions<1) return 2;
    std::ifstream in(argv[3],std::ios::binary);
    char magic[9];in.read(magic,9);std::uint64_t n=0;double expected=0;
    in.read(reinterpret_cast<char*>(&n),sizeof(n));
    in.read(reinterpret_cast<char*>(&expected),sizeof(expected));
    if(!in || std::memcmp(magic,"PTREPLAY1",9) || n==0 || n>INT32_MAX/3) throw std::runtime_error("invalid replay input");
    std::vector<double> origin(3*n),target(3*n),weight(n);
    std::vector<int8_t> flying(n),input_flying(n);
    read(in,origin);read(in,target);read(in,weight);read(in,input_flying);
    std::printf("REPLAY_EXPECTED particles=%llu flux=%.17g\n",static_cast<unsigned long long>(n),expected);
    std::fflush(stdout);
    using Clock=std::chrono::steady_clock;
    auto start=Clock::now();
    pumitally::PumiTally tally(argv[2],int(n),argc,argv);
    tally.CopyInitialPosition(origin.data(),int(3*n));Kokkos::fence();
    std::printf("REPLAY_INITIALIZATION seconds=%.17g\n",std::chrono::duration<double>(Clock::now()-start).count());
#ifdef PUMITALLY_PROFILE_ONE_CALL
    // Diagnostic only: registration is outside the transport timer. Production
    // benefit requires caller-owned pinned inputs with a reusable lifetime.
    struct PinnedInputs {
      std::vector<void*> buffers;
      void add(void* buffer,std::size_t bytes) {
        const auto error=cudaHostRegister(buffer,bytes,cudaHostRegisterDefault);
        if(error!=cudaSuccess) throw std::runtime_error(std::string("cudaHostRegister: ")+cudaGetErrorString(error));
        buffers.push_back(buffer);
      }
      ~PinnedInputs(){for(void* buffer:buffers)cudaHostUnregister(buffer);}
    } pinned;
    if(std::getenv("PUMITALLY_PIN_REPLAY_INPUT")) {
      const auto begin=Clock::now();
      pinned.add(origin.data(),origin.size()*sizeof(double));
      pinned.add(target.data(),target.size()*sizeof(double));
      pinned.add(weight.data(),weight.size()*sizeof(double));
      pinned.add(flying.data(),flying.size()*sizeof(int8_t));
      std::printf("REPLAY_PIN_REGISTRATION seconds=%.17g\n",std::chrono::duration<double>(Clock::now()-begin).count());
    }
#endif
    std::vector<double> times;
    for(int repeat=-1;repeat<repetitions;++repeat) {
      std::copy(input_flying.begin(),input_flying.end(),flying.begin());
      // Match an ordinary transport call whose supplied origin is the current
      // particle position. Repeating unchanged flights otherwise adds an
      // unintended reverse walk in the driver's origin-relocation stage.
      // Source placement/reset is preparation, outside the measured API call.
      if(replay_mode=="resident") tally.CopyInitialPosition(origin.data(),int(3*n));
      tally.DiscardBatchTally();Kokkos::fence();
#ifdef PUMITALLY_PROFILE_ONE_CALL
      if(repeat==0 && cudaProfilerStart()!=cudaSuccess) throw std::runtime_error("cudaProfilerStart failed");
#endif
      start=Clock::now();
      tally.MoveToNextLocation(origin.data(),target.data(),flying.data(),weight.data(),int(3*n));
      Kokkos::fence();
      const double elapsed=std::chrono::duration<double>(Clock::now()-start).count();
#ifdef PUMITALLY_PROFILE_ONE_CALL
      if(repeat==0 && cudaProfilerStop()!=cudaSuccess) throw std::runtime_error("cudaProfilerStop failed");
#endif
      std::printf("REPLAY_TIME repetition=%d seconds=%.17g\n",repeat,elapsed);
      if(repeat>=0) times.push_back(elapsed);
      // Optional diagnostic in the implementation checks the actual GPU tally
      // before accumulation, outside the timed MoveToNextLocation call.
      tally.AccumulateBatchTally(1.);
      std::fflush(stdout);
    }
    std::sort(times.begin(),times.end());
    const double median=times[times.size()/2];
    std::printf("REPLAY_RESULT particles=%llu median_seconds=%.17g repetitions=%d\n",static_cast<unsigned long long>(n),median,repetitions);
    return 0;
  } catch(const std::exception& error) {
    std::fprintf(stderr,"REPLAY_ERROR %s\n",error.what());return 1;
  }
}
