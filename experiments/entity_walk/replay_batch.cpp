#include <string>
#include <pumitally/PumiTally.h>
#include <Kokkos_Core.hpp>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <vector>
struct Bank {
 std::string path;std::uint64_t n=0;double expected=0;std::vector<double> origin,target,weight;std::vector<int8_t> flying,input_flying;int reps;
 Bank(std::string file,int repetitions):path(file),reps(repetitions){std::ifstream in(file,std::ios::binary);char magic[9];in.read(magic,9);in.read(reinterpret_cast<char*>(&n),8);in.read(reinterpret_cast<char*>(&expected),8);if(!in||std::memcmp(magic,"PTREPLAY1",9)||!n||n>INT32_MAX/3)throw std::runtime_error("invalid bank");origin.resize(3*n);target.resize(3*n);weight.resize(n);flying.resize(n);input_flying.resize(n);auto read=[&](auto& v){in.read(reinterpret_cast<char*>(v.data()),v.size()*sizeof(v[0]));};read(origin);read(target);read(weight);read(input_flying);if(!in)throw std::runtime_error("truncated bank");}
 void run(pumitally::PumiTally& tally,int round){
  std::printf("REPLAY_CASE_BEGIN round=%d input=%s repetitions=%d\n",round,path.c_str(),reps);std::printf("REPLAY_EXPECTED particles=%llu flux=%.17g\n",(unsigned long long)n,expected);std::fflush(stdout);
  std::vector<double> times;
  for(int repeat=-1;repeat<reps;++repeat){std::copy(input_flying.begin(),input_flying.end(),flying.begin());tally.CopyInitialPosition(origin.data(),int(3*n));tally.DiscardBatchTally();Kokkos::fence();auto start=std::chrono::steady_clock::now();tally.MoveToNextLocation(origin.data(),target.data(),flying.data(),weight.data(),int(3*n));Kokkos::fence();double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();std::printf("REPLAY_TIME repetition=%d seconds=%.17g\n",repeat,seconds);if(repeat>=0)times.push_back(seconds);tally.AccumulateBatchTally(1.);std::fflush(stdout);}
  std::sort(times.begin(),times.end());std::printf("REPLAY_RESULT particles=%llu median_seconds=%.17g repetitions=%d\n",(unsigned long long)n,times[times.size()/2],reps);std::printf("REPLAY_CASE_END round=%d input=%s\n",round,path.c_str());std::fflush(stdout);
 }
};
int main(int argc,char**argv){try{
 if(argc<3)throw std::runtime_error("replay_batch mesh repetitions:path ...");std::vector<Bank> banks;for(int i=2;i<argc;++i){std::string arg=argv[i];auto colon=arg.find(':');banks.emplace_back(arg.substr(colon+1),std::stoi(arg.substr(0,colon)));if(banks.back().n!=banks.front().n)throw std::runtime_error("mixed counts");}
 auto start=std::chrono::steady_clock::now();pumitally::PumiTally tally(argv[1],int(banks.front().n),argc,argv);std::printf("REPLAY_GEOMETRY_SETUP seconds=%.17g\n",std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count());std::fflush(stdout);
 for(int round=0;round<2;++round){if(round==0){for(auto& bank:banks)bank.run(tally,round);}else{for(auto it=banks.rbegin();it!=banks.rend();++it)it->run(tally,round);}}
 return 0;
 }catch(const std::exception& e){std::fprintf(stderr,"REPLAY_ERROR %s\n",e.what());return 1;}}
