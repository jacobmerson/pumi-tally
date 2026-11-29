// Exercises the real public driver, including staging, source relocation,
// inactive particles, vacuum clipping, and batch accumulation.
#include <string>
#include <pumitally/PumiTally.h>
#include <cstdio>
#include <exception>

int main(int argc, char** argv) {
  if(argc != 2) {
    std::fprintf(stderr,"usage: replay_api_smoke unit_cube.osh\n");
    return 2;
  }
  try {
    constexpr int count=4;
    double origin[3*count], destination[3*count];
    double weights[count]={1.,2.,3.,100.};
    int8_t flying[count]={1,1,1,0};
    for(int p=0;p<count;++p) {
      origin[3*p]=.1; origin[3*p+1]=.4; origin[3*p+2]=.5;
      destination[3*p]=1.1; destination[3*p+1]=.4;
      destination[3*p+2]=.5;
    }
    pumitally::PumiTally tally(argv[1],count,argc,argv);
    tally.CopyInitialPosition(origin,3*count);
    tally.MoveToNextLocation(origin,destination,flying,weights,3*count);
    tally.AccumulateBatchTally(1.);
    tally.WriteTallyResults();
    for(auto flag:flying) if(flag!=0) return 3;
    std::puts("PUBLIC_API_SMOKE completed; verify integrated flux=5.4 from fluxresult.osh");
  } catch(const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
  }
}
