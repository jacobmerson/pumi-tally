#include <pumitally/PumiTally.h>
#include <cstdio>
#include <exception>
int main(int argc,char** argv){
  if(argc!=2)return 2;
  try {
    constexpr int n=4;double origin[3*n],target[3*n];
    double weights[n]={1.,2.,3.,100.};int8_t flying[n]={0,1,1,0};
    for(int p=0;p<n;++p){origin[3*p]=.1;origin[3*p+1]=.4;origin[3*p+2]=.5;for(int d=0;d<3;++d)target[3*p+d]=origin[3*p+d];}
    target[0]=1.1;target[3]=.3;target[6]=.6;target[9]=1.1;
    pumitally::PumiTally tally(argv[1],n,argc,argv);tally.CopyInitialPosition(origin,3*n);
    tally.MoveToNextLocation(origin,target,flying,weights,3*n);
    for(auto flag:flying)if(flag!=0)return 3;
    origin[3]=.3;origin[6]=.6;
    target[0]=.5;target[3]=1.1;target[6]=1.1;
    flying[0]=1;flying[1]=0;flying[2]=1;flying[3]=0;
    tally.MoveToNextLocation(origin,target,flying,weights,3*n);
    for(auto flag:flying)if(flag!=0)return 3;
    tally.AccumulateBatchTally(1.);tally.WriteTallyResults();
    std::puts("REACTIVATION completed; verify cell integrals {0,0,1.6,.4,1.5,0}");
  } catch(const std::exception& error){std::fprintf(stderr,"%s\n",error.what());return 1;}
  return 0;
}
