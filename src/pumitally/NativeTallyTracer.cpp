#include "PumiTallyImpl.h"
#include "TrackLengthScore.h"
#include <pumipic_entity_precomputed.hpp>
#include <pumipic_ptcl_ops.hpp>
#include <cstdlib>
#include <stdexcept>
#include <array>
#include <algorithm>
#include <cstdint>
#ifdef PP_USE_CUDA
#include <cuda_runtime_api.h>
#include <unistd.h>
#endif

namespace pumitally {
namespace n=pumipic::entity_native;
using Backend=pumipic::DPS<PPParticle>;

// The physics action runs inside the traversal kernel. Storage ownership is
// independent of event.region, which owns this physical path segment's score.
template<class Flying,class Weight>
struct DeviceTally {
  Flying flying;
  Weight weight;
  Omega_h::Write<double> flux;
  bool initial;
  KOKKOS_INLINE_FUNCTION n::Action operator()(int pid,const n::Event<3>& event,
                                             Omega_h::Vector<3>& destination) const {
    if(!initial && flying(pid)==1 && event.region>=0)
      ScoreTrackLength(flux,event.region,event.length,weight(pid));
    if(event.exterior) {
      destination=event.end;
      return n::Action::terminate;
    }
    return n::Action::proceed;
  }
};

#ifdef PP_USE_CUDA
// Own only registrations made for this call. Existing registrations remain
// caller-owned. The caller promises full ranges for externally mapped inputs.
struct MappedRanges {
  void* device[4]{};
  std::array<void*,4> owned{};
  int registrations=0;
  ~MappedRanges(){for(int i=registrations-1;i>=0;--i)cudaHostUnregister(owned[i]);}
  bool unavailable=false;
  bool get(void** device,void* host) {
    cudaPointerAttributes attributes{};
    const auto error=cudaPointerGetAttributes(&attributes,host);
    if(error!=cudaSuccess) {
      if(error==cudaErrorInvalidValue){cudaGetLastError();return false;}
      throw std::runtime_error(std::string("cudaPointerGetAttributes: ")+cudaGetErrorString(error));
    }
    if(attributes.type==cudaMemoryTypeUnregistered)return false;
    if(attributes.type!=cudaMemoryTypeHost||!attributes.devicePointer){unavailable=true;return false;}
    *device=attributes.devicePointer;return true;
  }
  bool acquire(void* const host[4],const std::size_t bytes[4]) {
    std::array<std::pair<std::uintptr_t,std::uintptr_t>,4> ranges{};int count=0;
    const long queried=sysconf(_SC_PAGESIZE);
    const std::uintptr_t page=queried>0?std::uintptr_t(queried):4096;
    for(int i=0;i<4;++i)if(!get(&device[i],host[i])) {
      const auto begin=reinterpret_cast<std::uintptr_t>(host[i]);
      ranges[count++]={begin/page*page,(begin+bytes[i]+page-1)/page*page};
    }
    // Avoid attempting overlapping registrations for mixed externally mapped
    // and pageable inputs. The ordinary driver remains available for them.
    if(unavailable || (count>0 && count<4))return false;
    std::sort(ranges.begin(),ranges.begin()+count);
    for(int i=0;i<count;){
      auto begin=ranges[i].first,end=ranges[i].second;++i;
      while(i<count&&ranges[i].first<=end){end=std::max(end,ranges[i].second);++i;}
      void* pointer=reinterpret_cast<void*>(begin);
      const auto error=cudaHostRegister(pointer,end-begin,cudaHostRegisterDefault);
      if(error!=cudaSuccess){
        if(error==cudaErrorHostMemoryAlreadyRegistered||error==cudaErrorNotSupported||
           error==cudaErrorMemoryAllocation||error==cudaErrorInvalidValue){cudaGetLastError();return false;}
        throw std::runtime_error(std::string("cudaHostRegister: ")+cudaGetErrorString(error));
      }
      owned[registrations++]=pointer;
    }
    for(int i=0;i<4;++i)if(!get(&device[i],host[i]))return false;
    return true;
  }
};
#endif
struct FixedWeightTally {
  double weight;
  const Omega_h::Write<double>& flux;
  KOKKOS_INLINE_FUNCTION n::Action operator()(int,const n::Event<3>& event,
      Omega_h::Vector<3>& destination)const {
    if(event.region>=0)ScoreTrackLength(flux,event.region,event.length,weight);
    if(event.exterior){destination=event.end;return n::Action::terminate;}
    return n::Action::proceed;
  }
};
struct RelocateOnly {
  KOKKOS_INLINE_FUNCTION n::Action operator()(int,const n::Event<3>& event,
      Omega_h::Vector<3>& destination)const {
    if(event.exterior){destination=event.end;return n::Action::terminate;}
    return n::Action::proceed;
  }
};

struct NativeTallyTracer::Impl {
  pumipic::Mesh& picparts;
  PPPS* particles;
  Backend* backend;
  ParticleAtElemBoundary& handler;
  std::unique_ptr<n::PrecomputedGeometry> geometry;
  n::Workspace<typename Backend::memory_space> workspace;
  typename PPPS::kkLidView reusable_parents;
  unsigned cleanup=0; // Independent experimental bits: reuse=1, reset=2, commit=4, stationary=8, paused=16.


  Impl(pumipic::Mesh& mesh,PPPS* ps,ParticleAtElemBoundary& callback,double alpha)
      :picparts(mesh),particles(ps),backend(dynamic_cast<Backend*>(ps)),handler(callback) {
    if(!backend) throw std::runtime_error("Native tally replay currently requires DPS");
    if(mesh.comm()->size()!=1)
      throw std::runtime_error("Native tally replay requires one MPI rank; entity-ID exchange is not implemented");
    if(const char* value=std::getenv("PUMITALLY_CLEANUP")) cleanup=std::stoul(value);
    double limit=0;
    if(const char* value=std::getenv("PUMITALLY_COORDINATE_LIMIT")) limit=std::stod(value);
    auto cache=n::precomputed::prepare(*mesh.mesh(),limit,alpha);
    if(!cache.valid)
      throw std::runtime_error("Native tally geometry rejected mesh/envelope at stage "+std::to_string(cache.failure_stage));
    geometry=std::make_unique<n::PrecomputedGeometry>(*mesh.mesh(),cache);
    std::printf("NATIVE_TALLY coordinate_limit=%.17g particle_fields=%d\n",cache.coordinate_limit,PPParticle::size);
  }

  int move_mapped(double* host_origin,double* host_target,int8_t* host_flying,
      double* host_weight,int count,bool migrate_final) {
    if(count==0)return 1;
    if(count!=particles->nPtcls())throw std::runtime_error("Mapped replay requires fixed particle count");
    Kokkos::Timer preparation;
    int registrations=0;
#ifdef PP_USE_CUDA
    MappedRanges mapped;
    void* host[4]={host_origin,host_target,host_flying,host_weight};
    const std::size_t bytes[4]={std::size_t(count)*3*sizeof(double),std::size_t(count)*3*sizeof(double),std::size_t(count)*sizeof(int8_t),std::size_t(count)*sizeof(double)};
    if(!mapped.acquire(host,bytes)) {
      std::printf("MAPPED_FUSED used=0 mapping_unavailable\n");return -1;
    }
    const auto input_origin=static_cast<const double*>(mapped.device[0]);
    const auto input_target=static_cast<const double*>(mapped.device[1]);
    const auto input_flying=static_cast<const int8_t*>(mapped.device[2]);
    const auto input_weight=static_cast<const double*>(mapped.device[3]);
    registrations=mapped.registrations;
#else
    const auto input_origin=host_origin;
    const auto input_target=host_target;
    const auto input_flying=host_flying;
    const auto input_weight=host_weight;
#endif
    const double preparation_ms=1000*preparation.seconds();
    const auto capacity=backend->capacity();
    if(workspace.parameter.extent(0)!=std::size_t(capacity)) {
      workspace.parameter=decltype(workspace.parameter)(Kokkos::ViewAllocateWithoutInitializing("mapped_parameter"),capacity);
      workspace.status=decltype(workspace.status)(Kokkos::ViewAllocateWithoutInitializing("mapped_status"),capacity);
    }
    workspace.owner=backend;
    if(reusable_parents.extent(0)!=std::size_t(capacity))
      reusable_parents=typename PPPS::kkLidView(Kokkos::ViewAllocateWithoutInitializing("mapped_parents"),capacity);
    const auto parents=reusable_parents;const auto statuses=workspace.status;const auto parameters=workspace.parameter;
    auto origin=backend->template native_member<0>();auto target=backend->template native_member<1>();
    const auto logical=backend->template native_member<2>();auto flying=backend->template native_member<3>();
    auto weight=backend->template native_member<4>();auto ids=backend->template native_member<5>();auto dims=backend->template native_member<6>();
    const auto g=*geometry;
    const auto flux=handler.flux;
    auto fused=PS_LAMBDA(int old_parent,int pid,bool mask) {
      parents(pid)=-1;statuses(pid)=int(n::Status::complete);parameters(pid)=0.;
      if(!mask)return;
      const int id=logical(pid);
      if(id<0||id>=count){parents(pid)=old_parent;statuses(pid)=int(n::Status::unresolved);return;}
      flying(pid)=static_cast<unsigned char>(input_flying[id]);
      if(flying(pid)!=1) {
        weight(pid)=input_weight[id];
        for(int d=0;d<3;++d)target(pid,d)=0;
        parents(pid)=g.entities.owning_element({ids(pid),dims(pid)});return;
      }
      n::State<3> state;
      bool matched=ids(pid)>=0&&dims(pid)>=0&&dims(pid)<=3;
      for(int d=0;d<3;++d){state.origin[d]=origin(pid,d);state.destination[d]=input_origin[3*id+d];matched&=state.origin[d]==state.destination[d];target(pid,d)=state.destination[d];}
      state.location={ids(pid),dims(pid)};
      if(!matched) {
        weight(pid)=0.;
        for(int pass=0;pass<4096;++pass){n::walk(g,state,pid,RelocateOnly{},100000);if(state.status!=n::Status::yielded)break;}
      } else state.status=n::Status::complete;
      if(state.status==n::Status::complete||state.status==n::Status::exited) {
        parents(pid)=g.entities.owning_element(state.location);
        for(int d=0;d<3;++d){state.origin[d]=state.destination[d];origin(pid,d)=state.origin[d];state.destination[d]=input_target[3*id+d];target(pid,d)=state.destination[d];}
        state.parameter=0;state.status=n::Status::active;
        const double fixed_weight=input_weight[id];weight(pid)=fixed_weight;
        const FixedWeightTally action{fixed_weight,flux};
        for(int pass=0;pass<4096;++pass){n::walk(g,state,pid,action,100000);if(state.status!=n::Status::yielded)break;}
        if(migrate_final)parents(pid)=g.entities.owning_element(state.location);
      } else parents(pid)=old_parent;
      statuses(pid)=int(state.status);parameters(pid)=state.parameter;
      ids(pid)=state.location.id;dims(pid)=state.location.dim;
      const bool complete=state.status==n::Status::complete||state.status==n::Status::exited;
      for(int d=0;d<3;++d){origin(pid,d)=complete?state.destination[d]:state.origin[d];target(pid,d)=complete?0.:state.destination[d];}
    };
    backend->parallel_for(fused,"native_tally_mapped_fused");
    int state=0;
    Kokkos::parallel_reduce("mapped_tally_completion",capacity,KOKKOS_LAMBDA(int pid,int& maximum){
      const int status=statuses(pid);
      const int flag=status==int(n::Status::unresolved)?2:(status==int(n::Status::active)||status==int(n::Status::yielded)?1:0);
      if(flag>maximum)maximum=flag;
    },Kokkos::Max<int>(state));
    if(state==0)backend->rebuild(parents);
    Kokkos::fence();
    if(std::getenv("PUMITALLY_REPLAY_CHECK"))std::printf("MAPPED_FUSED used=1 registrations=%d prepare_ms=%.9g state=%d\n",registrations,preparation_ms,state);
    return state==0?1:0;
  }

  bool search(bool migrate) {
    auto origin=backend->template native_member<0>();
    auto target=backend->template native_member<1>();
    const auto flying=backend->template native_member<3>();
    const auto weight=backend->template native_member<4>();
    const DeviceTally<decltype(flying),decltype(weight)> action{
        flying,weight,handler.flux,handler.is_initial_track};
    bool stationary=false;
    if((cleanup&8) && !handler.is_initial_track) {
      const auto ids=backend->template native_member<5>();
      const auto dims=backend->template native_member<6>();
      auto needs_walk=KOKKOS_LAMBDA(int pid) {
        if(ids(pid)<0 || dims(pid)<0 || dims(pid)>3) return true;
        for(int d=0;d<3;++d) if(origin(pid,d)!=target(pid,d)) return true;
        return false;
      };
      stationary=backend->count_if(needs_walk,"native_tally_exact_stationary_check")==0;
    }
    if(!stationary) {
      if((cleanup&2) && backend->nPtcls()>0) {
        const auto capacity=backend->capacity();
        if(workspace.parameter.extent(0)!=std::size_t(capacity)) {
          workspace.parameter=decltype(workspace.parameter)(Kokkos::ViewAllocateWithoutInitializing("entity_native/parameter"),capacity);
          workspace.status=decltype(workspace.status)(Kokkos::ViewAllocateWithoutInitializing("entity_native/status"),capacity);
        }
        workspace.owner=backend;
        const auto parameter=workspace.parameter;
        const auto status=workspace.status;
        auto begin=PS_LAMBDA(int,int pid,bool mask) {
          parameter(pid)=0.;
          status(pid)=int(mask?n::Status::active:n::Status::complete);
        };
        backend->parallel_for(begin,"native_tally_fused_reset");
      } else workspace.reset(*backend);
      const auto statuses=workspace.status;
      if((cleanup&16) && !handler.is_initial_track) {
        // The driver sets paused destinations equal to their resident origins;
        // these particles have no physical segment or scoring action to process.
        auto pause=PS_LAMBDA(int,int pid,bool mask) {
          if(mask && flying(pid)!=1) statuses(pid)=int(n::Status::complete);
        };
        backend->parallel_for(pause,"native_tally_skip_paused");
      }
      bool complete=false;
      for(int pass=0;pass<4096;++pass) {
        n::walk_particles<3>(*backend,*geometry,origin,target,workspace,action,100000);
        int state=0;
        Kokkos::parallel_reduce("native_tally_completion",backend->capacity(),
            KOKKOS_LAMBDA(int pid,int& maximum) {
          const int status=statuses(pid);
          const int flag=status==int(n::Status::unresolved)?2:
            (status==int(n::Status::yielded)||status==int(n::Status::active)?1:0);
          if(flag>maximum) maximum=flag;
        },Kokkos::Max<int>(state));
        if(state>=2) return false;
        if(state==0) {complete=true;break;}
      }
      if(!complete) return false;
    }
    typename PPPS::kkLidView parents;
    if(migrate) {
      if(cleanup&1) {
        if(reusable_parents.extent(0)!=std::size_t(particles->capacity()))
          reusable_parents=typename PPPS::kkLidView(Kokkos::ViewAllocateWithoutInitializing("native_tally_reusable_parents"),particles->capacity());
        parents=reusable_parents;
      } else parents=typename PPPS::kkLidView("native_tally_rebuild_parents",particles->capacity());
    }
    const auto ids=backend->template native_member<5>();
    const auto dims=backend->template native_member<6>();
    const auto entities=geometry->entities;
    if(migrate && (cleanup&4)) {
      auto commit=PS_LAMBDA(int,int pid,bool mask) {
        parents(pid)=mask?entities.owning_element({ids(pid),dims(pid)}):-1;
        if(!mask) return;
        for(int d=0;d<3;++d) {origin(pid,d)=target(pid,d);target(pid,d)=0;}
      };
      backend->parallel_for(commit,"native_tally_fused_commit_parents");
    } else {
      auto commit=PS_LAMBDA(int,int pid,bool mask) {
        if(!mask) return;
        for(int d=0;d<3;++d) {origin(pid,d)=target(pid,d);target(pid,d)=0;}
      };
      backend->parallel_for(commit,"native_tally_commit_positions");
      if(migrate) {
        auto assign=PS_LAMBDA(int,int pid,bool mask) {
          parents(pid)=mask?entities.owning_element({ids(pid),dims(pid)}):-1;
        };
        backend->parallel_for(assign,"native_tally_rebuild_parents");
      }
    }
    if(migrate) pumipic::migrate_lb_ptcls(picparts,particles,parents,1.05);
    return true;
  }
};

NativeTallyTracer::NativeTallyTracer(pumipic::Mesh& mesh,PPPS* particles,
    ParticleAtElemBoundary& handler,double alpha)
    :impl_(std::make_unique<Impl>(mesh,particles,handler,alpha)) {}
NativeTallyTracer::~NativeTallyTracer()=default;
bool NativeTallyTracer::search(bool migrate) {return impl_->search(migrate);}
int NativeTallyTracer::move_mapped(double* origin,double* target,int8_t* flying,double* weight,int count,bool migrate) {
  return impl_->move_mapped(origin,target,flying,weight,count,migrate);
}

} // namespace pumitally
