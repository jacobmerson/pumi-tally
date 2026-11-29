#include "PumiTallyImpl.h"
#include "TrackLengthScore.h"
#include <pumipic_entity_precomputed.hpp>
#include <pumipic_ptcl_ops.hpp>
#include <cstdlib>
#include <stdexcept>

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
} // namespace pumitally
