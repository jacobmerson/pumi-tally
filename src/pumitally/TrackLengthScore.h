#ifndef PUMITALLY_TRACK_LENGTH_SCORE_H
#define PUMITALLY_TRACK_LENGTH_SCORE_H

#include <Kokkos_Core.hpp>

namespace pumitally {

// The caller selects the physical scoring element and filters inactive or
// initial-placement particles. Batch normalization remains outside this step.
template<class Flux>
KOKKOS_INLINE_FUNCTION void ScoreTrackLength(const Flux& flux, int element,
                                           double length, double weight) {
  const double contribution = length * weight;
  Kokkos::atomic_add(&flux[element], contribution);
}

} // namespace pumitally
#endif
