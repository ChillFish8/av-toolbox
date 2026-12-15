mod winograd;

use av_toolbox_gpu::tune::SiteCandidate;

use super::Candidate;

#[test]
fn every_candidate_round_trips_by_name() {
    for &candidate in Candidate::ALL {
        assert_eq!(Candidate::from_name(candidate.name()), Some(candidate));
    }
}
