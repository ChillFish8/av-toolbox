/// Folds `index` back into a row of `length` samples without repeating the edge sample.
///
/// So `-1` reads `1` and `length` reads `length - 2`. An index any distance out folds back and
/// forth until it lands inside.
pub fn reflect(index: i32, length: i32) -> i32 {
    if length <= 1 {
        return 0;
    }

    let period = 2 * length - 2;
    let folded = index.abs() % period;
    if folded >= length { period - folded } else { folded }
}

/// Folds `index` back into a row of `length` samples, repeating the edge sample.
///
/// So `-1` reads `0` and `length` reads `length - 1`. An index any distance out folds back and
/// forth until it lands inside.
pub fn mirror(index: i32, length: i32) -> i32 {
    let period = 2 * length;
    let mut folded = index;
    if folded < 0 {
        folded = -folded - 1;
    }

    folded %= period;
    if folded >= length {
        folded = period - 1 - folded;
    }

    folded
}

/// What a pass reads past the edge of a plane.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum Edge {
    /// Folds back without repeating the edge sample.
    Reflect,
    /// Repeats the edge sample.
    Clamp,
}

impl Edge {
    pub const fn as_spec(self) -> u32 {
        match self {
            Self::Reflect => 0,
            Self::Clamp => 1,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Edge, mirror, reflect};

    #[test]
    fn reflect_folds_without_repeating_edges() {
        assert_eq!(reflect(-1, 5), 1);
        assert_eq!(reflect(0, 5), 0);
        assert_eq!(reflect(4, 5), 4);
        assert_eq!(reflect(5, 5), 3);
        assert_eq!(reflect(-3, 1), 0);
    }

    #[test]
    fn mirror_folds_repeating_edges() {
        assert_eq!(mirror(-1, 5), 0);
        assert_eq!(mirror(-2, 5), 1);
        assert_eq!(mirror(4, 5), 4);
        assert_eq!(mirror(5, 5), 4);
        assert_eq!(mirror(6, 5), 3);
    }

    #[test]
    fn edge_spec_constants_are_stable() {
        assert_eq!(Edge::Reflect.as_spec(), 0);
        assert_eq!(Edge::Clamp.as_spec(), 1);
    }
}
