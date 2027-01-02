#include "lift.hpp"
#include "peaks.hpp"

int main() {
    using namespace trit;
    // This is a fixed-instance computation with no input files.
    for (u32 u = 2; u <= F::p / u; u++) {
        assert(F::p % u != 0);
    }
    static_assert(823543LL < F::p && 46656LL * 84 * 84 < F::p);
    shared();
    cout << "Shared labels excluded." << endl;
    Space x;
    cout << "Four-site dictionary size " << ssize(x.rays) << endl;
    Separate s(x);
    s.run();
    cout << "Transverse case excluded." << endl;
}
