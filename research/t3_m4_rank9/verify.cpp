#include "match.hpp"
#include "paired.hpp"
int main() {
    using namespace trit;
    for (u32 u = 2; u <= F::p / u; u++) {
        assert(F::p % u != 0);
    }
    static_assert(823543LL * 9 < F::p);
    assert(Sym().verify() == 41);
    Census b;
    b.check_readouts();
    lower(b.d);
    ordinary(b);
    for (int q : {4, 52}) {
        paired(q, b.d);
    }
    cout << "All signed intersections and the three grade estimates checked." << endl;
}
