// Recompute all finite statements used in the proof.
#include "five.hpp"
#include "local.hpp"
#include "matching.hpp"

int main() {
    using namespace face;
    auto threes = triples();
    color_test(threes);
    opposite_scales(threes);

    Parities parities;
    five::exclude(parities);

    Census census;
    for (int w : {4, 6})
        for (int b : {0, 1})
            bell::exclude(parities, w, b);
    local::check(census);
    std::cout << "All exclusions completed." << std::endl;
}
