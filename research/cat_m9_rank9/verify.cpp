// Two passes, separated by the orbit calculation.
#include "incidence.hpp"
#include "sectors.hpp"

#ifdef NDEBUG
#error Assertions are required.
#endif
int main(int argc, char **argv) {
    assert(argc == 2);
    string mode = argv[1];
    if (mode == "census") {
        census_run();
        return 0;
    }
    assert(mode == "finish");
    {
        slices::Panels P;
        geom9::catalogs(P.L);
        geom9::all_planes(P);
        P.c.reset();
        local::Lift3{}.all();
        local::incidence();
        for (int n : {4, 5}) {
            local::triple_facts(n);
        }
        geom9::thin_quartets(P.L);
    }
    sector::run();
    cout << "All signed second measurements excluded." << endl;
}
