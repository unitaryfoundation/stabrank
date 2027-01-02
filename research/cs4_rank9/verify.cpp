// Exact checks on measured subspaces. All catalogs are computed in memory.
#include "incidence.hpp"
#include "local.hpp"
#ifdef NDEBUG
#error Enable assertions for this computation.
#endif
int main(int argc, char **argv) {
    assert(argc == 2);
    string mode = argv[1];
    if (mode == "census") {
        census_run();
        return 0;
    }
    assert(mode == "finish");
    slices::Panels P;
    lifts::catalogs(P.L);
    lifts::all_planes(P);
    P.c.reset();
    local::incidence();
    lifts::thin_quartets(P.L);
    cout << "All second measurements excluded." << endl;
}
