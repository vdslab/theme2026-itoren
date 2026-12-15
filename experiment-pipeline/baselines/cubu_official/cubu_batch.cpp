// 公式 CUBu（https://github.com/AlexTelea/CUBu, 6b7a073）を GUI なしで一括実行する起動部分。
// 公式の main.cpp の手順をそのままなぞる（reports/17）:
//   readTrails → CPUBundling(fboSize) → normalize(fboSize, 0.1) → bundleGPU()
//   → postprocess（interpolate: relaxation, dir_separation, max_displacement）→ saveTrails(bundled)
// 束ねる計算（cpubundling.cpp, gpubundling.cu など）には手を加えない。
// 値を指定しない引数は、公式の GUI の既定値（main.cpp の static 変数、CPUBundling の ctor）のまま。
#include "include/cpubundling.h"
#include "include/gdrawing.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>

int main(int argc, char** argv)
{
    const char* in = 0;
    const char* out = 0;
    int   fboSize = 512;            // main.cpp の既定値（-i で変える）
    float h = -1, eps = -1, lambda = -1, spl = -1, smooth_kernel = -1, jitter = -1;
    int   niter = -1, liter = -1;
    float relaxation = 0;           // main.cpp: relaxation = 0
    float dir_separation = 0;       // main.cpp: dir_separation = 0
    float max_displacement = 0.2f;  // main.cpp: max_displacement = 0.2
    int   displ_rel_edgelength = 1; // main.cpp: displ_rel_edgelength = 1
    int   density_estimation = 1;   // main.cpp: density_estimation = 1 (fast)

    for (int a = 1; a < argc; ++a) {
        std::string o = argv[a];
        auto nxt = [&]() { return argv[++a]; };
        if      (o == "-f") in = nxt();
        else if (o == "-o") out = nxt();
        else if (o == "-i") fboSize = atoi(nxt());
        else if (o == "-h") h = atof(nxt());
        else if (o == "-niter") niter = atoi(nxt());
        else if (o == "-eps") eps = atof(nxt());
        else if (o == "-lambda") lambda = atof(nxt());
        else if (o == "-liter") liter = atoi(nxt());
        else if (o == "-spl") spl = atof(nxt());
        else if (o == "-smooth_kernel") smooth_kernel = atof(nxt());
        else if (o == "-jitter") jitter = atof(nxt());
        else if (o == "-max_displacement") max_displacement = atof(nxt());
        else if (o == "-relaxation") relaxation = atof(nxt());
        else { std::cerr << "unknown option " << o << std::endl; return 2; }
    }
    if (!in || !out) { std::cerr << "usage: cubu_batch -f in.trl -o out.trl [-i 512 -h 32 -niter 15 ...]" << std::endl; return 2; }

    GraphDrawing* orig  = new GraphDrawing();
    GraphDrawing* bund  = new GraphDrawing();
    GraphDrawing* final_ = new GraphDrawing();
    if (!orig->readTrails(in, false, 0)) { std::cerr << "cannot read " << in << std::endl; return 1; }

    CPUBundling* b = new CPUBundling(fboSize);
    b->block_endpoints = true;      // main.cpp: block_endpoints = 1
    b->polyline_style = false;      // main.cpp: polyline_style = 0
    b->tangent = false;             // main.cpp: tangent = false
    b->density_estimation = (CPUBundling::DENSITY_ESTIM)density_estimation;
    if (h > 0) b->h = h;
    if (niter >= 0) b->niter = niter;
    if (eps > 0) b->eps = eps;
    if (lambda >= 0) b->lambda = lambda;
    if (liter >= 0) b->liter = liter;
    if (spl > 0) b->spl = spl;
    if (smooth_kernel >= 0) b->smooth_kernel = smooth_kernel;
    if (jitter >= 0) b->jitter = jitter;
    b->initEdgeProfile(CPUBundling::PROFILE_UNIFORM);   // main.cpp: bundle_shape = 0 (FDEB)。block_endpoints を反映させる

    orig->normalize(Point2d(fboSize, fboSize), 0.1);    // main.cpp と同じ
    *bund = *orig;
    b->setInput(bund);
    b->bundleGPU();                                     // main.cpp: gpu_bundling = 1

    *final_ = *bund;                                    // main.cpp の postprocess()
    final_->interpolate(*orig, relaxation, dir_separation, max_displacement, !displ_rel_edgelength);
    final_->saveTrails(out, true);
    std::cout << "params: fbo=" << fboSize << " h=" << b->h << " niter=" << b->niter << " eps=" << b->eps
              << " lambda=" << b->lambda << " liter=" << b->liter << " spl=" << b->spl
              << " smooth_kernel=" << b->smooth_kernel << " jitter=" << b->jitter
              << " max_displacement=" << max_displacement << " relaxation=" << relaxation << std::endl;
    return 0;
}
