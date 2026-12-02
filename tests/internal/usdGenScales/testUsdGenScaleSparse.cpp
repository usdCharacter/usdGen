// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
//
// testUsdGenScaleSparse (step 14.3): a sparse sweep on the one-level scales
// primitive. Scatter -> ScaleGrow -> ScaleJitter is cooked in full, then one
// chunk is dirtied through the graph's dirty routing (DirtyChunks, which
// reaches the descendants) and re-run: the dirty chunk is the only one
// evaluated and every other chunk keeps its values. PrepareNodeForEval sizes
// a plane by its own level and arity: a ScaleSet's level-1 Position and
// Width x3 planes, and under the one-level partition the RootSet's items
// (Scatter's planes are copied from its capture, not re-written), were
// zero-filled before.
#include "utils/pxrInterop.h"
#include "usdGen/compile/compiler.h"
#include "usdGen/compile/graph.h"
#include "usdGen/exec/scheduler.h"
#include "usdGen/api/types.h"
#include "usdGenScales/types/scaleSet.h"
#include "usdGenUsd/lower.h"

#include "pxr/base/tf/token.h"
#include "pxr/base/vt/value.h"
#include "pxr/usd/sdf/path.h"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

PXR_NAMESPACE_USING_DIRECTIVE
using namespace usdGen;

namespace {

int g_failures = 0;
void Check(bool ok, std::string const &what)
{
    if (ok) return;
    ++g_failures;
    std::printf("FAIL: %s\n", what.c_str());
}

UsdGenParamValue Param(char const *name, VtValue const &value)
{
    return UsdGenParamValue{TfToken(name), value, false};
}

/// A flat Y-up grid in XZ, size x size, faces x faces quads.
UsdGenSurfaceDesc Plane(int faces, float size)
{
    UsdGenSurfaceDesc s;
    s.path = SdfPath("/g/skin");
    s.id = 0;
    float const h = size / float(faces);
    for (int j = 0; j <= faces; ++j)
        for (int i = 0; i <= faces; ++i) {
            s.restPoints.push_back(usdGen::UsdGenVec3f(h * float(i), 0.0f, h * float(j)));
            s.uv.push_back(usdGen::UsdGenVec2f(float(i) / float(faces), float(j) / float(faces)));
        }
    auto at = [&](int i, int j) { return j * (faces + 1) + i; };
    for (int j = 0; j < faces; ++j)
        for (int i = 0; i < faces; ++i) {
            s.faceVertexCounts.push_back(4);
            for (int v : {at(i, j), at(i, j + 1), at(i + 1, j + 1), at(i + 1, j)})
                s.faceVertexIndices.push_back(v);
        }
    s.points = s.restPoints;
    s.surfaceGeneration = 1;
    return s;
}

UsdGenGraphDesc Desc()
{
    UsdGenGraphDesc d;
    d.description = SdfPath("/g");
    d.defaultWidth = 0.01f;
    d.tileTarget = 4;
    d.time = 0.0;
    d.executionBackend = kUsdGenBackendCpu;
    d.surfaces.push_back(Plane(8, 4.0f));

    UsdGenNodeDesc scatter;
    scatter.path = SdfPath("/g/scatter");
    scatter.type = TfToken("UsdGenScatter");
    scatter.enabled = true;
    scatter.seed = 42;
    scatter.surfaces = {SdfPath("/g/skin")};
    scatter.params = {Param("density", VtValue(150.0f))};
    d.nodes.push_back(scatter);

    UsdGenNodeDesc grow;
    grow.path = SdfPath("/g/grow");
    grow.type = TfToken("UsdGenScaleGrow");
    grow.enabled = true;
    grow.seed = 43;
    grow.inputs = {scatter.path};
    grow.params = {Param("size", VtValue(0.03f)), Param("sizeRandom", VtValue(0.4f)),
                   Param("tilt", VtValue(25.0f)), Param("prototypeCount", VtValue(3))};
    d.nodes.push_back(grow);

    UsdGenNodeDesc jitter;
    jitter.path = SdfPath("/g/jitter");
    jitter.type = TfToken("UsdGenScaleJitter");
    jitter.enabled = true;
    jitter.seed = 44;
    jitter.inputs = {grow.path};
    jitter.params = {Param("rotateJitter", VtValue(30.0f)), Param("sizeJitter", VtValue(0.3f))};
    d.nodes.push_back(jitter);
    d.terminal = jitter.path;
    return d;
}

/// The written planes (Position, Width) and the carried ones of one node.
struct Columns {
    std::vector<float> px, py, pz, size, orient;
    std::vector<uint64_t> ids;
};

template <class T>
std::vector<T> Copy(UsdGenElementSet const &set, UsdGenSlot slot)
{
    UsdGenSpan<const T> const s = set.Column<T>(slot);
    return std::vector<T>(s.data(), s.data() + s.size());
}

Columns Read(UsdGenGraph const &graph, UsdGenNodeId id)
{
    UsdGenElementSet const &set = graph.NodeOutput(id);
    Columns c;
    c.px = Copy<float>(set, kScalePx);
    c.py = Copy<float>(set, kScalePy);
    c.pz = Copy<float>(set, kScalePz);
    c.size = Copy<float>(set, kScaleSize);
    c.orient = Copy<float>(set, kScaleOrient);
    c.ids = Copy<uint64_t>(set, kScaleId);
    return c;
}

/// Elements of [first, first + count) whose written planes differ.
uint32_t Differ(Columns const &a, Columns const &b, uint32_t first, uint32_t count)
{
    uint32_t bad = 0;
    for (uint32_t e = first; e < first + count; ++e) {
        bool same = e < a.px.size() && e < b.px.size() && a.px[e] == b.px[e] && a.py[e] == b.py[e] &&
                    a.pz[e] == b.pz[e];
        for (uint32_t k = 0; same && k < 3; ++k)
            same = size_t(e) * 3 + k < b.size.size() && a.size[size_t(e) * 3 + k] == b.size[size_t(e) * 3 + k];
        bad += !same;
    }
    return bad;
}

uint64_t Evaluated(UsdGenRunResult const &res, UsdGenNodeId id)
{
    for (UsdGenNodeRunStats const &s : res.nodeStats)
        if (s.id == id) return s.chunksEvaluated;
    return 0;
}

bool Ran(UsdGenRunResult const &res, char const *what)
{
    if (!res.diagnostics.HasErrors()) return true;
    std::string all;
    for (auto const &e : res.diagnostics.errors) all += " " + e;
    Check(false, std::string(what) + ": diagnostics:" + all);
    return false;
}

}  // namespace

int main()
{
    UsdGenGraphDesc const desc = Desc();
    UsdGenCompiler compiler;
    UsdGenGraph graph;
    UsdGenCompileResult const r = usdGenUsd::Compile(compiler, desc, &graph);
    if (!r.ok) {
        std::printf("FAIL: compile:");
        for (auto const &e : r.errors) std::printf(" %s", e.c_str());
        std::printf("\n");
        return 1;
    }
    UsdGenNodeId const grow = usdGenUsd::NodeIdForPath(graph, SdfPath("/g/grow"));
    UsdGenNodeId const jitter = usdGenUsd::NodeIdForPath(graph, SdfPath("/g/jitter"));

    UsdGenScheduler scheduler(4);
    UsdGenEvalContext ctx;
    ctx.desc = &graph.Spec();
    ctx.time = desc.time;
    if (!Ran(scheduler.Run(graph, ctx, 1), "full run")) return 1;
    // The first run repartitions to the ScaleSet's chunks, which dirties
    // every chunk again; a second run settles them (and must keep the
    // roots: Scatter's planes are pre-copied from its capture).
    if (!Ran(scheduler.Run(graph, ctx, 2), "settling run")) return 1;
    {
        UsdGenRunResult const clean = scheduler.Run(graph, ctx, 3);
        if (!Ran(clean, "clean run")) return 1;
        Check(Evaluated(clean, grow) == 0 && Evaluated(clean, jitter) == 0, "clean run: no chunk evaluated");
    }

    Columns const growFull = Read(graph, grow), jitterFull = Read(graph, jitter);
    UsdGenSpan<const UsdGenChunkRange> const chunks = graph.Chunks(jitter);
    uint32_t const n = graph.NodeOutput(jitter).Count(1);
    std::printf("%u scales in %zu chunks\n", n, chunks.size());
    Check(chunks.size() >= 3, "at least three chunks (" + std::to_string(chunks.size()) + ")");
    Check(graph.Chunks(grow).size() == chunks.size(), "grow and jitter share the partition");
    Check(growFull.px.size() == n && jitterFull.size.size() == size_t(n) * 3, "full run: full columns");
    if (chunks.size() < 3 || g_failures) return 1;
    uint32_t nonzero = 0;
    for (float s : jitterFull.size) nonzero += s != 0.0f;
    Check(nonzero == jitterFull.size.size(), "full run: every size is non-zero");
    uint32_t placed = 0;
    for (float x : growFull.px) placed += x != 0.0f;
    Check(placed > n / 2, "settled: the scales sit on the roots (" + std::to_string(placed) + " non-zero x)");

    UsdGenChunkId const mid = UsdGenChunkId(chunks.size() / 2);
    // A grow chunk moves grow's values, so jitter re-captures (its turns are
    // keyed on the input's value version) and sweeps every chunk.
    struct Case { char const *name; UsdGenNodeId node; uint64_t growEvaluated, jitterEvaluated; };
    Case const cases[2] = {{"grow chunk", grow, 1, chunks.size()}, {"jitter chunk", jitter, 0, 1}};
    uint64_t run = 4;
    for (Case const &c : cases) {
        graph.DirtyChunks(c.node, UsdGenSpan<const UsdGenChunkId>(&mid, 1));
        UsdGenRunResult const res = scheduler.Run(graph, ctx, run++);
        if (!Ran(res, c.name)) continue;
        Check(Evaluated(res, grow) == c.growEvaluated,
              std::string(c.name) + ": grow evaluated " + std::to_string(Evaluated(res, grow)) + " chunk(s)");
        Check(Evaluated(res, jitter) == c.jitterEvaluated,
              std::string(c.name) + ": jitter evaluated " + std::to_string(Evaluated(res, jitter)) + " chunk(s)");
        Columns const growNow = Read(graph, grow), jitterNow = Read(graph, jitter);
        Check(growNow.ids == growFull.ids && jitterNow.ids == jitterFull.ids &&
                  jitterNow.orient == jitterFull.orient,
              std::string(c.name) + ": ids and orientations stay");
        for (size_t k = 0; k < chunks.size(); ++k) {
            uint32_t const first = chunks[k].first[0], count = chunks[k].count[0];
            uint32_t const g = Differ(growFull, growNow, first, count);
            uint32_t const j = Differ(jitterFull, jitterNow, first, count);
            Check(g == 0 && j == 0, std::string(c.name) + ": chunk " + std::to_string(k) +
                                        (k == mid ? " (dirty)" : " (clean)") + " keeps its values (" +
                                        std::to_string(g) + " grow, " + std::to_string(j) +
                                        " jitter elements differ)");
        }
    }

    if (g_failures) {
        std::printf("testUsdGenScaleSparse: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("testUsdGenScaleSparse: OK\n");
    return 0;
}
