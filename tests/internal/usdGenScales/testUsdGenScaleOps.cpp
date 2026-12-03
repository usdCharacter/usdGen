// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
//
// testUsdGenScaleOps (step 14.1): the scales primitive through a Session.
// A test generator emits a hand-built 64-root RootSet; ScaleGrow turns it
// into a ScaleSet and ScaleJitter styles it; a test publisher copies the
// terminal's columns. Checks: the documented formulas (frame, tilt, size,
// prototype, jitter), golden numbers for the 64-root case, seed stability
// (same seed: identical bits; values follow the id, not the order), value
// edits, typed ports, and the partition and group hooks.

#include "usdGen/api/engine.h"
#include "usdGen/api/graphSpec.h"
#include "usdGen/api/publishDesc.h"
#include "usdGen/api/session.h"
#include "usdGen/api/writeSet.h"
#include "usdGen/api/ext/op.h"
#include "usdGen/api/ext/opRegistry.h"
#include "usdGen/api/ext/publisher.h"
#include "usdGen/api/ext/registrar.h"
#include "usdGen/api/ext/tokenScope.h"
#include "usdGen/api/ext/typeRegistry.h"
#include "usdGenMath/hash.h"
#include "usdGenScales/types/scaleSet.h"
#include "usdGenSurface/types/rootSet.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

using namespace usdGen;

namespace {

int g_failures = 0;
void Check(bool ok, std::string const &what)
{
    if (ok) return;
    ++g_failures;
    std::printf("FAIL: %s\n", what.c_str());
}

std::string Joined(std::vector<std::string> const &messages)
{
    std::string all;
    for (std::string const &m : messages) all += (all.empty() ? "" : " | ") + m;
    return all;
}

bool Near(double a, double b, double tol) { return std::fabs(a - b) <= tol * std::max(1.0, std::fabs(b)); }

// Pinned in usdGenScales/ops/scaleMath.h; repeated here so a salt change fails.
constexpr uint32_t kSaltSize = 0x5363537Au;        // "ScSz"
constexpr uint32_t kSaltProto = 0x53635072u;       // "ScPr"
constexpr uint32_t kSaltJitterTurn = 0x53634A52u;  // "ScJR"
constexpr uint32_t kSaltJitterSize = 0x53634A53u;  // "ScJS"

constexpr uint32_t kRoots = 64;

// ---- the hand-built roots --------------------------------------------------------

struct Root {
    float p[3], t[3], n[3], b[3], uv[2];
    uint64_t id;
    int face;
};

Root RootAt(uint32_t r)
{
    Root x;
    x.p[0] = float(r % 8) * 0.25f;
    x.p[1] = 0.125f * float((r / 8) % 3);
    x.p[2] = float(r / 8) * 0.25f;
    x.n[0] = float(int(r % 3) - 1);
    x.n[1] = 2.0f;
    x.n[2] = float(int(r % 5) - 2);
    x.t[0] = 1.0f;
    x.t[1] = 0.0f;
    x.t[2] = float(r % 7) * 0.1f - 0.3f;
    x.b[0] = 0.0f;
    x.b[1] = 0.0f;
    x.b[2] = 1.0f;
    x.uv[0] = float(r % 8) / 8.0f;
    x.uv[1] = float(r / 8) / 8.0f;
    x.id = 0x1000u + uint64_t(r) * 7919u;
    x.face = int(r / 4);
    return x;
}

class RootsCapture final : public UsdGenCapture
{
public:
    UsdGenRef<const UsdGenElementSet> set;
    UsdGenRef<const UsdGenElementSet> Output() const override { return set; }
};

UsdGenParamDecl const kRootParams[] = {
    {"reverse", UsdGenParamClass::Capture},
};

/// Generator: the 64 roots, in reverse order when 'reverse' is set.
class RootsOp final : public UsdGenOp
{
public:
    explicit RootsOp(UsdGenOpRecord const &record) noexcept : UsdGenOp(record) {}
    bool Bind(UsdGenParamView const &, UsdGenDiagnostics *) override { return true; }
    UsdGenEpoch CaptureDigest(UsdGenCaptureContext const &ctx) const override
    {
        return {uint64_t(ctx.params && ctx.params->GetBool(0, false)) + 17u, 23u};
    }
    std::unique_ptr<UsdGenCapture> CreateCapture() const override { return std::make_unique<RootsCapture>(); }
    bool Capture(UsdGenCaptureContext const &ctx, UsdGenOpInputs const &, UsdGenCapture *out,
                 UsdGenDiagnostics *) override
    {
        bool const reverse = ctx.params && ctx.params->GetBool(0, false);
        UsdGenRef<const UsdGenChannelTable> const table = UsdGenChannelTable::Make(UsdGenRootSetLayout(), {});
        uint32_t const counts[1] = {kRoots};
        UsdGenWriteSet w = UsdGenWriteSet::Fresh(table, UsdGenSpan<const uint32_t>(counts, 1));
        UsdGenSlot slots[kUsdGenRootStaticSlots];
        for (uint32_t s = 0; s < kUsdGenRootStaticSlots; ++s) slots[s] = UsdGenSlot(s);
        w.Plan(UsdGenSpan<const UsdGenSlot>(slots, kUsdGenRootStaticSlots));
        UsdGenSpan<float> const px = w.Write<float>(kUsdGenRootPx), py = w.Write<float>(kUsdGenRootPy),
                                pz = w.Write<float>(kUsdGenRootPz), uv = w.Write<float>(kUsdGenRootUV),
                                t = w.Write<float>(kUsdGenRootT), n = w.Write<float>(kUsdGenRootN),
                                b = w.Write<float>(kUsdGenRootB);
        UsdGenSpan<uint64_t> const id = w.Write<uint64_t>(kUsdGenRootId);
        UsdGenSpan<int32_t> const face = w.Write<int32_t>(kUsdGenRootPrim);
        if (px.size() != kRoots || uv.size() != kRoots * 2 || t.size() != kRoots * 3 || id.size() != kRoots)
            return false;
        for (uint32_t i = 0; i < kRoots; ++i) {
            Root const x = RootAt(reverse ? kRoots - 1 - i : i);
            px[i] = x.p[0];
            py[i] = x.p[1];
            pz[i] = x.p[2];
            for (int k = 0; k < 3; ++k) {
                t[i * 3 + k] = x.t[k];
                n[i * 3 + k] = x.n[k];
                b[i * 3 + k] = x.b[k];
            }
            uv[i * 2] = x.uv[0];
            uv[i * 2 + 1] = x.uv[1];
            id[i] = x.id;
            face[i] = x.face;
        }
        static_cast<RootsCapture *>(out)->set = std::move(w).Seal();
        return true;
    }
    void Evaluate(UsdGenEvalContext const &, UsdGenCapture const &, UsdGenChunkView const &) const override {}
};

std::unique_ptr<UsdGenOp> CreateRoots(UsdGenOpRecord const &record, void *)
{
    return std::make_unique<RootsOp>(record);
}

// ---- the test publisher -----------------------------------------------------------

UsdGenTypeId g_scaleType = UsdGenTypeId::Invalid;

struct ScaleData {
    bool ownLayout = false;
    uint32_t elements = 0;
    size_t chunks = 0;
    std::vector<float> px, py, pz, orient, size, uv;
    std::vector<uint64_t> ids;
    std::vector<int32_t> proto, face;
};

class ScalePublication final : public UsdGenPublication
{
public:
    explicit ScalePublication(UsdGenTypeId t) : UsdGenPublication(t) {}
    ScaleData d;
};

template <class T>
std::vector<T> Copy(UsdGenElementSet const &set, UsdGenSlot slot)
{
    UsdGenSpan<const T> const s = set.Column<T>(slot);
    return std::vector<T>(s.data(), s.data() + s.size());
}

UsdGenRef<const UsdGenPublication> BuildScales(UsdGenPublishContext const &ctx)
{
    UsdGenRef<ScalePublication> const pub(new ScalePublication(g_scaleType));
    pub->groups = uint32_t(ctx.groups.size());
    ScaleData *const out = &pub->d;
    UsdGenElementSet const &set = *ctx.terminal;
    out->ownLayout = &set.Channels().Layout() == &UsdGenScaleSetLayout();
    out->elements = set.Count(1);
    out->chunks = ctx.chunks.size();
    out->px = Copy<float>(set, kScalePx);
    out->py = Copy<float>(set, kScalePy);
    out->pz = Copy<float>(set, kScalePz);
    out->ids = Copy<uint64_t>(set, kScaleId);
    out->orient = Copy<float>(set, kScaleOrient);
    out->size = Copy<float>(set, kScaleSize);
    out->proto = Copy<int32_t>(set, kScaleProto);
    out->uv = Copy<float>(set, kScaleUv);
    out->face = Copy<int32_t>(set, kScaleFace);
    return UsdGenRef<const UsdGenPublication>(pub.Get());
}

void RegisterTestPieces(UsdGenRegistrar &r)
{
    UsdGenOpDef roots;
    roots.name = "UsdGenTestScaleRoots";
    roots.displayName = "ScaleRoots";
    roots.create = &CreateRoots;
    roots.countChanges = UsdGenCountsAtLevel(1);
    roots.geometryInputArity = 0;
    roots.outputType = UsdGenRootSetTypeName();
    roots.traits = kUsdGenOpGenerator;
    roots.params = UsdGenSpan(kRootParams);
    r.RegisterOp(roots);

    UsdGenPublisherDef publisher;
    publisher.primitive = g_scaleType;
    publisher.build = &BuildScales;
    r.RegisterPublisher(publisher);
}

// ---- specs -----------------------------------------------------------------------

struct Params {
    bool reverse = false;
    uint32_t growSeed = 11, jitterSeed = 5;
    float size = 0.02f, sizeRandom = 0.5f, tilt = 30.0f;
    int prototypeCount = 3;
    bool jitter = false;
    float rotateJitter = 20.0f, sizeJitter = 0.25f;
    bool jitterOnRoots = false;   // a ScaleSet-only port fed a RootSet
};

UsdGenParamValue Param(char const *name, UsdGenValue value)
{
    UsdGenParamValue p;
    p.name = UsdGenInternToken(name);
    p.value = std::move(value);
    return p;
}

UsdGenGraphSpec ScaleSpec(Params const &p)
{
    UsdGenCompileTokenScope scope;   // test data, not a cook intern
    UsdGenGraphSpec spec;
    spec.description = UsdGenNodeKeyOfText("/Scales");
    UsdGenOpNode roots;
    roots.key = UsdGenNodeKeyOfText("/Scales/roots");
    roots.type = UsdGenInternToken("UsdGenTestScaleRoots");
    roots.params.push_back(Param("reverse", p.reverse));
    UsdGenOpNode grow;
    grow.key = UsdGenNodeKeyOfText("/Scales/grow");
    grow.type = UsdGenInternToken("UsdGenScaleGrow");
    grow.seed = p.growSeed;
    grow.inputs.push_back(roots.key);
    grow.params.push_back(Param("size", p.size));
    grow.params.push_back(Param("sizeRandom", p.sizeRandom));
    grow.params.push_back(Param("tilt", p.tilt));
    grow.params.push_back(Param("prototypeCount", p.prototypeCount));
    UsdGenOpNode jitter;
    jitter.key = UsdGenNodeKeyOfText("/Scales/jitter");
    jitter.type = UsdGenInternToken("UsdGenScaleJitter");
    jitter.seed = p.jitterSeed;
    jitter.inputs.push_back(p.jitterOnRoots ? roots.key : grow.key);
    jitter.params.push_back(Param("rotateJitter", p.rotateJitter));
    jitter.params.push_back(Param("sizeJitter", p.sizeJitter));
    spec.nodes.push_back(roots);
    if (!p.jitterOnRoots) spec.nodes.push_back(grow);
    if (p.jitter || p.jitterOnRoots) spec.nodes.push_back(jitter);
    spec.terminal = p.jitter || p.jitterOnRoots ? jitter.key : grow.key;
    return spec;
}

/// The published scales (a copy), or null with the reason checked.
std::shared_ptr<ScaleData> Cook(UsdGenSession &session, Params const &p, std::string const &what)
{
    session.SetGraphSpec(ScaleSpec(p));
    UsdGenSession::SnapshotPtr const snapshot = session.CommitSnapshot(0.0, UsdGenCommitReason::SetTime);
    Check(snapshot != nullptr, what + ": a snapshot");
    if (!snapshot) return nullptr;
    Check(snapshot->diagnostics.errors.empty(), what + ": no error: " + Joined(snapshot->diagnostics.errors));
    if (!snapshot->generation || !snapshot->generation->publication ||
        snapshot->generation->publication->type != g_scaleType) {
        Check(false, what + ": the test publisher built a ScaleSet publication");
        return nullptr;
    }
    auto const &pub = static_cast<ScalePublication const &>(*snapshot->generation->publication);
    return std::make_shared<ScaleData>(pub.d);
}

std::shared_ptr<ScaleData> CookFresh(Params const &p, std::string const &what)
{
    UsdGenSession session;
    std::shared_ptr<ScaleData> out = Cook(session, p, what);
    session.Drain();
    return out;
}

// ---- reference math (independent of the library's helpers) -----------------------

struct V { double x, y, z; };
V Rotate(float const q[4], V v)
{
    // v' = v + 2 w (u x v) + 2 u x (u x v), u = (i, j, k)
    double const i = q[0], j = q[1], k = q[2], w = q[3];
    V const c{j * v.z - k * v.y, k * v.x - i * v.z, i * v.y - j * v.x};
    V const cc{j * c.z - k * c.y, k * c.x - i * c.z, i * c.y - j * c.x};
    return {v.x + 2 * (w * c.x + cc.x), v.y + 2 * (w * c.y + cc.y), v.z + 2 * (w * c.z + cc.z)};
}
double Dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
V Unit(V a)
{
    double const l = std::sqrt(Dot(a, a));
    return {a.x / l, a.y / l, a.z / l};
}

float ExpectedSize(Params const &p, uint64_t id)
{
    float const d = UsdGenDraw01(int(p.growSeed), id, kSaltSize) * 2.0f - 1.0f;
    return p.size * (1.0f + p.sizeRandom * d);
}

int ExpectedProto(Params const &p, uint64_t id)
{
    int const v = int(UsdGenDraw01(int(p.growSeed), id, kSaltProto) * float(p.prototypeCount));
    return std::min(v, p.prototypeCount - 1);
}

/// Grow's output: passthroughs, the frame-and-tilt rule, size and prototype.
void CheckGrow(ScaleData const &s, Params const &p, std::string const &what)
{
    Check(s.ownLayout, what + ": the terminal set has the ScaleSet layout");
    Check(s.elements == kRoots, what + ": 64 scales (got " + std::to_string(s.elements) + ")");
    bool sized = s.px.size() == kRoots && s.py.size() == kRoots && s.pz.size() == kRoots &&
                 s.ids.size() == kRoots && s.orient.size() == kRoots * 4 && s.size.size() == kRoots * 3 &&
                 s.proto.size() == kRoots && s.uv.size() == kRoots * 2 && s.face.size() == kRoots;
    Check(sized, what + ": every channel is published at its arity");
    if (!sized) return;
    bool pass = true, frame = true, unit = true, size = true, proto = true;
    double const cosTilt = std::cos(double(p.tilt) * 3.14159265358979323846 / 180.0);
    for (uint32_t i = 0; i < kRoots; ++i) {
        Root const x = RootAt(p.reverse ? kRoots - 1 - i : i);
        pass = pass && s.px[i] == x.p[0] && s.py[i] == x.p[1] && s.pz[i] == x.p[2] && s.ids[i] == x.id &&
               s.uv[i * 2] == x.uv[0] && s.uv[i * 2 + 1] == x.uv[1] && s.face[i] == x.face;
        float const *q = &s.orient[i * 4];
        double const len = std::sqrt(double(q[0]) * q[0] + double(q[1]) * q[1] + double(q[2]) * q[2] +
                                     double(q[3]) * q[3]);
        unit = unit && Near(len, 1.0, 1e-6) && q[3] >= 0.0f;
        // Local x is the tangent made orthogonal to the normal; local y is the
        // normal turned by the tilt about that tangent.
        V const n = Unit({x.n[0], x.n[1], x.n[2]});
        V const t0{x.t[0], x.t[1], x.t[2]};
        double const tn = Dot(t0, n);
        V const t = Unit({t0.x - n.x * tn, t0.y - n.y * tn, t0.z - n.z * tn});
        V const ax = Rotate(q, {1, 0, 0}), ay = Rotate(q, {0, 1, 0});
        frame = frame && Near(Dot(ax, t), 1.0, 1e-5) && Near(Dot(ay, n), cosTilt, 1e-5) &&
                std::fabs(Dot(ay, t)) < 1e-5;
        float const want = ExpectedSize(p, x.id);
        size = size && Near(s.size[i * 3], want, 1e-6) && s.size[i * 3 + 1] == s.size[i * 3] &&
               s.size[i * 3 + 2] == s.size[i * 3];
        proto = proto && s.proto[i] == ExpectedProto(p, x.id) && s.proto[i] >= 0 && s.proto[i] < p.prototypeCount;
    }
    Check(pass, what + ": positions, ids, uv and faces pass through from the roots");
    Check(unit, what + ": orientations are unit quaternions with a non-negative real part");
    Check(frame, what + ": orientation = root frame (tangent, normal) turned by the tilt about the tangent");
    Check(size, what + ": size = size * (1 + sizeRandom * draw(seed, id))");
    Check(proto, what + ": prototype = floor(draw(seed, id) * prototypeCount)");
}

std::map<uint64_t, size_t> IndexById(ScaleData const &s)
{
    std::map<uint64_t, size_t> m;
    for (size_t i = 0; i < s.ids.size(); ++i) m[s.ids[i]] = i;
    return m;
}

/// Same scale, same bits, matched by id.
bool SameById(ScaleData const &a, ScaleData const &b)
{
    if (a.ids.size() != b.ids.size() || a.ids.size() != kRoots) return false;
    std::map<uint64_t, size_t> const ib = IndexById(b);
    for (size_t i = 0; i < a.ids.size(); ++i) {
        auto const it = ib.find(a.ids[i]);
        if (it == ib.end()) return false;
        size_t const j = it->second;
        if (a.px[i] != b.px[j] || a.proto[i] != b.proto[j] ||
            std::memcmp(&a.orient[i * 4], &b.orient[j * 4], 16) != 0 ||
            std::memcmp(&a.size[i * 3], &b.size[j * 3], 12) != 0)
            return false;
    }
    return true;
}

// ---- golden numbers (64 roots, Params defaults) ----------------------------------

struct Golden {
    double sizeSum;
    int protoCount[3];
    float size0, size63;
    float orient0[4], orient63[4];
};

Golden Measure(ScaleData const &s)
{
    Golden g{};
    for (uint32_t i = 0; i < kRoots; ++i) {
        g.sizeSum += s.size[i * 3];
        if (s.proto[i] >= 0 && s.proto[i] < 3) ++g.protoCount[s.proto[i]];
    }
    g.size0 = s.size[0];
    g.size63 = s.size[63 * 3];
    for (int k = 0; k < 4; ++k) {
        g.orient0[k] = s.orient[k];
        g.orient63[k] = s.orient[63 * 4 + k];
    }
    return g;
}

void Print(char const *name, Golden const &g)
{
    std::printf("%s: sizeSum %.9g protos %d %d %d size0 %.9g size63 %.9g\n", name, g.sizeSum, g.protoCount[0],
                g.protoCount[1], g.protoCount[2], g.size0, g.size63);
    std::printf("%s: orient0 %.9g %.9g %.9g %.9g orient63 %.9g %.9g %.9g %.9g\n", name, g.orient0[0], g.orient0[1],
                g.orient0[2], g.orient0[3], g.orient63[0], g.orient63[1], g.orient63[2], g.orient63[3]);
}

void CheckGolden(Golden const &g, Golden const &want, std::string const &what)
{
    bool ok = Near(g.sizeSum, want.sizeSum, 1e-5) && Near(g.size0, want.size0, 1e-5) &&
              Near(g.size63, want.size63, 1e-5);
    for (int k = 0; k < 3; ++k) ok = ok && g.protoCount[k] == want.protoCount[k];
    for (int k = 0; k < 4; ++k)
        ok = ok && std::fabs(g.orient0[k] - want.orient0[k]) < 1e-5f && std::fabs(g.orient63[k] - want.orient63[k]) < 1e-5f;
    Check(ok, what + ": golden numbers");
}

// Measured on Windows/MSVC at 14.1; compared with tolerances (libm sin/cos may differ elsewhere).
Golden const kGrowGolden{1.25070679, {16, 20, 28}, 0.0246399995f, 0.0183759928f,
                         {-0.145227432f, 0.182917684f, 0.0716575235f, 0.969698668f},
                         {0.430327654f, 0.153747499f, 0.201812059f, 0.866286159f}};
Golden const kJitterGolden{1.25094115, {16, 20, 28}, 0.0237280913f, 0.0166302528f,
                           {-0.140332907f, 0.120352261f, 0.0808237493f, 0.979433298f},
                           {0.444690347f, 0.0860618427f, 0.167810991f, 0.875604689f}};

}  // namespace

int main()
{
    UsdGenEngineDesc desc;
    desc.manifest = USDGEN_TEST_MANIFEST;
    UsdGenStatus const created = UsdGenEngine::Create(desc);
    Check(created.ok(), "the engine initializes: " + std::string(created.message()));
    UsdGenTypeRegistry const &types = UsdGenTypeRegistry::Get();
    g_scaleType = UsdGenScaleSetType();
    Check(g_scaleType != UsdGenTypeId::Invalid, "usdGenScales registered UsdGenScaleSet from the manifest");
    Check(g_scaleType != types.DefaultPrimitive(), "the ScaleSet is not the default primitive");
    Check(UsdGenOpRegistry::Get().Find(UsdGenInternToken("UsdGenScaleGrow")) != UsdGenOpId::Invalid &&
              UsdGenOpRegistry::Get().Find(UsdGenInternToken("UsdGenScaleJitter")) != UsdGenOpId::Invalid,
          "ScaleGrow and ScaleJitter are registered");
    if (g_scaleType != UsdGenTypeId::Invalid) {
        UsdGenTypeDef const &def = types.Def(g_scaleType);
        Check(def.publish && def.publish->kind == UsdGenPublishKind::Instances,
              "the ScaleSet publishes as instances");
        Check(def.layout == &UsdGenScaleSetLayout() && def.layout->levels == 1 &&
                  def.layout->channels.size() == kScaleSlotCount,
              "the ScaleSet layout: one level, nine static channels");
    }
    Check(UsdGenRegisterStatic(&RegisterTestPieces), "the test roots op and publisher register");

    // Partition and group hooks: ComputeNumChunks / ComputeNumTiles arithmetic.
    {
        UsdGenPartitionParams pp;
        pp.chunkSize = 128;
        pp.groupTarget = 4;
        UsdGenChunkRange chunks[16];
        uint32_t const nc = UsdGenScaleSetPartition(1000, UsdGenElementSetView{}, pp, UsdGenSpan<UsdGenChunkRange>(chunks, 16));
        bool ok = nc == 8;
        for (uint32_t c = 0; ok && c < nc; ++c)
            ok = chunks[c].first[0] == c * 128 && chunks[c].count[0] == std::min(128u, 1000 - c * 128) &&
                 chunks[c].live == chunks[c].count[0];
        Check(ok, "partition: 1000 scales in 8 chunks of 128");
        UsdGenChunkGroup groups[16];
        uint32_t const ng = UsdGenScaleSetGroups(nc, pp, UsdGenSpan<UsdGenChunkGroup>(groups, 16));
        bool covered = ng >= 1 && ng <= nc && groups[0].firstChunk == 0;
        for (uint32_t g = 0; covered && g < ng; ++g) {
            covered = groups[g].id == g && groups[g].chunkCount >= 1 &&
                      (g + 1 == ng ? groups[g].firstChunk + groups[g].chunkCount == nc
                                   : groups[g].firstChunk + groups[g].chunkCount == groups[g + 1].firstChunk);
            for (uint32_t c = groups[g].firstChunk; covered && c < groups[g].firstChunk + groups[g].chunkCount; ++c)
                covered = chunks[c].group == g;
        }
        Check(covered, "groups: contiguous, every chunk in the group its range names (" + std::to_string(ng) + ")");
        Check(UsdGenScaleSetPartition(0, UsdGenElementSetView{}, pp, UsdGenSpan<UsdGenChunkRange>(chunks, 16)) == 0,
              "partition: no scales, no chunks");
    }

    Params const base;
    // Grow alone.
    std::shared_ptr<ScaleData> const grow = CookFresh(base, "grow");
    if (grow) {
        CheckGrow(*grow, base, "grow");
        Golden const g = Measure(*grow);
        Print("grow", g);
        CheckGolden(g, kGrowGolden, "grow");
    }

    // Seed stability: the same spec cooks to the same bits; the order of the
    // roots does not matter (draws follow the id); another seed moves sizes
    // and prototypes but not positions, ids or orientations.
    {
        std::shared_ptr<ScaleData> const again = CookFresh(base, "grow again");
        Check(grow && again && SameById(*grow, *again) && grow->ids == again->ids,
              "seed stability: a second cook is bit-identical");
        Params reversed = base;
        reversed.reverse = true;
        std::shared_ptr<ScaleData> const rev = CookFresh(reversed, "grow reversed");
        if (rev) CheckGrow(*rev, reversed, "grow reversed");
        Check(grow && rev && SameById(*grow, *rev), "seed stability: values follow the root id, not its index");
        Params reseeded = base;
        reseeded.growSeed = 12;
        std::shared_ptr<ScaleData> const other = CookFresh(reseeded, "grow reseeded");
        if (other) CheckGrow(*other, reseeded, "grow reseeded");
        if (grow && other) {
            int sizeMoved = 0, protoMoved = 0;
            bool fixed = grow->ids == other->ids && grow->px == other->px && grow->orient == other->orient;
            for (uint32_t i = 0; i < kRoots; ++i) {
                sizeMoved += grow->size[i * 3] != other->size[i * 3];
                protoMoved += grow->proto[i] != other->proto[i];
            }
            Check(fixed, "reseed: positions, ids and orientations stay");
            Check(sizeMoved > 56 && protoMoved > 16,
                  "reseed: sizes and prototypes are redrawn (" + std::to_string(sizeMoved) + " sizes, " +
                      std::to_string(protoMoved) + " prototypes moved)");
        }
    }

    // Value edits through one session: size doubles exactly; jitter stacks on grow.
    {
        UsdGenSession session;
        Params p = base;
        std::shared_ptr<ScaleData> const first = Cook(session, p, "session grow");
        p.size = 0.04f;
        std::shared_ptr<ScaleData> const doubled = Cook(session, p, "size edit");
        if (doubled) CheckGrow(*doubled, p, "size edit");
        bool exact = first && doubled && first->size.size() == doubled->size.size();
        for (size_t i = 0; exact && i < first->size.size(); ++i) exact = doubled->size[i] == 2.0f * first->size[i];
        Check(exact, "size edit: every size doubles exactly");

        p = base;
        p.jitter = true;
        std::shared_ptr<ScaleData> const jit = Cook(session, p, "jitter");
        if (grow && jit && jit->size.size() == kRoots * 3 && jit->orient.size() == kRoots * 4) {
            Check(jit->ownLayout && jit->elements == kRoots, "jitter: 64 scales in the ScaleSet layout");
            bool pass = grow->ids == jit->ids && grow->px == jit->px && grow->py == jit->py &&
                        grow->pz == jit->pz && grow->proto == jit->proto && grow->uv == jit->uv &&
                        grow->face == jit->face;
            Check(pass, "jitter: positions, ids, prototypes, uv and faces carry through");
            bool size = true, normal = true, turn = true;
            for (uint32_t i = 0; i < kRoots; ++i) {
                uint64_t const id = jit->ids[i];
                float const f = 1.0f + p.sizeJitter * (UsdGenDraw01(int(p.jitterSeed), id, kSaltJitterSize) * 2.0f - 1.0f);
                for (int k = 0; k < 3; ++k) size = size && Near(jit->size[i * 3 + k], grow->size[i * 3 + k] * f, 1e-6);
                double const angle = double(p.rotateJitter) *
                    (double(UsdGenDraw01(int(p.jitterSeed), id, kSaltJitterTurn)) * 2.0 - 1.0);
                V const gy = Rotate(&grow->orient[i * 4], {0, 1, 0}), jy = Rotate(&jit->orient[i * 4], {0, 1, 0});
                V const gx = Rotate(&grow->orient[i * 4], {1, 0, 0}), jx = Rotate(&jit->orient[i * 4], {1, 0, 0});
                normal = normal && Near(Dot(gy, jy), 1.0, 1e-5);
                turn = turn && Near(Dot(gx, jx), std::cos(angle * 3.14159265358979323846 / 180.0), 1e-5);
            }
            Check(size, "jitter: size *= 1 + sizeJitter * draw(seed, id)");
            Check(normal, "jitter: the turn keeps each scale's normal");
            Check(turn, "jitter: each scale turns rotateJitter * draw(seed, id) about its normal");
            Golden const g = Measure(*jit);
            Print("jitter", g);
            CheckGolden(g, kJitterGolden, "jitter");
        } else {
            Check(false, "jitter: published");
        }
        p.sizeJitter = 0.0f;
        std::shared_ptr<ScaleData> const still = Cook(session, p, "sizeJitter edit");
        Check(grow && still && still->size == grow->size, "sizeJitter edit: 0 leaves grow's sizes exactly");
        Check(jit && still && still->orient == jit->orient, "sizeJitter edit: the turns stay");
        session.Drain();
    }

    // Typed ports: ScaleJitter takes ScaleSets only.
    {
        Params p = base;
        p.jitterOnRoots = true;
        UsdGenSession session;
        session.SetGraphSpec(ScaleSpec(p));
        UsdGenSession::SnapshotPtr const snapshot = session.CommitSnapshot(0.0, UsdGenCommitReason::SetTime);
        Check(snapshot && !snapshot->diagnostics.errors.empty(), "typed ports: RootSet -> ScaleJitter is rejected");
        session.Drain();
    }

    if (g_failures) {
        std::printf("testUsdGenScaleOps: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("testUsdGenScaleOps: OK\n");
    return 0;
}
