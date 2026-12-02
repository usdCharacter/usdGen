// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
//
// testUsdGenNonDefaultTerminal (step 14.0 spike): a primitive the test
// registers statically (one level, its own partition and groups, its own
// publisher) is a graph's terminal type while the default primitive
// (curves) is loaded too. Through a Session: compile, cook, publish,
// recompile on a value edit, topology edits (grow, shrink to zero, a
// disabled generator), the execution cache, and retirement of every
// publication. The engine must need no change for any of it.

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
#include "usdGen/compile/compiler.h"
#include "usdGen/compile/graph.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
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

char const *const kPatchSet = "UsdGenTestPatchSet";

// ---- the primitive: one level, five static channels -----------------------

enum PatchSlot : UsdGenSlot { kPx, kPy, kPz, kId, kProto, kPatchSlotCount };

/// Four elements per chunk and two chunks per group, whatever the engine's
/// chunk size: the primitive, not the default one, decides.
constexpr uint32_t kChunk = 4;
constexpr uint32_t kChunksPerGroup = 2;

struct PatchPrimitive {
    UsdGenChannelDesc statics[kPatchSlotCount];
    UsdGenElementLayout layout;
    UsdGenPublishDesc publish;
    UsdGenTypeId type = UsdGenTypeId::Invalid;
};
PatchPrimitive g_prim;   // filled by RegisterTestPrimitive before the first compile

std::atomic<int> g_livePublications{0};
std::atomic<int> g_builds{0};
std::atomic<int> g_growCaptures{0};

uint32_t PatchPartition(uint32_t elements, UsdGenElementSetView const &, UsdGenPartitionParams const &,
                        UsdGenSpan<UsdGenChunkRange> out)
{
    uint32_t const chunks = (elements + kChunk - 1) / kChunk;
    size_t const n = std::min<size_t>(chunks, out.size());
    for (size_t c = 0; c < n; ++c) {
        UsdGenChunkRange r;
        r.first[0] = uint32_t(c) * kChunk;
        r.count[0] = std::min(kChunk, elements - r.first[0]);
        r.live = r.count[0];
        r.group = uint16_t(c / kChunksPerGroup);
        out[c] = r;
    }
    return chunks;
}

uint32_t PatchGroups(uint32_t chunks, UsdGenPartitionParams const &, UsdGenSpan<UsdGenChunkGroup> out)
{
    uint32_t const groups = (chunks + kChunksPerGroup - 1) / kChunksPerGroup;
    size_t const n = std::min<size_t>(groups, out.size());
    for (size_t g = 0; g < n; ++g) {
        UsdGenChunkGroup group;
        group.id = uint16_t(g);
        group.firstChunk = uint32_t(g) * kChunksPerGroup;
        group.chunkCount = std::min(kChunksPerGroup, chunks - group.firstChunk);
        out[g] = group;
    }
    return groups;
}

// ---- the publisher -----------------------------------------------------------

class PatchPublication final : public UsdGenPublication
{
public:
    explicit PatchPublication(UsdGenTypeId t) : UsdGenPublication(t) { g_livePublications.fetch_add(1); }
    ~PatchPublication() override { g_livePublications.fetch_sub(1); }
    uint32_t elements = 0;
    size_t chunks = 0;
    std::vector<uint32_t> chunkCounts;
    std::vector<float> px, pz;
    std::vector<uint64_t> ids;
    std::vector<int32_t> protos;
    bool ownLayout = false;
    double frame = 0.0;
};

template <class T>
std::vector<T> Copy(UsdGenElementSet const &set, UsdGenSlot slot)
{
    UsdGenSpan<const T> const s = set.Column<T>(slot);
    return std::vector<T>(s.data(), s.data() + s.size());
}

UsdGenRef<const UsdGenPublication> BuildPatches(UsdGenPublishContext const &ctx)
{
    g_builds.fetch_add(1);
    UsdGenRef<PatchPublication> const out(new PatchPublication(g_prim.type));
    UsdGenElementSet const &set = *ctx.terminal;
    out->ownLayout = &set.Channels().Layout() == &g_prim.layout;
    out->elements = set.Count(1);
    out->chunks = ctx.chunks.size();
    for (UsdGenChunkRange const &c : ctx.chunks) out->chunkCounts.push_back(c.count[0]);
    out->groups = uint32_t(ctx.groups.size());
    out->px = Copy<float>(set, kPx);
    out->pz = Copy<float>(set, kPz);
    out->ids = Copy<uint64_t>(set, kId);
    out->protos = Copy<int32_t>(set, kProto);
    out->frame = ctx.frame;
    return UsdGenRef<const UsdGenPublication>(out.Get());
}

size_t PatchBytes(UsdGenPublication const &p)
{
    auto const &patches = static_cast<PatchPublication const &>(p);
    return sizeof(PatchPublication) + patches.px.size() * 8 + patches.ids.size() * 12 + 64;
}

// ---- the ops ---------------------------------------------------------------------

UsdGenParamDecl const kGrowParams[] = {
    {"count", UsdGenParamClass::Topology},
    {"spacing", UsdGenParamClass::Capture},
};
UsdGenParamDecl const kLiftParams[] = {
    {"lift", UsdGenParamClass::Value},
};
char const *g_patchTypes[1] = {nullptr};

class PatchCapture final : public UsdGenCapture
{
public:
    UsdGenRef<const UsdGenElementSet> set;
    UsdGenRef<const UsdGenElementSet> Output() const override { return set; }
};

/// Generator: 'count' patches on a line 'spacing' apart; ids 100 + i, prototype i % 3.
class PatchGrowOp final : public UsdGenOp
{
public:
    explicit PatchGrowOp(UsdGenOpRecord const &record) noexcept : UsdGenOp(record) {}
    bool Bind(UsdGenParamView const &, UsdGenDiagnostics *) override { return true; }
    UsdGenEpoch CaptureDigest(UsdGenCaptureContext const &ctx) const override
    {
        int const count = ctx.params ? ctx.params->GetInt(0, 8) : 8;
        double const spacing = ctx.params ? ctx.params->GetDouble(1, 1.0) : 1.0;
        uint64_t bits = 0;
        std::memcpy(&bits, &spacing, sizeof(bits));
        return {uint64_t(uint32_t(count)) | uint64_t(ctx.seed) << 32, bits};
    }
    std::unique_ptr<UsdGenCapture> CreateCapture() const override
    {
        return std::make_unique<PatchCapture>();
    }
    bool Capture(UsdGenCaptureContext const &ctx, UsdGenOpInputs const &, UsdGenCapture *out,
                 UsdGenDiagnostics *) override
    {
        g_growCaptures.fetch_add(1);
        uint32_t const n = uint32_t(std::max(0, ctx.params ? ctx.params->GetInt(0, 8) : 8));
        float const spacing = float(ctx.params ? ctx.params->GetDouble(1, 1.0) : 1.0);
        UsdGenRef<const UsdGenChannelTable> const table = UsdGenChannelTable::Make(g_prim.layout, {});
        uint32_t const counts[1] = {n};
        UsdGenWriteSet w = UsdGenWriteSet::Fresh(table, UsdGenSpan<const uint32_t>(counts, 1));
        UsdGenSlot const written[] = {kPx, kPy, kPz, kId, kProto};
        w.Plan(n ? UsdGenSpan<const UsdGenSlot>(written, kPatchSlotCount) : UsdGenSpan<const UsdGenSlot>());
        if (n) {
            UsdGenSpan<float> const px = w.Write<float>(kPx), py = w.Write<float>(kPy), pz = w.Write<float>(kPz);
            UsdGenSpan<uint64_t> const id = w.Write<uint64_t>(kId);
            UsdGenSpan<int32_t> const proto = w.Write<int32_t>(kProto);
            if (px.size() != n || py.size() != n || pz.size() != n || id.size() != n || proto.size() != n)
                return false;
            for (uint32_t i = 0; i < n; ++i) {
                px[i] = float(i) * spacing;
                py[i] = 0.0f;
                pz[i] = 0.0f;
                id[i] = 100u + i;
                proto[i] = int32_t(i % 3);
            }
        }
        static_cast<PatchCapture *>(out)->set = std::move(w).Seal();
        return true;
    }
    void Evaluate(UsdGenEvalContext const &, UsdGenCapture const &, UsdGenChunkView const &) const override {}
};

/// Styler: z += lift on every patch, per chunk.
class PatchLiftOp final : public UsdGenOp
{
public:
    explicit PatchLiftOp(UsdGenOpRecord const &record) noexcept : UsdGenOp(record) {}
    bool Bind(UsdGenParamView const &, UsdGenDiagnostics *) override { return true; }
    UsdGenEpoch CaptureDigest(UsdGenCaptureContext const &) const override { return {3, 4}; }
    bool Capture(UsdGenCaptureContext const &, UsdGenOpInputs const &, UsdGenCapture *,
                 UsdGenDiagnostics *) override { return true; }
    uint32_t PlanesTouched() const override { return kPlanePoints; }
    void Evaluate(UsdGenEvalContext const &ctx, UsdGenCapture const &, UsdGenChunkView const &chunk) const override
    {
        float const lift = float(ctx.params ? ctx.params->GetDouble(0, 0.0) : 0.0);
        uint32_t const n = chunk.range->count[0];
        if (!chunk.out || !chunk.in || !chunk.in[kPx] || !chunk.in[kPy] || !chunk.in[kPz] ||
            !chunk.out[kPx] || !chunk.out[kPy] || !chunk.out[kPz]) {
            if (ctx.failureCode) ctx.failureCode->store(1, std::memory_order_relaxed);
            return;
        }
        for (int k = 0; k < 3; ++k) {
            auto const *in = static_cast<float const *>(chunk.in[k]);
            auto *out = static_cast<float *>(chunk.out[k]);
            for (uint32_t i = 0; i < n; ++i) out[i] = in[i] + (k == 2 ? lift : 0.0f);
        }
    }
};

std::unique_ptr<UsdGenOp> CreateGrow(UsdGenOpRecord const &record, void *)
{
    return std::make_unique<PatchGrowOp>(record);
}
std::unique_ptr<UsdGenOp> CreateLift(UsdGenOpRecord const &record, void *)
{
    return std::make_unique<PatchLiftOp>(record);
}

UsdGenChannelDesc Static(char const *name, UsdGenScalar scalar, UsdGenChannelRole role, uint8_t component = 0)
{
    UsdGenChannelDesc d;
    d.name = UsdGenInternToken(name);
    d.scalar = scalar;
    d.level = 1;
    d.role = role;
    d.component = component;
    return d;
}

/// What a primitive library's usdGenRegister would do (here: static, test-local).
void RegisterTestPrimitive(UsdGenRegistrar &r)
{
    {
        UsdGenCompileTokenScope scope;
        using S = UsdGenScalar;
        using R = UsdGenChannelRole;
        g_prim.statics[kPx] = Static("__px", S::F32, R::Position, 0);
        g_prim.statics[kPy] = Static("__py", S::F32, R::Position, 1);
        g_prim.statics[kPz] = Static("__pz", S::F32, R::Position, 2);
        g_prim.statics[kId] = Static("__patchId", S::U64, R::Id);
        g_prim.statics[kProto] = Static("__protoIndex", S::I32, R::Other);
        g_prim.publish.kind = UsdGenPublishKind::Instances;
        g_prim.publish.materialClass = UsdGenInternToken("patches");
    }
    g_prim.layout.levels = 1;
    g_prim.layout.channels = UsdGenSpan<const UsdGenChannelDesc>(g_prim.statics, kPatchSlotCount);
    g_prim.layout.partition = &PatchPartition;
    g_prim.layout.groups = &PatchGroups;
    UsdGenTypeDef type;
    type.name = kPatchSet;
    type.layout = &g_prim.layout;
    type.publish = &g_prim.publish;
    g_prim.type = r.RegisterType(type);
    g_prim.layout.primitive = g_prim.type;

    g_patchTypes[0] = kPatchSet;
    UsdGenOpDef grow;
    grow.name = "UsdGenTestPatchGrow";
    grow.displayName = "PatchGrow";
    grow.create = &CreateGrow;
    grow.countChanges = UsdGenCountsAtLevel(1);
    grow.geometryInputArity = 0;
    grow.outputType = kPatchSet;
    grow.traits = kUsdGenOpGenerator;
    grow.params = UsdGenSpan(kGrowParams);
    r.RegisterOp(grow);

    UsdGenOpDef lift;
    lift.name = "UsdGenTestPatchLift";
    lift.displayName = "PatchLift";
    lift.create = &CreateLift;
    lift.outputType = kPatchSet;
    lift.inputTypes = UsdGenSpan(g_patchTypes);
    lift.params = UsdGenSpan(kLiftParams);
    r.RegisterOp(lift);

    UsdGenPublisherDef publisher;
    publisher.primitive = g_prim.type;
    publisher.build = &BuildPatches;
    publisher.bytes = &PatchBytes;
    r.RegisterPublisher(publisher);
}

// ---- specs -----------------------------------------------------------------------

struct Params {
    int count = 10;
    float spacing = 1.0f;
    float lift = 0.5f;
    bool growEnabled = true;
};

UsdGenParamValue Param(char const *name, UsdGenValue value)
{
    UsdGenParamValue p;
    p.name = UsdGenInternToken(name);
    p.value = std::move(value);
    return p;
}

UsdGenGraphSpec PatchSpec(Params const &p)
{
    UsdGenCompileTokenScope scope;   // test data, not a cook intern
    UsdGenGraphSpec spec;
    spec.description = UsdGenNodeKeyOfText("/Patches");
    UsdGenOpNode grow;
    grow.key = UsdGenNodeKeyOfText("/Patches/grow");
    grow.type = UsdGenInternToken("UsdGenTestPatchGrow");
    grow.enabled = p.growEnabled;
    grow.seed = 7;
    grow.params.push_back(Param("count", p.count));
    grow.params.push_back(Param("spacing", p.spacing));
    UsdGenOpNode lift;
    lift.key = UsdGenNodeKeyOfText("/Patches/lift");
    lift.type = UsdGenInternToken("UsdGenTestPatchLift");
    lift.inputs.push_back(grow.key);
    lift.params.push_back(Param("lift", p.lift));
    spec.nodes.push_back(grow);
    spec.nodes.push_back(lift);
    spec.terminal = lift.key;
    return spec;
}

PatchPublication const *Patches(UsdGenSession::SnapshotPtr const &snapshot)
{
    if (!snapshot || !snapshot->generation || !snapshot->generation->publication) return nullptr;
    UsdGenPublication const &p = *snapshot->generation->publication;
    return p.type == g_prim.type ? static_cast<PatchPublication const *>(&p) : nullptr;
}

/// The published patches equal 'p' cooked: positions, ids, prototypes, and
/// the primitive's own chunks and groups.
void CheckPublished(UsdGenSession::SnapshotPtr const &snapshot, Params const &p, std::string const &what)
{
    Check(snapshot != nullptr, what + ": a snapshot");
    if (!snapshot) return;
    Check(snapshot->diagnostics.errors.empty(), what + ": no error: " + Joined(snapshot->diagnostics.errors));
    PatchPublication const *patches = Patches(snapshot);
    Check(patches != nullptr, what + ": the terminal type's publisher built the publication");
    if (!patches) return;
    uint32_t const n = p.growEnabled ? uint32_t(p.count) : 0u;
    Check(patches->ownLayout, what + ": the terminal set has the primitive's layout");
    Check(patches->elements == n, what + ": " + std::to_string(n) + " patches (got " +
                                      std::to_string(patches->elements) + ")");
    uint32_t const chunks = (n + kChunk - 1) / kChunk;
    Check(patches->chunks == chunks, what + ": the primitive's partition: " + std::to_string(chunks) +
                                         " chunks (got " + std::to_string(patches->chunks) + ")");
    bool chunked = patches->chunkCounts.size() == chunks;
    for (uint32_t c = 0; chunked && c < chunks; ++c)
        chunked = patches->chunkCounts[c] == std::min(kChunk, n - c * kChunk);
    Check(chunked, what + ": " + std::to_string(kChunk) + " patches per chunk");
    uint32_t const groups = (chunks + kChunksPerGroup - 1) / kChunksPerGroup;
    Check(patches->groups == groups, what + ": the primitive's groups: " + std::to_string(groups) +
                                         " (got " + std::to_string(patches->groups) + ")");
    bool values = patches->px.size() == n && patches->pz.size() == n && patches->ids.size() == n &&
                  patches->protos.size() == n;
    for (uint32_t i = 0; values && i < n; ++i)
        values = patches->px[i] == float(i) * p.spacing && patches->pz[i] == p.lift &&
                 patches->ids[i] == 100u + i && patches->protos[i] == int32_t(i % 3);
    Check(values, what + ": positions, ids and prototypes as cooked");
}

}  // namespace

int main()
{
    // CPU primitives only (curves is the default primitive); no backend loads.
    UsdGenEngineDesc desc;
    desc.manifest = USDGEN_TEST_MANIFEST;
    UsdGenStatus const created = UsdGenEngine::Create(desc);
    Check(created.ok(), "the engine initializes: " + std::string(created.message()));
    UsdGenTypeRegistry const &types = UsdGenTypeRegistry::Get();
    Check(types.DefaultPrimitive() != UsdGenTypeId::Invalid, "a default primitive is loaded");
    Check(UsdGenRegisterStatic(&RegisterTestPrimitive), "the test primitive registers statically");
    Check(g_prim.type != UsdGenTypeId::Invalid && g_prim.type != types.DefaultPrimitive(),
          "the test primitive is not the default one");

    // Compile: typed ports admit Grow -> Lift; the terminal produces the test type.
    {
        UsdGenGraph graph;
        UsdGenCompileResult const result = UsdGenCompiler().Compile(PatchSpec(Params()), &graph);
        Check(result.ok, "Grow -> Lift compiles: " + Joined(result.errors));
        Check(graph.NodeCount() == 2, "two compiled nodes");
    }

    {
        UsdGenSession session;
        Params p;

        // Cook and publish.
        session.SetGraphSpec(PatchSpec(p));
        CheckPublished(session.CommitSnapshot(0.0, UsdGenCommitReason::SetTime), p, "first cook");
        int const capturesAfterCook = g_growCaptures.load();
        Check(capturesAfterCook == 1, "the generator captured once");

        // A value edit recompiles and re-evaluates Lift; Grow keeps its capture.
        p.lift = 2.0f;
        session.SetGraphSpec(PatchSpec(p));
        CheckPublished(session.CommitSnapshot(0.0, UsdGenCommitReason::SetTime), p, "value edit");
        Check(g_growCaptures.load() == capturesAfterCook, "a downstream value edit does not re-capture");

        // Topology edit: more patches, new spacing.
        p.count = 21;
        p.spacing = 0.5f;
        session.SetGraphSpec(PatchSpec(p));
        CheckPublished(session.CommitSnapshot(0.0, UsdGenCommitReason::SetTime), p, "topology edit");
        Check(g_growCaptures.load() == capturesAfterCook + 1, "a topology edit re-captures once");

        // Execution cache: another frame cooks, the first frame comes back from the cache.
        UsdGenSession::SnapshotPtr const frame1 = session.CommitSnapshot(1.0, UsdGenCommitReason::SetTime);
        CheckPublished(frame1, p, "frame 1");
        uint64_t const hitsBefore = session.Stats().executionCacheHits;
        UsdGenSession::SnapshotPtr const back = session.CommitSnapshot(0.0, UsdGenCommitReason::SetTime);
        CheckPublished(back, p, "frame 0 again");
        Check(session.Stats().executionCacheHits == hitsBefore + 1,
              "frame 0 again is an execution cache hit");

        // Shrink to zero and grow back.
        Params none = p;
        none.count = 0;
        session.SetGraphSpec(PatchSpec(none));
        CheckPublished(session.CommitSnapshot(0.0, UsdGenCommitReason::SetTime), none, "zero patches");
        session.SetGraphSpec(PatchSpec(p));
        CheckPublished(session.CommitSnapshot(0.0, UsdGenCommitReason::SetTime), p, "grown back");

        // A disabled generator publishes an empty set of its own type.
        Params off = p;
        off.growEnabled = false;
        session.SetGraphSpec(PatchSpec(off));
        CheckPublished(session.CommitSnapshot(0.0, UsdGenCommitReason::SetTime), off, "generator disabled");
        session.SetGraphSpec(PatchSpec(p));
        CheckPublished(session.CommitSnapshot(0.0, UsdGenCommitReason::SetTime), p, "generator enabled again");

        Check(g_builds.load() > 0, "the test publisher built publications");
        session.Drain();
    }

    // Retirement: the session, its generations and its cache release every publication.
    Check(g_livePublications.load() == 0,
          "every publication is retired with its session (" + std::to_string(g_livePublications.load()) +
              " live)");

    if (g_failures) {
        std::printf("testUsdGenNonDefaultTerminal: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("testUsdGenNonDefaultTerminal: OK\n");
    return 0;
}
