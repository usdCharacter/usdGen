// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
//
// testUsdGenPomadeUndoSharing -- T0: Pomade state on Cow (step 13.6).
//
// Proven here:
//   * 200 single-tube edits (K7 off on the edited leaf): every undo step
//     adds the same unique bytes, far below a full snapshot, so unchanged
//     tubes are shared by every snapshot and counted once;
//   * undo/redo through shared snapshots restores every tube bit for bit
//     (K7 on: the parent chain changes too), and the ledger drains to 0;
//   * a published state shares the model's tubes and never sees a later
//     edit;
//   * PomadeGuideSet::AsCurveSet / GuideCurveSet: the CurveSet carries the
//     guide CVs and ids, and is built once per guide set.

#include "usdGenPomade/pomadeModel.h"
#include "usdGenPomade/pomadeModelState.h"

#include "usdGen/api/elementSet.h"
#include "usdGen/api/engine.h"
#include "usdGenCurves/types/curveSet.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace {

int g_failures = 0;
void Check(bool ok, std::string const &what)
{
    if (!ok) {
        ++g_failures;
        std::printf("FAIL: %s\n", what.c_str());
    } else {
        std::printf("ok:   %s\n", what.c_str());
    }
    std::fflush(stdout);
}

using usdGenPomade::PomadeModel;
using usdGenPomade::PomadeTubeDesc;

bool SameFloats(std::vector<float> const &a, std::vector<float> const &b)
{
    return a.size() == b.size() &&
           (a.empty() ||
            std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

bool SameDesc(PomadeTubeDesc const &a, PomadeTubeDesc const &b)
{
    if (!SameFloats(a.centerX, b.centerX) || !SameFloats(a.centerY, b.centerY) ||
        !SameFloats(a.centerZ, b.centerZ) ||
        a.sections.size() != b.sections.size()) {
        return false;
    }
    for (size_t i = 0; i < a.sections.size(); ++i) {
        if (!SameFloats(a.sections[i].u, b.sections[i].u) ||
            !SameFloats(a.sections[i].v, b.sections[i].v) ||
            a.sections[i].t != b.sections[i].t ||
            a.sections[i].scale != b.sections[i].scale ||
            a.sections[i].twist != b.sections[i].twist) {
            return false;
        }
    }
    return true;
}

std::map<int, PomadeTubeDesc> AllDescs(PomadeModel const &model)
{
    std::map<int, PomadeTubeDesc> out;
    for (int id : model.TubeIds()) {
        PomadeTubeDesc desc;
        if (model.GetTubeDesc(id, &desc)) {
            out[id] = desc;
        }
    }
    return out;
}

bool SameAll(std::map<int, PomadeTubeDesc> const &a,
             std::map<int, PomadeTubeDesc> const &b)
{
    if (a.size() != b.size()) {
        return false;
    }
    for (auto const &kv : a) {
        auto const it = b.find(kv.first);
        if (it == b.end() || !SameDesc(kv.second, it->second)) {
            return false;
        }
    }
    return true;
}

// Tube 0 split into four, each child into three where K14 allows: about
// sixteen store tubes. Returns the leaves.
std::vector<int> BuildHierarchy(PomadeModel *model)
{
    std::vector<int> leaves;
    std::vector<int> kids;
    if (!model->BuildTestTube() ||
        !model->SubdivideTube(0, 4, "kmeans", 3, &kids)) {
        return leaves;
    }
    for (size_t i = 0; i < kids.size(); ++i) {
        std::vector<int> grand;
        if (model->SubdivideTube(kids[i], 3, "kmeans", int(11 + i), &grand)) {
            leaves.insert(leaves.end(), grand.begin(), grand.end());
        } else {
            leaves.push_back(kids[i]);
        }
    }
    return leaves;
}

constexpr int kEdits = 200;

void CheckUniqueBytes()
{
    PomadeModel model;
    std::vector<int> const leaves = BuildHierarchy(&model);
    Check(leaves.size() >= 4, "sharing: the hierarchy builds");
    if (leaves.empty()) {
        return;
    }
    int const leaf = leaves[leaves.size() / 2];
    model.SetTubeLockParents(leaf, true);  // K7 off: the leaf alone changes
    Check(model.SetUndoBudget(kEdits + 10, uint64_t(1) << 40),
          "sharing: the budget holds every step");
    model.ClearUndo();
    Check(model.GetUndoBytes() == 0, "sharing: the stack starts empty");

    std::map<int, PomadeTubeDesc> const before = AllDescs(model);
    std::vector<uint64_t> bytes;
    bool editsOk = true;
    for (int k = 0; k < kEdits; ++k) {
        float const dx = (k % 2) ? 0.002f : -0.001f;
        editsOk = editsOk && model.MoveTubeCenterCV(leaf, 1, dx, 0.0f, 0.001f);
        bytes.push_back(model.GetUndoBytes());
    }
    Check(editsOk, "sharing: 200 single-tube edits apply");
    Check(model.GetUndoDepth() == kEdits, "sharing: one undo step per edit");

    // Only the edited leaf differs between consecutive steps.
    std::map<int, PomadeTubeDesc> const after = AllDescs(model);
    int changed = 0;
    for (auto const &kv : before) {
        auto const it = after.find(kv.first);
        changed += (it == after.end() || !SameDesc(kv.second, it->second));
    }
    Check(changed == 1, "sharing: the edits change the leaf only (" +
                            std::to_string(changed) + " tubes changed)");

    uint64_t const first = bytes.front();
    uint64_t const step = bytes[1] - bytes[0];
    bool constantStep = true;
    for (size_t k = 1; k < bytes.size(); ++k) {
        constantStep = constantStep && bytes[k] - bytes[k - 1] == step;
    }
    std::printf("info: full snapshot %llu B, per step %llu B, %d tubes\n",
                (unsigned long long)first, (unsigned long long)step,
                int(before.size()));
    Check(step > 0, "sharing: each step accounts the leaf it edited");
    Check(constantStep,
          "sharing: every step grows the unique bytes by the same amount");
    Check(step * 4 < first,
          "sharing: a step costs far less than a full snapshot");
    Check(bytes.back() == first + uint64_t(kEdits - 1) * step,
          "sharing: 200 steps = one snapshot + 199 edited leaves");
    // The old per-snapshot accounting would have charged ~200 full copies.
    Check(bytes.back() * 5 < first * uint64_t(kEdits),
          "sharing: unique bytes stay well below the copy total");

    bool undoOk = true;
    for (int k = 0; k < kEdits; ++k) {
        undoOk = undoOk && model.Undo();
    }
    Check(undoOk && model.GetUndoDepth() == 0 && model.GetUndoBytes() == 0,
          "sharing: undoing every step drains the ledger");
    Check(SameAll(before, AllDescs(model)),
          "sharing: undo restores every tube bit for bit");
    bool redoOk = true;
    for (int k = 0; k < kEdits; ++k) {
        redoOk = redoOk && model.Redo(nullptr);
    }
    Check(redoOk && model.GetRedoDepth() == 0 &&
              model.GetUndoDepth() == kEdits,
          "sharing: redo walks every step back");
    Check(SameAll(after, AllDescs(model)),
          "sharing: redo restores the edited state bit for bit");
    Check(model.GetUndoBytes() == bytes.back(),
          "sharing: the redone stack accounts the same unique bytes");
}

void CheckPropagatedRestore()
{
    PomadeModel model;
    std::vector<int> const leaves = BuildHierarchy(&model);
    if (leaves.size() < 2) {
        Check(false, "restore: the hierarchy builds");
        return;
    }
    model.SetUndoBudget(64, uint64_t(1) << 40);
    model.ClearUndo();
    std::vector<std::map<int, PomadeTubeDesc>> states(1, AllDescs(model));
    bool editsOk = true;
    for (int k = 0; k < 24; ++k) {
        int const leaf = leaves[size_t(k) % leaves.size()];
        editsOk = editsOk &&
                  model.MoveTubeCenterCV(leaf, 1, 0.003f, 0.001f, -0.002f);
        states.push_back(AllDescs(model));
    }
    Check(editsOk, "restore: 24 K7-propagating edits apply");
    Check(!SameAll(states.front(), states.back()),
          "restore: the edits move the hierarchy");
    bool exact = true;
    for (int k = 24; k > 0; --k) {
        exact = exact && model.Undo() &&
                SameAll(states[size_t(k - 1)], AllDescs(model));
    }
    Check(exact, "restore: each undo lands on its pre-edit state exactly");
    Check(model.GetUndoBytes() == 0, "restore: the ledger drains");
}

void CheckPublishedState()
{
    PomadeModel model;
    std::vector<int> const leaves = BuildHierarchy(&model);
    if (leaves.empty()) {
        Check(false, "state: the hierarchy builds");
        return;
    }
    int const leaf = leaves.front();
    model.PublishState();
    usdGenPomade::PomadeModelStateRef const published =
        usdGenPomade::PomadeAcquireModelState(model);
    PomadeModel::TubeRecord live;
    PomadeModel::TubeRecord captured;
    Check(published && model.GetTubeRecord(leaf, &live) &&
              published->GetRecord(leaf, &captured) &&
              SameDesc(live.actual, captured.actual),
          "state: the published state reads the leaf's record");
    Check(published->tubes.size() + 1 == model.TubeIds().size(),
          "state: every store tube is captured");
    Check(model.MoveTubeCenterCV(leaf, 1, 0.01f, 0.0f, 0.0f),
          "state: the leaf is edited after publishing");
    PomadeModel::TubeRecord again;
    PomadeModel::TubeRecord edited;
    Check(published->GetRecord(leaf, &again) &&
              SameDesc(again.actual, captured.actual) &&
              model.GetTubeRecord(leaf, &edited) &&
              !SameDesc(edited.actual, captured.actual),
          "state: a published state never sees a later edit");
}

void CheckCurveSet()
{
    usdGen::UsdGenEngine::Get();  // registers the CurveSet type
    PomadeModel model;
    Check(model.BuildTestTube() && model.RefillGuides(1.0f) &&
              model.GetGuides().guideCount > 0,
          "curves: the test tube fills guides");
    usdGenPomade::PomadeGuideSet const &guides = model.GetGuides();
    usdGen::UsdGenRef<const usdGen::UsdGenElementSet> const set =
        model.GuideCurveSet();
    Check(bool(set), "curves: the guide set converts to a CurveSet");
    if (!set) {
        return;
    }
    usdGen::UsdGenCurveSetView const v = usdGen::UsdGenCurveSetView::Of(*set);
    bool same = v.totalCurves == uint32_t(guides.guideCount) &&
                size_t(v.totalCvs) * 3 == guides.points.size() &&
                v.px.size() == v.totalCvs && v.curveId.size() == v.totalCurves;
    for (size_t i = 0; same && i < v.totalCvs; ++i) {
        same = v.px[i] == guides.points[3 * i] &&
               v.py[i] == guides.points[3 * i + 1] &&
               v.pz[i] == guides.points[3 * i + 2];
    }
    for (size_t i = 0; same && i < v.totalCurves; ++i) {
        same = v.curveId[i] == guides.ids[i];
    }
    Check(same, "curves: CVs and curve ids match the guide set");
    Check(model.GuideCurveSet() == set,
          "curves: the set is built once per guide set");
    Check(model.RefillGuides(0.5f) && model.GuideCurveSet() != set,
          "curves: a refill rebuilds it");
    usdGenPomade::PomadeGuideSet empty;
    Check(!empty.AsCurveSet(), "curves: an empty guide set has no CurveSet");
}

}  // namespace

int main()
{
    CheckUniqueBytes();
    CheckPropagatedRestore();
    CheckPublishedState();
    CheckCurveSet();
    if (g_failures) {
        std::printf("testUsdGenPomadeUndoSharing: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("testUsdGenPomadeUndoSharing: ok\n");
    return 0;
}
