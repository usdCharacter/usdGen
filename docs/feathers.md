# Feathers in usdGen (`usdGenFeathers`)

`usdGenFeathers` adds procedural feather generation, barb scattering, along-rachis control, non-interpenetrating surface lamination/imbrication, feather styling, and texture/pattern stamping to `usdGen`. It ships as an independent core primitive extension (`libusdGenFeathers.so`) loaded through `usdGenExtensions.txt` and outputs standard `UsdGenCurveSet` geometry, so every existing `usdGen` curve styler (`UsdGenNoise`, `UsdGenWind`, `UsdGenDeform`, `UsdGenBend`, etc.) composes directly with feather stacks.

## Operator stack

In USD, operators under `UsdGenDescription/Ops` execute bottom-to-top:

1. **`UsdGenScatter`** (`Surface -> RootSet`): places follicle roots on the bound mesh (`even`, `uvGrid`, `random`, `vertex`, `perGuide`, optional `usdGen:densityMap`).
2. **`UsdGenFeatherRachis`** (`RootSet -> CurveSet`): generates one central shaft (rachis/quill) per root with lift, azimuth, longitudinal `arch:knots`, lateral `tipCurve`, `twist`, calamus-to-tip `width:knots`, and optional `usdGen:lengthMap`.
3. **`UsdGenFeatherBarbs`** (`CurveSet -> CurveSet`): generates and scatters pennaceous left/right barbs and plumulaceous downy barbs along Bishop (rotation-minimizing) frames transported along each rachis. Supports `barbsPerSide` or `barbDensity`, `barbDistribution` (`uniform`, `scattered`, `paired`), `calamusFraction`, `downyFraction`, `vaneWidth`, `asymmetry` (for flight remiges), `vaneProfile:knots`, `barbAngle` + `barbAngle:knots`, `barbCurve`, `barbCupping`, barbule splits (`splitCount`, `splitWidth`, `splitDepth`), `downyCurl`, and `twistAlongRachis`.
4. **`UsdGenFeatherLay`** (`CurveSet -> CurveSet`): laminates and imbricates feathers onto the bound surface without surface or feather-to-feather interpenetrations. Uses a triangle-mesh closest-point BVH for surface conformance (`layAngle`, `surfaceOffset`, `conformStrength`, `flowDirection`, `alignToFlow`), ranks feathers by shingle order (`upstreamOver`, `downstreamOver`, `byId`), and iteratively lifts overlapping upper feathers along local surface normals by `layerThickness` while preserving root anchoring. Emits uniform `featherLayer`. Works on both rachii-only curves and expanded barb+rachis feathers.
5. **`UsdGenFeatherStyle`** (`CurveSet -> CurveSet`): feather-aware shaping keyed by `featherId` and `featherPart`: barb clumping into ribbons (`barbClump`, `barbClumpSize`), out-of-plane `ruffle`, random barb edge `fray`, selective `downyFluff`, coherent along-rachis `arch`/`twist`/`cupping` weighted by `profile:knots`, and per-feather rigid `pitchJitter`/`yawJitter`/`rollJitter`/`scaleJitter`.
6. **`UsdGenFeatherStamp`** (`CurveSet -> CurveSet`): stamps 2D image textures or generates procedural feather markings into vertex `displayColor` (float3), `featherIridescence` (float), and `featherRoughness` (float):
   - `stampMode = "procedural"`: evaluates `pattern` (`gradient`, `barred`, `ocellated`, `scalloped`, `mottled`, `striped`) in feather-local `featherUV` space.
   - `stampMode = "imageMap"`: samples `usdGen:colorMap` (`UsdGenImageMap`) in `featherUV` space.
   - `stampMode = "surfaceMap"`: samples `usdGen:surfaceColorMap` at each feather's `rootUV`.
   - `stampMode = "blend"`: combines feather-local pattern/texture with macro body `usdGen:surfaceColorMap`.
   - Distinct color and roughness controls for rachis, calamus, pennaceous barbs, and downy barbs, plus coherent per-feather HSV jitter (`hueJitter`, `saturationJitter`, `valueJitter`).

## Emitted primvars & Storm shading

| Primvar | Interpolation | Type | Description |
|---|---|---|---|
| `featherId` | `uniform` | `int` | Parent feather index grouping rachis and barbs |
| `featherPart` | `uniform` | `int` | `0` = rachis, `1` = left barb, `2` = right barb, `3` = downy barb |
| `featherLayer` | `uniform` | `int` | Imbrication shingle layer rank (`0` = bottom) |
| `featherRachisT` | `uniform` | `float` | Barb attachment coordinate along rachis in `[0, 1]` |
| `featherSide` | `uniform` | `float` | `-1` left, `0` rachis, `+1` right |
| `featherUV` | `vertex` | `texCoord2f` | Feather-local `(u_vane, v_rachis)` in `[0, 1]²` |
| `displayColor` | `vertex` | `color3f` | Per-CV stamped or procedural linear albedo |
| `featherIridescence` | `vertex` | `float` | Structural iridescence weight in `[0, 1]` |
| `featherRoughness` | `vertex` | `float` | Per-CV roughness (glossy keratin rachis vs silky/downy barbs) |

Bind `UsdGenFeatherStrands` in a USD Material to render stamped feathers in Storm / `usdview` with faithful per-CV `displayColor`, anisotropic Kajiya-Kay barb sheen, glossy rachis specular, view-angle thin-film structural iridescence, backlit translucency, and optical-depth self-shadowing (`furTauP`/`furTauN`).

## Example scenes

```sh
source bin/_env.sh
"$PY" "$USD/bin/usdview" examples/feathers/feather-hero-showcase.usda
"$PY" "$USD/bin/usdview" examples/feathers/feather-laminated-surface.usda
"$PY" "$USD/bin/usdview" examples/feathers/feather-body-stamping.usda
"$PY" "$USD/bin/usdview" examples/feathers/feather-styled-plumage.usda
```

Regenerate scenes, procedural textures, operation-stack diagram, and renders with:

```sh
source bin/_env.sh
"$PY" tools/render_feather_examples.py --render
```
