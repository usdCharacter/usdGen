# Procedural Scales (`usdGenScales`)

`usdGenScales` extends the `UsdGenScaleSet` instanced primitive in usdGen with anatomical sizing and flow profiling, non-interpenetrating surface lamination and roof-shingle imbrication, organic styling and battle wear, 2D macro texture stamping and procedural coloration, and a dedicated Storm GLSLFX scale surface material (`UsdGenScaleSurface`).

## Architecture

Scales flow through the standard usdGen operator graph as a level-1 `UsdGenScaleSet` (one element per scale: position, quaternion orientation, 3-axis scale, prototype index, root UV, face index, ID, plus dynamic level-1 channels) and are published by the generic Hydra `Instances` publisher (`usdGenImaging`) as an `HdInstancer` with prototype mirrors and instance-interpolated primvars:

```text
Mesh Surface
  │
  ▼
UsdGenScatter          (Surface -> RootSet: density, blueNoise, masks)
  │
  ▼
UsdGenScaleGrow        (RootSet -> ScaleSet: base size, sizeRandom, tilt, prototypes)
  │
  ├─► UsdGenScaleJitter    (lightweight yaw & size jitter)
  │
  ▼
UsdGenScaleProfile     (anatomical sizeRamp / sizeMap, aspectRatio, flowDirection,
  │                     pitchRamp, prototypeMode: keep|bySize|byFlow|map|random)
  │                     emits: scaleFlowT
  ▼
UsdGenScaleLay         (BVH surface conforming, layAngle, surfaceOffset, iterative
  │                     non-interpenetrating roof-shingle imbrication)
  │                     emits: scaleLayer
  ▼
UsdGenScaleStyle       (flare ramp, rollWave, 3-axis pitch/yaw/roll breakup,
  │                     liftNoise, rowShift, edgeWear, chippedFraction)
  │                     emits: scaleWear
  ▼
UsdGenScaleStamp       (procedural patterns + 2D surfaceColorMap in rootUV,
  │                     layerShading, roughness, metallic, iridescence, HSV jitter)
  │                     emits: displayColor, scaleRoughness, scaleIridescence,
  │                            scaleMetallic, scalePattern, scaleRootUV
  ▼
Hydra Instances Publisher -> HdInstancer + prototype mirrors + UsdGenScaleSurface (Storm)
```

## Prototype Orientation Convention

Scale prototype meshes author their geometry in local prototype space:

- **`+X`**: longitudinal base-to-tip axis (root at `x = 0`, trailing tip at `x = 1`).
- **`+Y`**: outward thickness / keel axis aligned to the local surface normal.
- **`+Z`**: lateral width axis (`tangent x normal`).

Tip elevation (`pitch`, `layAngle`, `flare`, `maxPitchLift`) rotates positively around local `+Z`, lifting the `+X` tip upward toward `+Y` so upstream scales shingle cleanly over downstream neighbors. Prototype meshes should author smooth vertex normals and vertex `primvars:st` in `[0, 1]^2` (`s = 0` at base, `s = 1` at tip; `t = 0.5` along the central keel) and omit prototype `primvars:displayColor` so instancer-level `displayColor` binds directly in Storm.

## Operators

### `UsdGenScaleGrow` (Generator: `RootSet -> ScaleSet`)

Spawns one scale per scattered root with uniform `usdGen:size`, `usdGen:sizeRandom`, `usdGen:tilt`, `usdGen:prototypeCount`, and `rel usdGen:prototypes`.

### `UsdGenScaleJitter` (Styler: `ScaleSet -> ScaleSet`)

Lightweight per-scale yaw rotation (`usdGen:rotateJitter`) and uniform size variation (`usdGen:sizeJitter`).

### `UsdGenScaleProfile` (Styler: `ScaleSet -> ScaleSet`)

Shapes anatomical scale proportions, body flow alignment, and prototype selection across the mesh:

- **Sizing**: `usdGen:sizeScale`, `usdGen:sizeMin`, `usdGen:sizeMax`, `usdGen:sizeRamp:knots` (evaluated along flow progress `scaleFlowT`), and `rel usdGen:sizeMap` (2D image luminance sampled in `rootUV`).
- **Proportions**: `usdGen:aspectRatio` (`vector3f`) scales prototype `(length X, thickness Y, width Z)` independently.
- **Flow & Pitch**: `usdGen:flowDirection`, `usdGen:alignToFlow`, `usdGen:flowTwist`, `usdGen:pitch`, and `usdGen:pitchRamp:knots`.
- **Prototype Selection**: `usdGen:prototypeMode` (`keep`, `bySize`, `byFlow`, `map`, `random`), `usdGen:prototypeCount`, and `rel usdGen:prototypeMap`.
- **Output channel**: `scaleFlowT` (`float`, instance).

### `UsdGenScaleLay` (Styler: `ScaleSet -> ScaleSet`)

Laminates and imbricates scales onto the bound surface mesh without surface or neighbor interpenetrations:

- **Surface Conforming**: builds a triangle-mesh BVH over the bound surface (`usdGen:surface`), conforms each scale frame to the local surface normal (`usdGen:conformStrength`), aligns `+X` toward `usdGen:flowDirection` (`usdGen:alignToFlow`), and enforces minimum clearance `usdGen:surfaceOffset` across the scale base, tip, and lateral corners.
- **Shingle Imbrication**: ranks scales by `usdGen:overlapOrder` (`upstreamOver`, `downstreamOver`, `bySize`, `byId`) and iteratively (`usdGen:iterations`) lifts overlapping upper scales via shingle pitch lift (capped by `usdGen:maxPitchLift`) and normal clearance (`usdGen:layerThickness`) using each scale's footprint (`usdGen:footprintLength`, `usdGen:footprintWidth`).
- **Output channel**: `scaleLayer` (`int`, instance) recording stacking depth for downstream shading.

### `UsdGenScaleStyle` (Styler: `ScaleSet -> ScaleSet`)

Adds organic silhouette breakup and wear without disturbing topology:

- **Form**: `usdGen:flare` + `usdGen:flare:knots` (flow-modulated tip lift), `usdGen:rollWave` + `usdGen:waveFrequency` (sinusoidal lateral ripple), `usdGen:rowShift` (alternating brick-course stagger).
- **Breakup**: `usdGen:pitchJitter`, `usdGen:yawJitter`, `usdGen:rollJitter`, `usdGen:sizeJitter`, `usdGen:aspectJitter`, and coherent 2D fBm `usdGen:liftNoise` + `usdGen:noiseFrequency`.
- **Battle Wear**: `usdGen:edgeWear` and `usdGen:chippedFraction` generate per-scale wear values and slight size notches on chipped plates.
- **Output channel**: `scaleWear` (`float`, instance).

### `UsdGenScaleStamp` (Styler: `ScaleSet -> ScaleSet`)

Stamps 2D macro body textures or procedural reptile/fish/armor patterns and look parameters onto each scale instance:

- **Modes**: `usdGen:stampMode` = `procedural`, `surfaceMap` (samples `rel usdGen:surfaceColorMap` at `rootUV`), or `blend` (modulates `surfaceColorMap` with procedural pattern via `usdGen:surfaceBlend`).
- **Procedural Patterns** (`usdGen:pattern`): `gradient`, `banded`, `diamond`, `spotted`, `mottled`, `iridescent`, controlled by `usdGen:baseColor`, `usdGen:secondaryColor`, `usdGen:accentColor`, `usdGen:patternFrequency`, and `usdGen:patternContrast`.
- **Look & Variation**: `usdGen:layerShading` (darkens recessed imbrication layers using `scaleLayer`), `usdGen:roughness`, `usdGen:roughnessJitter`, `usdGen:metallic`, `usdGen:iridescence`, and coherent HSV variation (`usdGen:hueJitter`, `usdGen:saturationJitter`, `usdGen:valueJitter`).
- **Output channels**: `displayColor` (`float3`, `color`), `scaleRoughness` (`float`), `scaleIridescence` (`float`), `scaleMetallic` (`float`), `scalePattern` (`float`), `scaleRootUV` (`float2`, `textureCoordinate`).

## Storm Shader (`UsdGenScaleSurface`)

`usdGenScaleSurface.glslfx` reads the instancer-interpolated primvars above together with prototype vertex `st` and smooth surface normals to render:

- Root pocket ambient occlusion and trailing-edge rim highlights along `st.x`.
- Central keel ridge and concentric keratin growth-ring micro-relief along `st`.
- Metallic/dielectric GGX-like specular + enamel clearcoat sheen modulated by `scaleRoughness` and `scaleMetallic`.
- Thin-film view-angle iridescence driven by `scaleIridescence`.
- Edge abrasion and battle-chipped brightening driven by `scaleWear`.

## Generating & Rendering the Scale Examples

```sh
source bin/_env.sh
"$PY" tools/render_scale_examples.py --render
```

This generates the 2D macro maps, the four example scenes under `examples/scales/`, the operation-stack diagram, and headless `usdview` (Storm) renders under `renders/scales/`.
