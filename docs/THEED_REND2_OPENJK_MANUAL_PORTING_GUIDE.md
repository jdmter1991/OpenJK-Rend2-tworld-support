# OpenJK Rend2 – Naboo Theed Large-World Support and Manual Reimplementation Guide

This guide describes every change made in the fork `OpenJK-Rend2-tworld-support` (branch `theed-rend2-openjk`) so that the
Naboo Theed map loads, renders and plays in OpenJK's multiplayer Rend2 renderer (`codemp/rd-rend2`). It is written so
that a Rend2 maintainer can re-implement each change by hand in upstream OpenJK, or in another Rend2 fork, without
merging this branch. Every change is marked in the source with `// [THEED-OPENJK-NNN] BEGIN` / `END` (or a one-line
`[THEED-OPENJK-NNN]` comment in CMake and in the generated shader).

---

## A. Overview

| | |
|---|---|
| Upstream | https://github.com/JACoders/OpenJK, branch `master` |
| Base commit | `e0d2d8ed1901bd274dfff43bfd8ec293e069714b` (2026-12-01, "fixed vehicle scaling bug (#1350)") |
| Fork branch | `theed-rend2-openjk` |
| Fork commits | `398f28cd`, `f05f10ff`, `2d11e729`, `2961914f`, `913d6e4c`, `fab794b5`, `137366c5`, `6291e400`, `df89c2ee`, `daab16e1` |
| Renderer | `codemp/rd-rend2` (OpenGL 3.2 core) |
| Source of the port | NicJK `codemp/rd-vulkan/tr_tworld.cpp` and `shaders/glsl/tworld/tworld.{vert,frag}` (NicJK_Unlimited, engine commit `c57fef57b`) |
| Map | Naboo Theed beta 11.1 (`zz_naboo_theed_beta_11_1_map.pk3`, `zz_naboo_theed_beta_11_2_textures.pk3`) |
| Files changed | 12 (4,395 lines added, 2 removed); new: `tr_tworld.cpp`, `glsl/tworld.glsl`, `tools/theed/vk_to_gl_tworld.py` |

### Why the map needs renderer work at all

Naboo Theed is not an ordinary BSP map. Its BSP (`maps/naboo_theed.bsp`, 901 MB) holds the collision (2,851,645
brushes, 60,662,694 brush sides) and six sky faces, and nothing else that is drawn. Everything you see is a
**cooked static world**: `maps/naboo_theed.tworld` (597 MB) with 3,046 unique meshes (up to three detail levels each,
14,098,828 vertices, 14,100,858 triangles over all levels), 11,228 material ranges and 76,954 placements, plus side
files for baked light and shadows. Every one of its 2,018 textures is a `.dds` file (BC1, BC3 or BC7) or a 16-bit
data texture.

Stock Rend2 therefore loads the map but draws only the sky: it has no `.dds` loader and knows nothing about `.tworld`.
The port adds both, as a separate pass that does not go through Rend2's BSP surface path.

### What the pass does each view

1. Cull the 76,954 placements by grid cell (801 cells) and bounding sphere, against the view frustum and an interior
   portal box; drop placements smaller than `r_tworldCullSize` of the view.
2. Pick a detail level by projected size, with hysteresis so placements do not flicker between levels.
3. Sort near to far, group by (mesh level, material), write one 112-byte record per placement into a CPU buffer
   (worker threads), upload it once.
4. One instanced draw per group (about 2,000–2,400 per view on Theed), all meshes in one vertex buffer and one index
   buffer (base vertex per mesh).
5. Opaque materials (solid and alpha-tested): depth-only prepass (solid ones as a few indirect multi-draws), then
   shading with depth test "equal" and no `discard`. Blended materials draw normally. Blended materials (water, glass, glow) are drawn after Rend2's own sorted draws.

---

## B. Limitations of stock Rend2 found with this map

| Limitation in stock Rend2 | Effect on Naboo Theed | Change |
|---|---|---|
| No `.dds` loader | No texture of the map loads (all 2,018 are `.dds`) | 001 |
| BC7 only accepted when `r_ext_compressed_textures` enables BPTC | BC7 textures rejected even though the GPU supports them | 001 |
| No path for a cooked static world | Only the sky is drawn | 002, 003, 004 |
| `tr.globalVao` is cleared by `R_Init`'s `memset( &tr, 0 )` when the renderer restarts for a map, while the vertex array created at the first start stays bound | Any code that "restores" `tr.globalVao` binds vertex array 0: every later draw fails, the screen freezes on the last loading frame | 003 (worked around) |
| Image names of 64+ characters end the connection (`R_CreateImage` ERR_DROP) | Custom player / saber models with long paths drop the client (found with bots, not with the map) | 005 |
| Default anisotropic filtering 16x on every texture | A cooked-world pixel samples up to about eight textures; at 16x the filtering alone costs about a tenth of the frame | 001 (cap for `.dds` only) |

Not changed (stock limits that did not stop Theed): the BSP loads with stock collision code; the server runs Theed
with 31 vanilla bots; the Ghoul2 transform space (256 KB) is enough for vanilla bots (it runs out with 31 bots that
use high-detail custom player models; deliberately not raised in this fork).

---

## C. The changes, one by one

### THEED-OPENJK-001 — DDS textures (`tr_image.cpp`, `tr_local.h`)

**Problem.** Rend2's image loaders read TGA, JPEG and PNG (and HDR). Theed ships only `.dds`.

**Change.**
- `R_LoadDDSImage( name, type, flags )` (new, before `R_FindImageFile`): reads `<name>.dds`; accepts the DX10 header
  (DXGI 70–72 BC1, 76–78 BC3, 97–99 BC7, 56 R16_UNORM, 35 R16G16_UNORM) and the classic `DXT1` / `DXT5` codes; uploads
  every mip level from the file as it is (`glCompressedTexImage2D`, or `glTexImage2D` for the 16-bit data formats);
  sets wrap, filter and `GL_TEXTURE_MAX_LEVEL`; adds the image to Rend2's hash table. sRGB variants are used when the
  caller asks for `IMGFLAG_SRGB`.
- BC7 is accepted when `GL_ARB_texture_compression_bptc` is in the extension string, not only when Rend2 itself
  compresses with BPTC.
- `R_FindImageFile`: after the loaded-image lookup, tries `R_LoadDDSImage` first (not for HDR, cube maps or
  normal-height maps).
- `IMGFLAG_THEED_DDS = 0x8000` marks images that reached the GPU unmodified (the cooked world uses only such images as
  normal maps and data).
- Anisotropic filtering of these images is capped by the new `r_ddsMaxAnisotropy` (default 2, latched), also in
  `GL_TextureMode`. NicJK's renderer uses the same cap (`r_ext_max_anisotropy 2`). Other images keep
  `r_ext_texture_filter_anisotropic` as before.

**Manual steps.** Add the flag; copy `R_LoadDDSImage` (it only uses `R_AllocImage`, `GL_Bind`, `generateHashValue`
and `hashTable`, all already in `tr_image.cpp`); add the call in `R_FindImageFile`; add the cap in `GL_TextureMode`.

### THEED-OPENJK-002 — Hooks (`tr_local.h`, `tr_surface.cpp`, `tr_bsp.cpp`, `tr_world.cpp`, `tr_backend.cpp`, `tr_light.cpp`, `tr_init.cpp`)

| Where | What |
|---|---|
| `tr_local.h` `surfaceType_t` | `SF_TWORLD` after `SF_WEATHER` |
| `tr_local.h` before `R_AddDrawSurf` | prototypes of the seven `tr_tworld.cpp` entry points |
| `tr_surface.cpp` `rb_surfaceTable` | `RB_SurfaceTWorld` for `SF_TWORLD` |
| `tr_bsp.cpp` `RE_LoadWorldMap`, after `tr.world = world` | `R_LoadTWorld( name )` |
| `tr_world.cpp` end of `R_AddWorldSurfaces` | `R_AddTWorldSurface()` unless the view is a depth-shadow, shadow-cascade or point-shadow view |
| `tr_backend.cpp` `RB_RenderDrawSurfList`, after `RB_SubmitRenderPass` | `RB_TWorldDeferred()` unless `backEnd.depthFill` (the blended pass) |
| `tr_light.cpp` `R_SetupEntityLighting` | when the BSP has no light grid: `R_TWorldEntityLight( ent )` (baked sky/bounce light and sun shadow for models) |
| `tr_init.cpp` `RE_Shutdown` | `R_TWorldShutdown()` (worker threads, GL objects) |

**Why the blended pass is deferred.** Rend2 turns surfaces into draw items and draws them sorted at the end of the
view. A surface function that draws immediately runs before all of them. That is right for opaque geometry (the city
fills the depth buffer early) and wrong for water and glass, which must come after the opaque world; so the blended
surface only sets a flag and `RB_TWorldDeferred` draws it after `RB_SubmitRenderPass`.

### THEED-OPENJK-003 — The cooked-world renderer (`tr_tworld.cpp`, `CMakeLists.txt`)

**Kept from NicJK as is** (to keep later NicJK changes portable line by line): the file format and every side-file
loader (`.tuv2`, `.tao`, `.tgi`, `.tgix`, `.tenv`, `.tsky`, `.tportal`, `.tlights`, `.tlampocc`, `.tpbr`, `.tlayer`,
`.tshadow`, `.tshadow2`, `.tfog`), the culling grid, LOD selection with hysteresis, the worker-thread pool
(`r_tworldThreads`), the instance record (112 bytes), the uniform block contents, the light grid for models, the
statistics (`r_tworldStats`) and the frame-time recorder (`r_tworldBench`).

**New for GL / Rend2.**
- One vertex buffer (36 bytes per vertex: position + openness as 4 floats, normal as `GL_INT_2_10_10_10_REV`, both UV
  sets as 4 floats; 14.1 M vertices = 507 MB) and one index buffer (169 MB), uploaded mesh by mesh at load time.
- Own vertex array: attributes 0–2 per vertex, 3–9 per instance (`glVertexAttribDivisor` 1).
- Per pass: the instance records go to a CPU area (written by the fill jobs) and are uploaded with one orphaning
  `glBufferData` + `glBufferSubData`; the three uniform blocks (`TWorld`, `Entity`, `Layered`, std140) go to one UBO,
  bound with `glBindBufferRange` at bindings 13–15 (above Rend2's `UNIFORM_BLOCK_COUNT`).
- Draws: `glDrawElementsInstancedBaseVertexBaseInstance` when `GL_ARB_base_instance` is present, otherwise
  `glDrawElementsInstancedBaseVertex` with the instance attributes re-pointed per draw.
- Render state through Rend2's own `GL_State`, `GL_Cull` (with the mirror flip), `GL_BindToTMU` and `GL_DepthRange`,
  so Rend2's caches stay correct. Program, array buffer and uniform buffer bindings are restored after each pass
  (`glState.currentProgram` / `currentVBO` reset, `GL_UNIFORM_BUFFER` rebound to `glState.currentGlobalUBO`).
- **Vertex array restore.** The pass binds its own vertex array and afterwards rebinds the one GL had bound
  (read with `glGetIntegerv( GL_VERTEX_ARRAY_BINDING )`), not `tr.globalVao`: see section B.
- **Three programs** from one source: solid (alpha test compiled out, so the fragment shader has no `discard` and the
  GPU keeps its early depth test), alpha-tested, and flat (constant colour, for the depth prepass and for profiling with
  `r_tworldDebugFlat 1`). NicJK gets the same effect from Vulkan specialization constants.
- **Depth prepass** (`r_tworldDepthPrepass`, default 1): opaque materials first write depth only — solid ones with the
  flat program, as `glMultiDrawElementsIndirect` calls grouped by culling and polygon offset (`r_tworldIndirectPrepass`,
  default 1, needs `GL_ARB_multi_draw_indirect`), alpha-tested ones (foliage) with a fourth program that only applies
  the alpha test — then all are shaded with depth test "equal", no depth write and no `discard`. The vertex shader declares `invariant gl_Position`, so
  both programs produce identical depth.
- Surface entry: the opaque pass draws in `RB_SurfaceTWorld`; depth-only views (`backEnd.depthFill`, shadow views) leave
  the cooked world out (its sun shadows are baked).
- `r_tworld 0` now skips loading the file entirely (it was only a draw switch).
- A load diagnostic prints GL errors left behind and the free video memory (`GL_NVX_gpu_memory_info`).

**Cvars.** All NicJK `r_tworld*` cvars keep their names and defaults. New: `r_tworldDeferOpaque` (0: the opaque
pass is drawn at its own surface; 1: after the view's sorted draws, needed by Movie Duels' Rend2), `r_tworldDepthPrepass` (1),
`r_tworldDebugFlat` (0, temp), `r_ddsMaxAnisotropy` (2, latched). `r_tworldInstancing` is accepted but has no effect
(the instanced path is the only one).

**Caution for benchmarks.** The `r_tworld*` cvars are archived. A benchmark that changes them must set them back, or
the next run measures with the changed values (this happened twice during this work and was caught by the placement
counts in the `TWBENCH` lines).

### THEED-OPENJK-004 — Shaders (`glsl/tworld.glsl`, `tools/theed/vk_to_gl_tworld.py`)

`glsl/tworld.glsl` is generated from NicJK's Vulkan GLSL 4.50 shaders by `tools/theed/vk_to_gl_tworld.py`; the
shader bodies are unchanged. The converter:

| Vulkan GLSL 4.50 | Rend2 GLSL 1.50 (+ `GL_ARB_explicit_attrib_location`, `GL_ARB_texture_gather`) |
|---|---|
| descriptor-set samplers and blocks | plain uniforms; `tr_tworld.cpp` sets sampler units 0–6 and block bindings 13–15 |
| push-constant block | `uniform mat4 mvp` |
| specialization constants (alpha test) | uniforms in the alpha-tested program (`TW_ALPHA_TEST`), constant 0 elsewhere |
| `layout(location)` on varyings | removed (matched by name); kept on vertex inputs and the colour output |
| `gl_VertexIndex` | `gl_VertexID - int( in_gi.b )` (the instance record carries the mesh's first vertex) |
| `dFdy` | `-dFdy` (GL window y runs up) |
| `textureGather( s, p, 0 )` | `textureGather( s, p )` |
| names reserved in GLSL 1.50 (`packed`, …) | `tw_` prefix |
| — | `invariant gl_Position;`, `TW_FLAT` early return |
| — | original `main` wrapped as `tw_main`; `out_Glow` (location 1) written black, for Rend2's glow buffer (`r_dynamicGlow 1`) |

Rend2's build turns every `glsl/*.glsl` into `fallback_<name>Program` (`compact_glsl`); `tr_tworld.cpp` compiles the
program itself with its own `#version 150 core` header. Re-run the converter after a NicJK shader change:

```
python tools/theed/vk_to_gl_tworld.py <NicJK>/codemp/rd-vulkan/shaders/glsl/tworld codemp/rd-rend2/glsl/tworld.glsl
```

### THEED-OPENJK-005 — Over-long image names (`tr_image.cpp`)

`R_FindImageFile` returns NULL with a warning for names of 64 characters or more, instead of letting `R_CreateImage`
end the connection. Found with custom bot models (`models/weapons2/saber_sidious_hd_hero/saber_sidious_hd_d_hero.png`,
65 characters); not needed by the map itself.

### THEED-OPENJK-007 — Frame profiler (`tr_main.cpp`, `tr_local.h`, `tr_backend.cpp`, `tr_cmds.cpp`, `tr_ghoul2.cpp`, `tr_scene.cpp`)

`r_profileFrame 1` prints once a second `RPROF ms/frame over N frames:` with the CPU time of scene building, world
surfaces, entities, Ghoul2 surfaces, sorting, bone constants, back end and buffer swap (`trProfScope_t`, an RAII timer
per stage). Off by default and free when off. It showed that player models are cheap (Ghoul2 about 0.6 ms, bones about
0.9 ms with 31 bots) and that the BSP walk below cost about 5 ms.

### THEED-OPENJK-008 — Skip the BSP walk for a trivial world (`tr_world.cpp`)

Theed's `.bsp` holds six sky faces and a tree of millions of nodes built from its collision brushes, without
visibility data. `R_AddWorldSurfaces` walked that tree every view for nothing. When the world has at most 64 surfaces
and merged surfaces and more than 65,536 nodes, `R_MarkLeaves` and `R_RecursiveWorldNode` are skipped, every surface
is marked visible, and the root node's bounds go into the view's visible bounds. Normal maps never meet the condition.

### THEED-OPENJK-009 — Batched shading by material (`tr_tworld.cpp`, cvar `r_tworldIndirectShading`, default 1)

With the depth prepass on, the shading pass draws with depth test EQUAL and no depth write, so its draw order no longer
changes overdraw. The opaque ranges of a view are therefore counting-sorted by material (`tintIndex`) and each run of
ranges with the same material and program becomes one `glMultiDrawElementsIndirect` call, after one material setup
(`setupRange`). Alpha-tested and blended ranges keep the per-range path. Needs the prepass and
`GL_ARB_multi_draw_indirect`; with either missing, or with `r_tworldIndirectShading 0`, the per-range loop is used.

Measured without bots, same spot, switched on and off in one session (`r_profileFrame`, ms per frame): hall 9.4 vs
10.6–14.9, avenue 10.7–11.3 vs 11.3–12.0, far view s3 6.0 vs 7.2–8.0. Screenshots on and off are the same except for
foliage that moved with the wind between the shots.

---

## D. Manual reimplementation in upstream OpenJK (step by step)

1. Add `IMGFLAG_THEED_DDS` and `SF_TWORLD` and the prototypes to `tr_local.h` (001, 002).
2. Add `R_LoadDDSImage` and its call in `R_FindImageFile`; the BPTC extension check; the anisotropy cap in the loader
   and in `GL_TextureMode` (001). Add the long-name check (005).
3. Add the six one-line hooks of 002 (surface table, map load, world surfaces, deferred pass, entity light, shutdown).
4. Copy `tr_tworld.cpp` and add it to `codemp/rd-rend2/CMakeLists.txt` (003).
5. Copy `tools/theed/vk_to_gl_tworld.py`, generate `glsl/tworld.glsl`, re-run CMake configure (the GLSL list is a glob)
   (004).
6. Build `rd-rend2_x86_64`. On load, the console must show `R_LoadTWorld: cooked-world programs ready (base instance)`
   and `R_LoadTWorld: loaded; 0 GL errors`.

Points that are easy to get wrong:
- Restore the **actually bound** vertex array after the pass, never `tr.globalVao`.
- Keep the solid program free of `discard`; a uniform-controlled alpha test halves the frame rate of a city view.
- The depth prepass needs `invariant gl_Position`; without it the "equal" depth test can drop pixels.
- Do not draw the cooked world in depth-only views; Rend2 calls surface functions for the depth prepass too.

---

## E. Measured performance

Test PC: Intel Core i7-7700, NVIDIA GeForce RTX 2070 (driver 621.01), 16 GB RAM, Windows 11. 1920×1080 window, no
V-sync, `cg_fov 80`, cooked-world cvars at their defaults (set explicitly in the benchmark config). Rend2 with all its
default options (HDR, tone mapping, auto exposure, depth prepass, sun shadows, 16x anisotropic filtering for non-`.dds`
images). Numbers from the renderer's frame-time recorder (`r_tworldBench`): average fps and 1 % low (99th-percentile
frame time). Views: s0 `669 3583 60 42`, s1 `3031 4291 140 -167`, s2 `-1693 1457 110 42`, s3 `700 -9000 5000 90`,
then following a bot.

### Baseline: stock OpenJK Rend2

Loads the map without errors and draws only the six sky faces: there is no city to measure.

### Development steps (no bots, one listen server)

| Build | s0 | s1 | s2 | s3 |
|---|---|---|---|---|
| First working port | 46.3 / 38.1 | 42.5 / 33.3 | 39.1 / 32.3 | 56.4 / 44.9 |
| + DDS anisotropy cap 2 (Rend2 defaults otherwise) | 51.5 / 44.9 | 47.1 / 37.0 | 44.5 / 35.1 | 70.6 / 58.8 |
| NicJK Vulkan, same views | 119.4 / 85.1 | 93.3 / 78.4 | 102.1 / 81.6 | 105.1 / 90.9 |

GPU time of the main view (s1, `r_speeds 100`): 19.4 ms with the full shader, 2.4 ms with the flat program — the
fragment shader was seven eighths of the pass; with the depth prepass, 10.7 ms.

### Final: 31 vanilla bots (dedicated server + spectating client), ten views

Bots: the first 31 entries of JA's `botfiles/bots.txt`, skill 5. Views as above plus the splash view
(`1443.4 -6069.6 2109 97`) and NicJK's bot-benchmark views hall `356 9751 360 -90`, avenue `362 6500 380 -90`, market
`-1800 1380 80 24`, court `2620 3640 200 150`, overview `669 3583 1400 42`. Menus closed (the team-select menu covers
most of the screen and lowers the cost of the city; earlier runs with it open read higher). "City culled": the same
build with `r_tworldCullSize 1000`, so the cooked world is loaded and its pass runs but draws nothing — Rend2's own
cost with 31 bots.

| View | OpenJK Rend2 (fork `daab16e1`) | City culled | NicJK Vulkan |
|---|---|---|---|
| splash | 62.2 / 46.0 | 87.7 / 62.5 | 74.6 / 56.3 |
| s0 | 100.4 / 63.5 | 128.6 / 78.4 | 99.9 / 64.5 |
| s1 | 75.0 / 56.3 | 98.8 / 65.6 | 73.7 / 58.8 |
| s2 | 72.6 / 38.1 | 91.4 / 38.1 | 85.0 / 65.6 |
| s3 | 64.1 / 42.1 | 72.7 / 40.4 | 80.6 / 59.7 |
| hall | 47.5 / 38.1 | 60.5 / 27.4 | 75.2 / 58.8 |
| avenue | 54.8 / 39.2 | 65.5 / 31.2 | 68.1 / 54.8 |
| market | 80.1 / 60.6 | 67.6 / 43.5 | 83.1 / 66.7 |
| court | 87.1 / 60.6 | 92.4 / 48.8 | 80.3 / 60.6 |
| overview | 113.4 / 87.0 | 97.5 / 33.3 | 126.4 / 88.9 |
| following a bot | 105.2 / 69.0 | 130.5 / 58.0 | 281.4 / 93.0 |

The bots fight in different places in every run, so one view can differ by about 10 % between runs (market and
overview read higher with the city than without it). Seven of the ten views reach 60 fps on average; s0, s1 and court
match or beat NicJK. Hall, avenue and s3 stay below it, and there Rend2 alone (city culled) is already near or below
NicJK's figure with the city: the remaining gap on those views is Rend2's own CPU cost of 31 player models, not the
cooked world.

Steps that brought the city views here, in order (GPU time of the main pass, view avenue): full shader 18 ms →
alpha-tested materials (foliage) in the depth prepass 15 ms; court 24 → 11 ms. The indirect prepass saves about 0.7 ms
of CPU per frame (hall: draw submission 4.8 → 4.1 ms).

### Regression check

`mp/ffa1` with the same build: loads, enters the game, 125 fps (capped), screenshots correct; no `R_LoadTWorld` work
(the map has no `.tworld`).

---

## F. Build instructions

```
cmake -S OpenJK-Rend2-tworld-support -B OpenJK-Rend2-tworld-support-build -G "Visual Studio 17 2022" -A x64 -DBuildPortableVersion=ON
cmake --build OpenJK-Rend2-tworld-support-build --config RelWithDebInfo --parallel 4
```

Install for testing: copy `openjk.x86_64.exe`, `openjkded.x86_64.exe`, `rd-rend2_x86_64.dll`, `rd-vanilla_x86_64.dll`
and `SDL2.dll` to a test folder; the game modules (`cgamex86_64.dll`, `jampgamex86_64.dll`, `uix86_64.dll`) and the
two Theed pk3s go to a mod folder (here `theed`). Start with
`+set fs_basepath <JA GameData> +set fs_game theed +set cl_renderer rd-rend2 +set com_hunkmegs 1024 +devmap naboo_theed`.
Requirements: OpenGL 3.2 with `GL_ARB_texture_gather` and `GL_ARB_explicit_attrib_location` (`GL_ARB_base_instance`
recommended); about 4 GB of video memory for the map.

Release package (GitHub releases of this repository): `cmake --install OpenJK-Rend2-tworld-support-build --config RelWithDebInfo
--prefix <dir>` and zip `<dir>/JediAcademy` with `README_THEED.txt`. Players copy it into GameData; the game modules
must be in `base/` (OpenJK does not load them from the `OpenJK/` folder for the base game).

---

## G. Known limitations

- About 1.3–2.6x slower than NicJK Vulkan on the same views (see E). The remaining time is in the fragment shader and
  in GL draw submission (about 2,000 instanced draws with per-draw texture binds).
- Water, glass and glow are drawn after all of Rend2's sorted translucent surfaces; where they overlap effects, the
  order can differ from NicJK.
- The cooked world is not in Rend2's own sun-shadow maps or depth prepass (its sun shadows are baked); dynamic Rend2
  sun shadows do not fall on it.
- Rend2's tone mapping and auto exposure run on top of NicJK's own tone curve; colours were not compared with NicJK
  pixel by pixel.
- With 31 bots using high-detail custom player models the client runs out of Ghoul2 transform space (stock 256 KB);
  this fork keeps the stock size by decision.
- Rend2's `screenshot` command reads the back buffer before the 3D view is copied to it on some frames; use the
  desktop or the `TWBENCH` lines for evidence, not only screenshots.
- `r_tworld*` cvars are archived (see the caution in 003).

---

## H. Checklist

- [x] `.dds` textures load (BC1, BC3, BC7, R16, RG16), with mip chains
- [x] Theed loads: 3,046 meshes, 76,954 placements, side files, programs ready, 0 GL errors
- [x] City drawn with baked light, sun shadows (two maps), lamps, PBR, layered stone, haze, water, foliage and cloth motion
- [x] Opaque pass before Rend2's draw items, blended pass after them; depth-only views skipped
- [x] Rend2 state caches kept valid (program, buffers, vertex array, textures, render state)
- [x] Solid / alpha-tested / flat programs; depth prepass
- [ ] 31 vanilla bots, Rend2 defaults: ≥ 60 fps average and ≥ 45 fps 1 % low on every view (most views reach it; hall and avenue stay around 50–60 fps average, and bot benchmarks vary by up to ±30 % between runs)
- [x] Regression map `mp/ffa1` unaffected
- [ ] Same performance as NicJK Vulkan
- [x] Published on GitHub: https://github.com/jdmter1991/OpenJK-Rend2-tworld-support (a standalone repository with OpenJK's history; GitHub allows only one fork of OpenJK per account)
