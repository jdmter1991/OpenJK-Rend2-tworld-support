/*
===========================================================================
tr_tworld.cpp -- cooked static world ("tworld") for Rend2

[THEED-OPENJK-003] Port of NicJK rd-vulkan/tr_tworld.cpp (Naboo Theed) to OpenJK's OpenGL 3.2 Rend2 renderer.

A map may ship maps/<name>.tworld next to its BSP: a table of unique meshes (up to three levels of detail each),
their per-material index ranges and a table of placements. The BSP keeps collision, entities and spawns; the
cooked world is only drawn, by this file, outside the BSP surface path. Naboo Theed's BSP holds collision brushes
and six sky faces and nothing else to draw.

Per view the placements are culled by grid cell and sphere, given a detail level by projected size (with
hysteresis), sorted near to far and grouped by (mesh level, material); each group is one instanced draw that reads
one 112-byte record per placement from a per-frame instance buffer. All meshes share one vertex buffer and one
index buffer (base vertex per mesh). The shading (glsl/tworld.glsl) is NicJK's, converted by
tools/theed/vk_to_gl_tworld.py: baked sun shadows, baked sky and bounce light, physically based materials,
layered stone, lamps, haze, water, foliage and cloth motion.

The culling, detail-level and file-loading code is kept as close to the NicJK original as possible so that later
changes there can be ported line by line. The GPU side (buffers, program, draws) is new.
===========================================================================
*/

#include "tr_local.h"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>

// CPU time of the cooked-world pass per section, summed between two statistics lines (r_tworldStats)
static double s_twTime[4];
static inline double TW_Now( void ) { return std::chrono::duration<double, std::milli>( std::chrono::steady_clock::now().time_since_epoch() ).count(); }

/*
Worker pool for the cooked world's per-frame CPU work (r_tworldThreads). A job set is a function and a job count;
the calling thread and the workers take job numbers from one counter until none are left, and the call returns when
every job has finished. Jobs write only their own output ranges, so the result does not depend on which thread ran
which job or in what order. Threads are started once (and again only when r_tworldThreads changes), nothing is
allocated per frame, and the pool stops before the renderer is unloaded (R_TWorldShutdownThreads).
*/
#define TW_MAX_THREADS	16
#define TW_CULL_JOBS	32		// culling jobs per view: several per thread, so threads that finish early take more
#define TW_STATE_UNKNOWN	0xFF	// lodState: no decision yet (the plain switch distances apply)
#define TW_STATE_SMALL		0xFE	// lodState: left out as too small
#define TW_FILL_JOBS	16		// instance-data jobs per pass at most (two per thread)

typedef void ( *twJobFunc_t )( void *ctx, int job );

static struct {
	std::thread					threads[TW_MAX_THREADS];
	int							numThreads;
	std::mutex					lock;
	std::condition_variable		wake, finished;
	unsigned					generation;		// bumped for every job set
	qboolean					quit;
	twJobFunc_t					func;
	void						*ctx;
	std::atomic<int>			numJobs;
	std::atomic<int>			nextJob;
	int							jobsDone;		// under lock
} s_twPool;

static void TW_PoolRunJobs( void ) {
	int done = 0, job;
	while ( ( job = s_twPool.nextJob.fetch_add( 1 ) ) < s_twPool.numJobs.load() ) {
		s_twPool.func( s_twPool.ctx, job );
		done++;
	}
	if ( done ) {
		std::lock_guard<std::mutex> g( s_twPool.lock );
		s_twPool.jobsDone += done;
		if ( s_twPool.jobsDone >= s_twPool.numJobs.load() )
			s_twPool.finished.notify_one();
	}
}

static void TW_PoolWorker( void ) {
	unsigned seen = 0;
	for ( ;; ) {
		{
			std::unique_lock<std::mutex> g( s_twPool.lock );
			s_twPool.wake.wait( g, [&] { return s_twPool.quit || s_twPool.generation != seen; } );
			if ( s_twPool.quit )
				return;
			seen = s_twPool.generation;
		}
		TW_PoolRunJobs();
	}
}

static void TW_PoolStop( void ) {
	int i;
	if ( !s_twPool.numThreads )
		return;
	{
		std::lock_guard<std::mutex> g( s_twPool.lock );
		s_twPool.quit = qtrue;
	}
	s_twPool.wake.notify_all();
	for ( i = 0; i < s_twPool.numThreads; i++ ) {
		if ( s_twPool.threads[i].joinable() )
			s_twPool.threads[i].join();
	}
	s_twPool.numThreads = 0;
	s_twPool.quit = qfalse;
}

// worker threads besides the calling one: n < 0 = automatic (hardware threads - 1, at most 7), 0 = none
static int TW_PoolResolve( int n ) {
	if ( n < 0 ) {
		const unsigned hw = std::thread::hardware_concurrency();
		n = hw > 1 ? (int)hw - 1 : 0;
		if ( n > 7 )
			n = 7;
	}
	return n > TW_MAX_THREADS ? TW_MAX_THREADS : n;
}

static void TW_PoolSize( int n ) {
	int i;
	n = TW_PoolResolve( n );
	if ( n == s_twPool.numThreads )
		return;
	TW_PoolStop();
	for ( i = 0; i < n; i++ ) {
		try {
			s_twPool.threads[i] = std::thread( TW_PoolWorker );
		} catch ( ... ) {
			break;			// could not start a thread: work with the ones there are
		}
		s_twPool.numThreads++;
	}
}

// runs func( ctx, 0 .. numJobs - 1 ) on the calling thread and the workers; returns when all have finished
static void TW_PoolRun( twJobFunc_t func, void *ctx, int numJobs ) {
	int i;
	if ( numJobs <= 0 )
		return;
	if ( !s_twPool.numThreads || numJobs == 1 ) {
		for ( i = 0; i < numJobs; i++ )
			func( ctx, i );
		return;
	}
	{
		std::lock_guard<std::mutex> g( s_twPool.lock );
		s_twPool.func = func;
		s_twPool.ctx = ctx;
		s_twPool.numJobs.store( numJobs );
		s_twPool.nextJob.store( 0 );
		s_twPool.jobsDone = 0;
		s_twPool.generation++;
	}
	s_twPool.wake.notify_all();
	TW_PoolRunJobs();
	std::unique_lock<std::mutex> g( s_twPool.lock );
	s_twPool.finished.wait( g, [] { return s_twPool.jobsDone >= s_twPool.numJobs.load(); } );
}

static void TW_CheckFree( void );
static void TW_FreeGL( void );

// stop the workers and free the GL objects before the renderer is unloaded (RE_Shutdown)
void R_TWorldShutdown( void ) {
	TW_PoolStop();
	TW_CheckFree();
	TW_FreeGL();
}

#define TWORLD_MAGIC	"TWLD"
#define TWORLD_VERSION	2
#define TWORLD_MAX_LODS	3

#pragma pack(push, 1)
typedef struct {
	char		magic[4];
	uint32_t	version;
	uint32_t	numMaterials;
	uint32_t	numMeshes;
	uint32_t	numSubmeshes;
	uint32_t	numInstances;
	uint32_t	numVerts;
	uint32_t	numIndexes;
	float		mins[3];
	float		maxs[3];
	float		unitsPerMetre;
	float		sunDir[3];		// unit vector pointing towards the sun
	float		sunColor[3];
	float		ambientColor[3];
	uint32_t	reserved[4];
} twHeader_t;				// 112 bytes

typedef struct {
	char		shader[64];
	float		tint[3];
	uint32_t	flags;			// TWMAT_*
} twMaterial_t;				// 80 bytes

#define TW_GI_CELL		96.0f
#define TW_GI_SLOT		160.0f
#define TW_GI_EMPTY		-32768

#define TWMAT_BLEND		1		// drawn in the blended pass
// flags bits 1-3: animation (0 none, 1 water ripples, 2 vegetation sway, 3 cloth); the instanced path only.
// flags bits 8-15: opacity * 255 (0 = opaque); bits 16-31: detail texture repeats per unit of UV (0 = none).
// The detail texture is the image of the material shader's second stage.

typedef struct {
	uint32_t	firstVert, numVerts;
	uint32_t	firstIndex, numIndexes;
	uint32_t	numLods;
	uint32_t	lodFirstSub[TWORLD_MAX_LODS];
	uint32_t	lodNumSubs[TWORLD_MAX_LODS];
	float		center[3];
	float		radius;
} twMesh_t;					// 60 bytes

typedef struct {
	uint32_t	material;
	uint32_t	firstIndex;		// relative to the mesh's first index
	uint32_t	numIndexes;
	uint32_t	reserved;
} twSubmesh_t;				// 16 bytes

typedef struct {
	uint32_t	mesh;
	float		m[12];			// row-major 3x4: world = m * (x, y, z, 1)
	float		center[3];		// world-space bounding sphere
	float		radius;
} twInstance_t;				// 68 bytes

typedef struct {
	float		xyz[3];
	float		normal[3];
	float		st[2];
} twVertex_t;				// 32 bytes
#pragma pack(pop)

typedef struct {
	shader_t		*shader;
	int				tintIndex;		// index into tworld_t::tints
	int				pass;			// 0 opaque, 1 blended
	float			texNoScale;		// 1 = base texture is a pre-compressed image without the upload light scale
	struct {
		uint32_t	numIndexes;		// of this material range
		uint32_t	indexOffset;	// first index in the shared index buffer
		uint32_t	baseVertex;		// the mesh's first vertex in the shared vertex buffer
		uint32_t	numVerts;
	} surf;
} tworldSub_t;

typedef struct {
	int				numLods;
	int				lodFirstSub[TWORLD_MAX_LODS];
	int				lodNumSubs[TWORLD_MAX_LODS];
	int				lodPassMask[TWORLD_MAX_LODS];	// bit 0: has opaque ranges, bit 1: has blended ranges
	float			zmin, zmax;		// vertical extent in mesh space (animation reference heights)
	float			clothTop;		// cloth: top of the cloth parts (mesh space)
	float			clothPin;		// cloth: height where a still part (metal bar, frame) holds it, -1e9 = hangs free
} tworldMesh_t;

typedef struct {
	int				mesh;
	float			matrix[16];		// column-major model matrix
	vec3_t			center;
	float			radius;
} tworldInst_t;

typedef struct twCell_s {
	vec3_t	center;
	float	radius;			// bounding sphere of the placements' spheres
	float	maxInstRadius;
	int		first, count;	// range in cellOrder
} twCell_t;

#define TW_SMALL_RADIUS		160.0f		// placements up to this radius go to the fine grid
#define TW_CELL_SMALL		1024.0f
#define TW_CELL_LARGE		8192.0f

typedef struct tworld_s {
	surfaceType_t	surfaceType;	// SF_TWORLD, must be first: the opaque pass
	surfaceType_t	blendSurfaceType;	// SF_TWORLD again: the blended pass
	shader_t		*blendSortShader;	// a blended material's shader, used only to sort the blended pass

	int				numMeshes, numSubs, numInstances;
	tworldMesh_t	*meshes;
	tworldSub_t		*subs;
	tworldInst_t	*instances;

	vec3_t			mins, maxs;
	int				numVerts, numIndexes;

	int				numTints;
	vec3_t			*tints;			// one per material
	float			*alphas;		// one per material: opacity for the instanced path
	float			*details;		// one per material: detail repeats per unit of UV, 0 = none
	byte			*anims;			// one per material: animation type

	// instanced path, per-frame scratch
	int				*visInst;		// visible placement indexes
	int				*visAllInst;	// placements that passed the view tests this view (both passes), and their detail levels
	byte			*visAllLod;
	int				numVisAll;
	uint32_t		*visKey;		// distance bucket of each tested placement, then scratch for the sort
	int				*sortInst;
	int				*visAllMesh, *sortMesh;	// mesh of each tested placement
	byte			*sortLod;
	// LOD hysteresis (r_tworldLodHysteresis): each placement's last decision in the player's view, TW_STATE_UNKNOWN
	// before the first one; read by every view, written only by the player's view
	byte			*lodState;
	int				*drawList;		// submeshes with something to draw in this pass, nearest first
	struct twCullRec_s	*cullRecs;	// one compact record per placement, in cell order
	// the culling split into jobs (r_tworldThreads): job j tests cells cullJobFirst[j] .. cullJobFirst[j + 1] - 1 and
	// writes its placements at the first record index of its cells; the sort reads the jobs' results in job order
	int				numCullJobs;
	int				cullJobFirst[TW_CULL_JOBS + 1];
	int				cullJobBase[TW_CULL_JOBS], cullJobCount[TW_CULL_JOBS], cullJobSmall[TW_CULL_JOBS], cullJobSwitch[TW_CULL_JOBS];
	int				*fillCount;		// TW_FILL_JOBS rows of numSubs + 1: records per job and material range, then each job's first position
	// interior visibility (maps/<name>.tportal): an axis-aligned interior box and the openings out of it
	qboolean		hasPortal;
	vec3_t			portalMins, portalMaxs;
	int				numPortals;
	float			portals[256][6];	// axis (0 = plane x, 1 = plane y), plane position, centre along the other axis, centre z, half width, half height

	// placements grouped into cells of a grid, small ones and large ones separately, so that whole cells can be
	// rejected by the view frustum and, for small placements, by distance
	struct twCell_s	*cells;
	int				numCells;
	int				*cellOrder;		// placement indexes, cell after cell
	byte			*visLod;
	int				*batchCount, *batchStart, *batchCursor;	// per submesh
	int				*subOrder;		// submesh indexes sorted by shader
	vec3_t			sunDir, sunColor, ambientColor;
	vec3_t			skyZenith, skyHorizon;	// display-space sky colours for water reflections
	float			metresPerUnit;
	float			originM[2];			// source-scene x, y (metres) of the world origin, for world-projected textures

	// physically based path: optional per-material maps and values (maps/<name>.tpbr)
	image_t			**pbrImages;		// normal map per material, or NULL
	float			*pbrScales;			// normal map repeats per unit of UV
	float			*pbrPacks;			// roughness * 255 + 256 * metallic * 255 + 65536 * flags
	image_t			**tileImages;		// tiling colour layer per material, or NULL
	float			*tilePacks;			// 2 * repeats in U + 1024 * repeats in V
	// layered stone (maps/<name>.tlayer): materials whose colour the shader computes from the source's own formula
	int				numLayers;
	struct twLayer_s	*layers;
	int				*layerOf;			// per material: layer index + 1, 0 = none
	int				numPbrMaps;

	// sky occlusion per placement (maps/<name>.tsky): 0 = open sky .. 255 = enclosed; NULL without the file
	byte			*skyOcc;
	byte			*giInst;		// baked sky and bounce light per placement (maps/<name>.tgi), 4 bytes each, or NULL
	// repeated meshes (maps/<name>.tgix): light per vertex of every placement, as a texture the vertex shader reads
	image_t			*giXImage;
	int				*giXBase;		// per placement: its first sample, -1 = none
	vec3_t			giSun;			// the source sun's light on a surface facing it, in the bake's units
	// the source sky for reflections (maps/<name>.tenv), in the same units: colour at the horizon, at envSky[9] of the
	// way up (as the sine of the height) and straight up
	float			envSky[10];
	float			fogBoxHalfM;	// source fog box half size in x and y (metres, centred on the scene origin), 0 = none
	qboolean		hasEnv;
	// light for models: the baked light of upward-facing vertices on a grid, up to four heights per cell
	short			*giGridZ;		// height slot (world z / TW_GI_SLOT), TW_GI_EMPTY = unused
	byte			*giGridRGB;		// 255 * sqrt( light / 2 )
	int				giGridW, giGridH;

	// local lights (maps/<name>.tlights): lamps that light their surroundings
	int				numLights;
	float			*lights;			// 8 floats each: position, radius, colour (already times intensity), unused
	// every lamp at any distance (maps/<name>.tlampocc + rows below the sun map in <name>_shadow.dds, made by
	// tools/bake_lamp_occlusion.py): each placement lists the lamps that reach it (8 indices + 1, two per float);
	// the shader tests each against the lamp's baked occlusion map. 0 = not available (the four nearest lamps are used)
	int				lampSunHeight;		// texel row where the lamp rows start = height of the sun map
	int				lampTileRow;		// texel row of the first occlusion tile
	float			(*instLamps)[4];

	// baked sun shadow map (maps/<name>_shadow.dds + maps/<name>.tshadow), NULL when the map has none
	image_t			*shadowImage;
	// finer map over the central area (maps/<name>_shadow2.dds + .tshadow2): same axes and depth as the main map
	image_t			*shadow2Image;
	float			shadow2[5];			// origin in main-map texels (x, y), texels per main texel, width, height
	qboolean		shadow2Cover;		// its texels also say how much of them the caster covers
	float			shadowRow[3][4];	// world -> texel x, texel y, depth 0..1
	float			shadowTexel;		// world units per texel
	float			shadowRange;		// world units covered by depth 0..1
	int				shadowLowW, shadowLowH;
	float			shadowLowScale[2];	// full-size texels per texel of the reduced copy
	uint16_t		*shadowLow;			// reduced copy for CPU lookups

	// statistics of the last view drawn
	int				c_instances, c_draws, c_indexes, c_small, c_lod[TWORLD_MAX_LODS], c_uboFail;
	int				c_lodSwitch, c_lodSwitchSum, c_lodSwitchFrames;	// placements that changed level or size-culling in the player's view
	int				lastStatsTime;
} tworld_t;

static tworld_t	*s_tworld;
static cvar_t	*r_tworld;
static cvar_t	*r_tworldStats;
static cvar_t	*r_tworldCullSize;
static cvar_t	*r_tworldLodSize1;
static cvar_t	*r_tworldLodSize2;
static cvar_t	*r_tworldLodMinDist;
static cvar_t	*r_tworldLodHysteresis;
static cvar_t	*r_tworldLodDebug;
static cvar_t	*r_tworldShadowFineLod;
static cvar_t	*r_tworldLight;
static cvar_t	*r_tworldInstancing;
static cvar_t	*r_tworldThreads;
static cvar_t	*r_tworldThreadsCheck;
static cvar_t	*r_tworldShadows;
static cvar_t	*r_tworldShadowOffset;
static cvar_t	*r_tworldShadowBias;
static cvar_t	*r_tworldWaterBump;
static cvar_t	*r_tworldPBR;
static cvar_t	*r_tworldFoliageLight;
static cvar_t	*r_tworldHaze;
static cvar_t	*r_tworldHazeBox;
static cvar_t	*r_tworldLamps;
static cvar_t	*r_tworldLampDebug;
static cvar_t	*r_tworldLampDistance;
static cvar_t	*r_tworldIndoor;
static cvar_t	*r_tworldAO;
static cvar_t	*r_tworldSourceLight;
static cvar_t	*r_tworldLayered;
static cvar_t	*r_tworldView;
static cvar_t	*r_tworldLogView;
static cvar_t	*r_tworldBloom;
static cvar_t	*r_tworldShadowDetail;
static cvar_t	*r_tworldSkyMirror;
static cvar_t	*r_tworldPortal;
static cvar_t	*r_tworldBench;

/*
=============================================================================

GL objects of the cooked world (Rend2). Everything here is owned by this file; Rend2's own state caches are kept
valid by restoring what it tracks (program, array buffer, uniform buffer, vertex array) after every use.

=============================================================================
*/
#include "glsl_shaders.h"		// fallback_tworldProgram (glsl/tworld.glsl, made by tools/theed/vk_to_gl_tworld.py)

#ifndef TW_DEFER_OPAQUE_DEFAULT
#define TW_DEFER_OPAQUE_DEFAULT	"0"
#endif
#define TW_UBO_TWORLD	13		// uniform block bindings, above the ones Rend2 uses (UNIFORM_BLOCK_COUNT)
#define TW_UBO_ENTITY	14
#define TW_UBO_LAYERED	15
#define TW_VERTEX_BYTES	36		// position + openness (4 floats), normal (2_10_10_10), two UV sets (4 floats)

typedef void ( APIENTRYP twMultiDrawIndirect_t )( GLenum mode, GLenum type, const void *indirect, GLsizei drawcount, GLsizei stride );
typedef struct {
	GLuint	count, instanceCount, firstIndex;
	GLint	baseVertex;
	GLuint	baseInstance;
} twDrawCmd_t;					// glMultiDrawElementsIndirect's command, 20 bytes

typedef void ( APIENTRYP twDrawBaseInstance_t )( GLenum mode, GLsizei count, GLenum type, const void *indices, GLsizei instancecount, GLint basevertex, GLuint baseinstance );

struct twProg_s {
	GLuint		program, vs, fs;
	GLint		locMvp, locAlphaFunc, locAlphaValue;
};

static struct {
	qboolean		tried;			// the program was built (or failed) for this GL context
	struct twProg_s	prog[4];		// 0: no alpha test (no discard: early depth test), 1: alpha-tested, 2: depth only (flat), 3: depth only with the alpha test
	GLuint			program;		// prog[0].program: non-zero once the shaders are ready
	GLuint			vao, vbo, ibo;	// all meshes in one vertex and one index buffer
	GLuint			instBuf, ubo;
	size_t			instCap, uboCap;
	GLint			uboAlign;
	twDrawBaseInstance_t	drawBaseInstance;	// GL_ARB_base_instance; NULL: the instance attributes move per draw
	twMultiDrawIndirect_t	multiDrawIndirect;	// GL_ARB_multi_draw_indirect (with base instance): the depth prepass of
												// solid materials in a few calls; NULL: one draw each
	GLuint			indirectBuf;
	twDrawCmd_t		*cmds;
	int				cmdCap;
	byte			*instScratch;	// this pass's instance records, written by the fill jobs, then uploaded
	byte			*meshScratch;	// load time: one mesh's vertices
	size_t			instScratchCap;
	qboolean		blendPending;	// the blended pass waits for the end of the view's sorted draws
	qboolean		opaquePending;	// the opaque pass too (r_tworldDeferOpaque)
	GLint			prevVao;		// the vertex array to return to (read from GL: tr.globalVao is cleared when the
									// renderer restarts for a map while its vertex array stays bound)
} s_twGL;

// binds our vertex array and remembers the one that was bound
static void TW_BindOwnVao( void )
{
	s_twGL.prevVao = 0;
	qglGetIntegerv( GL_VERTEX_ARRAY_BINDING, &s_twGL.prevVao );
	qglBindVertexArray( s_twGL.vao );
}

static GLuint TW_CompileShader( GLenum type, const char *src, int firstLine, const char *what, const char *defines )
{
	char		line[32];
	const GLchar *srcs[4];
	GLint		ok = 0;
	GLuint		sh = qglCreateShader( type );

	Com_sprintf( line, sizeof( line ), "#line %d\n", firstLine );
	srcs[0] = "#version 150 core\n"
			  "#extension GL_ARB_explicit_attrib_location : require\n"
			  "#extension GL_ARB_texture_gather : require\n";
	srcs[1] = defines;
	srcs[2] = line;
	srcs[3] = src;
	qglShaderSource( sh, 4, srcs, NULL );
	qglCompileShader( sh );
	qglGetShaderiv( sh, GL_COMPILE_STATUS, &ok );
	if ( !ok ) {
		static char log[8192];
		log[0] = 0;
		qglGetShaderInfoLog( sh, sizeof( log ), NULL, log );
		ri.Printf( PRINT_WARNING, "R_LoadTWorld: the cooked-world %s shader does not compile:\n%s\n", what, log );
		qglDeleteShader( sh );
		return 0;
	}
	return sh;
}

static void TW_FreeProgram( struct twProg_s *pr )
{
	if ( pr->program ) qglDeleteProgram( pr->program );
	if ( pr->vs ) qglDeleteShader( pr->vs );
	if ( pr->fs ) qglDeleteShader( pr->fs );
	Com_Memset( pr, 0, sizeof( *pr ) );
}

static qboolean TW_BuildOne( struct twProg_s *pr, const char *vsrc, int vline, const char *fsrc, int fline, const char *defines )
{
	static const char *samplers[7] = { "texture0", "texture1", "texture2", "texture3", "texture4", "texture5", "texture6" };
	GLint ok = 0;
	int i;

	pr->vs = TW_CompileShader( GL_VERTEX_SHADER, vsrc, vline, "vertex", defines );
	pr->fs = pr->vs ? TW_CompileShader( GL_FRAGMENT_SHADER, fsrc, fline, "fragment", defines ) : 0;
	if ( !pr->fs ) {
		TW_FreeProgram( pr );
		return qfalse;
	}
	pr->program = qglCreateProgram();
	qglAttachShader( pr->program, pr->vs );
	qglAttachShader( pr->program, pr->fs );
	qglLinkProgram( pr->program );
	qglGetProgramiv( pr->program, GL_LINK_STATUS, &ok );
	if ( !ok ) {
		static char log[8192];
		log[0] = 0;
		qglGetProgramInfoLog( pr->program, sizeof( log ), NULL, log );
		ri.Printf( PRINT_WARNING, "R_LoadTWorld: the cooked-world program does not link:\n%s\n", log );
		TW_FreeProgram( pr );
		return qfalse;
	}
	qglUseProgram( pr->program );
	for ( i = 0; i < 7; i++ ) {
		const GLint loc = qglGetUniformLocation( pr->program, samplers[i] );
		if ( loc >= 0 )
			qglUniform1i( loc, (GLint)i );		// texture N on unit N
	}
	{
		const GLuint bT = qglGetUniformBlockIndex( pr->program, "TWorld" );
		const GLuint bE = qglGetUniformBlockIndex( pr->program, "Entity" );
		const GLuint bL = qglGetUniformBlockIndex( pr->program, "Layered" );
		if ( bT != GL_INVALID_INDEX ) qglUniformBlockBinding( pr->program, bT, TW_UBO_TWORLD );
		if ( bE != GL_INVALID_INDEX ) qglUniformBlockBinding( pr->program, bE, TW_UBO_ENTITY );
		if ( bL != GL_INVALID_INDEX ) qglUniformBlockBinding( pr->program, bL, TW_UBO_LAYERED );
	}
	pr->locMvp = qglGetUniformLocation( pr->program, "mvp" );
	pr->locAlphaFunc = qglGetUniformLocation( pr->program, "alpha_test_func" );
	pr->locAlphaValue = qglGetUniformLocation( pr->program, "alpha_test_value" );
	qglUseProgram( 0 );
	glState.currentProgram = NULL;
	return qtrue;
}

// builds the programs once per GL context; qfalse when this driver cannot run them
static qboolean TW_BuildProgram( void )
{
	const GPUProgramDesc *desc = &fallback_tworldProgram;
	const char *vsrc = NULL, *fsrc = NULL;
	int vline = 1, fline = 1;
	size_t i;

	if ( s_twGL.tried )
		return (qboolean)( s_twGL.program != 0 );
	s_twGL.tried = qtrue;

	if ( !Q_stristr( glConfigExt.originalExtensionString, "GL_ARB_texture_gather" )
		|| !Q_stristr( glConfigExt.originalExtensionString, "GL_ARB_explicit_attrib_location" ) ) {
		ri.Printf( PRINT_WARNING, "R_LoadTWorld: the cooked world needs GL_ARB_texture_gather and GL_ARB_explicit_attrib_location\n" );
		return qfalse;
	}
	for ( i = 0; i < desc->numShaders; i++ ) {
		if ( desc->shaders[i].type == GPUSHADER_VERTEX ) { vsrc = desc->shaders[i].source; vline = desc->shaders[i].firstLineNumber; }
		if ( desc->shaders[i].type == GPUSHADER_FRAGMENT ) { fsrc = desc->shaders[i].source; fline = desc->shaders[i].firstLineNumber; }
	}
	if ( !vsrc || !fsrc )
		return qfalse;
	// two variants, as NicJK's Vulkan pipelines get from a specialization constant: without the alpha test the
	// fragment shader has no discard, and the GPU rejects hidden pixels before running it
	if ( !TW_BuildOne( &s_twGL.prog[0], vsrc, vline, fsrc, fline, "" )
		|| !TW_BuildOne( &s_twGL.prog[1], vsrc, vline, fsrc, fline, "#define TW_ALPHA_TEST\n" ) ) {
		TW_FreeProgram( &s_twGL.prog[0] );
		TW_FreeProgram( &s_twGL.prog[1] );
		return qfalse;
	}
	s_twGL.program = s_twGL.prog[0].program;
	// profiling variant (r_tworldDebugFlat 1): every pixel a constant colour, the fragment work left out
	TW_BuildOne( &s_twGL.prog[2], vsrc, vline, fsrc, fline, "#define TW_FLAT\n" );
	// depth prepass of alpha-tested materials (foliage): the alpha test and nothing else
	TW_BuildOne( &s_twGL.prog[3], vsrc, vline, fsrc, fline, "#define TW_FLAT\n#define TW_ALPHA_TEST\n" );

	qglGetIntegerv( GL_UNIFORM_BUFFER_OFFSET_ALIGNMENT, &s_twGL.uboAlign );
	if ( s_twGL.uboAlign < 16 )
		s_twGL.uboAlign = 256;
	if ( Q_stristr( glConfigExt.originalExtensionString, "GL_ARB_base_instance" ) )
		s_twGL.drawBaseInstance = (twDrawBaseInstance_t)ri.GL_GetProcAddress( "glDrawElementsInstancedBaseVertexBaseInstance" );
	if ( s_twGL.drawBaseInstance && Q_stristr( glConfigExt.originalExtensionString, "GL_ARB_multi_draw_indirect" ) )
		s_twGL.multiDrawIndirect = (twMultiDrawIndirect_t)ri.GL_GetProcAddress( "glMultiDrawElementsIndirect" );
	ri.Printf( PRINT_ALL, "R_LoadTWorld: cooked-world programs ready (%s%s)\n", s_twGL.drawBaseInstance ? "base instance" : "instance attributes per draw",
		s_twGL.multiDrawIndirect ? ", indirect prepass" : "" );
	return qtrue;
}

// the instance attributes (locations 3 .. 9) at a record offset in the instance buffer; the buffer must be bound
static void TW_PointInstanceAttribs( size_t byteOffset )
{
	int a;
	for ( a = 0; a < 7; a++ )
		qglVertexAttribPointer( 3 + a, 4, GL_FLOAT, GL_FALSE, 112, BUFFER_OFFSET( byteOffset + a * 16 ) );
}

static void TW_FreeGL( void )
{
	if ( s_twGL.vao ) qglDeleteVertexArrays( 1, &s_twGL.vao );
	if ( s_twGL.vbo ) qglDeleteBuffers( 1, &s_twGL.vbo );
	if ( s_twGL.ibo ) qglDeleteBuffers( 1, &s_twGL.ibo );
	if ( s_twGL.instBuf ) qglDeleteBuffers( 1, &s_twGL.instBuf );
	if ( s_twGL.ubo ) qglDeleteBuffers( 1, &s_twGL.ubo );
	if ( s_twGL.indirectBuf ) qglDeleteBuffers( 1, &s_twGL.indirectBuf );
	if ( s_twGL.cmds ) Z_Free( s_twGL.cmds );
	TW_FreeProgram( &s_twGL.prog[0] );
	TW_FreeProgram( &s_twGL.prog[1] );
	TW_FreeProgram( &s_twGL.prog[2] );
	TW_FreeProgram( &s_twGL.prog[3] );
	if ( s_twGL.instScratch )
		Z_Free( s_twGL.instScratch );
	Com_Memset( &s_twGL, 0, sizeof( s_twGL ) );
	s_tworld = NULL;
}

qboolean R_TWorldActive( void )
{
	return (qboolean)( s_tworld != NULL );
}


static const int64_t		*s_cellKeys;
static int TW_CompareCellKeys( const void *a, const void *b )
{
	const int64_t ka = s_cellKeys[*(const int *)a], kb = s_cellKeys[*(const int *)b];
	if ( ka != kb )
		return ( ka < kb ) ? -1 : 1;
	return *(const int *)a - *(const int *)b;
}

/*
=================
TW_BuildCells

Sorts the placements by (size class, grid cell) and records each cell's bounding sphere.
=================
*/
typedef struct twCullRec_s {
	vec3_t	center;
	float	radius;
	int		inst;
	short	numLods;
	short	pad;
	int		mesh;
} twCullRec_t;				// 28 bytes

static void TW_BuildCells( tworld_t *tw )
{
	const int n = tw->numInstances;
	int64_t *keys;
	int i, numCells = 0, c = -1;

	tw->cellOrder = (int *)ri.Hunk_Alloc( sizeof( int ) * ( n + 1 ), h_low );
	if ( !n )
		return;
	keys = (int64_t *)Z_Malloc( sizeof( int64_t ) * n, TAG_TEMP_WORKSPACE, qtrue );
	for ( i = 0; i < n; i++ ) {
		const tworldInst_t *in = &tw->instances[i];
		const int isSmall = ( in->radius <= TW_SMALL_RADIUS ) ? 1 : 0;
		const float cs = isSmall ? TW_CELL_SMALL : TW_CELL_LARGE;
		const int64_t cx = (int64_t)floorf( in->center[0] / cs ) + 100000, cy = (int64_t)floorf( in->center[1] / cs ) + 100000;
		keys[i] = ( (int64_t)isSmall << 40 ) | ( cx << 20 ) | cy;
		tw->cellOrder[i] = i;
	}
	s_cellKeys = keys;
	qsort( tw->cellOrder, n, sizeof( int ), TW_CompareCellKeys );
	for ( i = 0; i < n; i++ ) {
		if ( i == 0 || keys[tw->cellOrder[i]] != keys[tw->cellOrder[i - 1]] )
			numCells++;
	}
	tw->cells = (twCell_t *)ri.Hunk_Alloc( sizeof( twCell_t ) * numCells, h_low );
	tw->numCells = numCells;
	for ( i = 0; i < n; i++ ) {
		if ( i == 0 || keys[tw->cellOrder[i]] != keys[tw->cellOrder[i - 1]] ) {
			c++;
			tw->cells[c].first = i;
		}
		tw->cells[c].count++;
	}
	for ( c = 0; c < numCells; c++ ) {
		twCell_t *cell = &tw->cells[c];
		vec3_t mins, maxs;
		ClearBounds( mins, maxs );
		for ( i = 0; i < cell->count; i++ ) {
			const tworldInst_t *in = &tw->instances[tw->cellOrder[cell->first + i]];
			AddPointToBounds( in->center, mins, maxs );
			if ( in->radius > cell->maxInstRadius )
				cell->maxInstRadius = in->radius;
		}
		VectorAdd( mins, maxs, cell->center );
		VectorScale( cell->center, 0.5f, cell->center );
		cell->radius = Distance( maxs, cell->center ) + cell->maxInstRadius;
	}
	Z_Free( keys );
	tw->cullRecs = (twCullRec_t *)ri.Hunk_Alloc( sizeof( twCullRec_t ) * ( n + 1 ), h_low );
	for ( i = 0; i < n; i++ ) {
		const tworldInst_t *in = &tw->instances[tw->cellOrder[i]];
		VectorCopy( in->center, tw->cullRecs[i].center );
		tw->cullRecs[i].radius = in->radius;
		tw->cullRecs[i].inst = tw->cellOrder[i];
		tw->cullRecs[i].numLods = (short)tw->meshes[in->mesh].numLods;
		tw->cullRecs[i].mesh = in->mesh;
		{
			// solid = every material of the full-detail level is static and opaque (stone, wood, metal): such a
			// mesh keeps its full detail up to r_tworldLodMinDist however small it is
			const tworldMesh_t *cm = &tw->meshes[in->mesh];
			int sj, solid = 1;
			for ( sj = 0; sj < cm->lodNumSubs[0]; sj++ ) {
				const tworldSub_t *cs = &tw->subs[cm->lodFirstSub[0] + sj];
				const shaderStage_t *st0 = cs->shader ? cs->shader->stages[0] : NULL;
				if ( tw->anims[cs->tintIndex] != 0 || cs->pass != 0 || ( st0 && st0->alphaTestType != ALPHA_TEST_NONE ) )
					solid = 0;
			}
			tw->cullRecs[i].pad = (short)solid;
		}
	}
	{
		// culling jobs: runs of whole cells with about the same number of placements each
		int job = 0, acc = 0;
		const int per = ( n + TW_CULL_JOBS - 1 ) / TW_CULL_JOBS;
		tw->cullJobFirst[0] = 0;
		for ( c = 0; c < numCells - 1 && job < TW_CULL_JOBS - 1; c++ ) {
			acc += tw->cells[c].count;
			if ( acc >= per * ( job + 1 ) )
				tw->cullJobFirst[++job] = c + 1;
		}
		tw->numCullJobs = job + 1;
		tw->cullJobFirst[tw->numCullJobs] = numCells;
		for ( job = 0; job < tw->numCullJobs; job++ )
			tw->cullJobBase[job] = tw->cells[tw->cullJobFirst[job]].first;
	}
	ri.Printf( PRINT_ALL, "R_LoadTWorld: %i placements in %i culling cells, %i culling jobs\n", n, numCells, tw->numCullJobs );
}

static const tworldSub_t *s_sortSubs;
static int TW_CompareSubs( const void *a, const void *b )
{
	const shader_t *sa = s_sortSubs[*(const int *)a].shader, *sb = s_sortSubs[*(const int *)b].shader;
	if ( sa != sb )
		return ( sa < sb ) ? -1 : 1;
	return *(const int *)a - *(const int *)b;
}

#pragma pack(push, 1)
typedef struct {
	char		magic[4];		// "TSHD"
	uint32_t	version;		// 1
	uint32_t	width, height;	// of the full-size map in the .dds
	uint32_t	lowWidth, lowHeight;
	float		row[3][4];
	float		texelUnits, depthRange, lowScaleX, lowScaleY;
} twShadowHeader_t;				// 88 bytes, followed by lowWidth * lowHeight uint16 depths
#pragma pack(pop)

/*
=================
R_LoadTWorldShadow

Optional baked sun shadows: a 16-bit depth map seen from the sun (tools: bake_sun_shadow.py) and a small file
with the world -> map transform plus a reduced copy of the map for CPU lookups.
=================
*/
static void R_LoadTWorldShadow( tworld_t *tw, const char *bspName )
{
	char	name[MAX_QPATH], imgName[MAX_QPATH];
	byte	*buffer = NULL;
	long	len;
	const twShadowHeader_t *h;
	image_t	*image;
	size_t	lowBytes;

	COM_StripExtension( bspName, name, sizeof( name ) );
	Q_strncpyz( imgName, name, sizeof( imgName ) );
	Q_strcat( name, sizeof( name ), ".tshadow" );
	Q_strcat( imgName, sizeof( imgName ), "_shadow" );

	len = ri.FS_ReadFile( name, (void **)&buffer );
	if ( len <= 0 || !buffer )
		return;

	h = (const twShadowHeader_t *)buffer;
	if ( len < (long)sizeof( *h ) || memcmp( h->magic, "TSHD", 4 ) || h->version != 1
		|| h->lowWidth < 1 || h->lowHeight < 1 || h->lowWidth > 4096 || h->lowHeight > 4096
		|| (size_t)len != sizeof( *h ) + (size_t)h->lowWidth * h->lowHeight * 2 ) {
		ri.Printf( PRINT_WARNING, "R_LoadTWorldShadow: %s: bad file\n", name );
		ri.FS_FreeFile( buffer );
		return;
	}

	image = R_FindImageFile( imgName, IMGTYPE_COLORALPHA, IMGFLAG_CLAMPTOEDGE | IMGFLAG_NO_COMPRESSION | IMGFLAG_NOLIGHTSCALE );
	if ( !image || image->internalFormat != GL_R16
		|| image->width != (int)h->width || image->height < (int)h->height ) {		// taller: lamp rows below the sun map
		ri.Printf( PRINT_WARNING, "R_LoadTWorldShadow: %s.dds is missing, not R16 or not the size the .tshadow file names\n", imgName );
		ri.FS_FreeFile( buffer );
		return;
	}

	Com_Memcpy( tw->shadowRow, h->row, sizeof( tw->shadowRow ) );
	tw->shadowTexel = h->texelUnits;
	tw->shadowRange = h->depthRange;
	tw->shadowLowW = (int)h->lowWidth;
	tw->shadowLowH = (int)h->lowHeight;
	tw->shadowLowScale[0] = h->lowScaleX;
	tw->shadowLowScale[1] = h->lowScaleY;
	lowBytes = (size_t)h->lowWidth * h->lowHeight * 2;
	tw->shadowLow = (uint16_t *)ri.Hunk_Alloc( (int)lowBytes, h_low );
	Com_Memcpy( tw->shadowLow, h + 1, lowBytes );
	tw->shadowImage = image;
	{
		// "TSH2", version 1, width, height, then origin x, origin y (main-map texels), scale, unused
		char n2[MAX_QPATH], i2[MAX_QPATH];
		byte *b2 = NULL;
		long l2;
		COM_StripExtension( bspName, n2, sizeof( n2 ) );
		Q_strncpyz( i2, n2, sizeof( i2 ) );
		Q_strcat( n2, sizeof( n2 ), ".tshadow2" );
		Q_strcat( i2, sizeof( i2 ), "_shadow2" );
		l2 = ( qtrue ) ? ri.FS_ReadFile( n2, (void **)&b2 ) : 0;
		if ( l2 >= 32 && b2 && !memcmp( b2, "TSH2", 4 ) && ( (const uint32_t *)b2 )[1] == 1 ) {
			const uint32_t w2 = ( (const uint32_t *)b2 )[2], h2 = ( (const uint32_t *)b2 )[3];
			const float *p2 = (const float *)( b2 + 16 );
			image_t *im2 = R_FindImageFile( i2, IMGTYPE_COLORALPHA, IMGFLAG_CLAMPTOEDGE | IMGFLAG_NO_COMPRESSION | IMGFLAG_NOLIGHTSCALE );
			// one value per texel (depth) or two (depth, and how much of the texel its caster covers: tools/shadow_raster.cpp)
			if ( im2 && ( im2->internalFormat == GL_R16 || im2->internalFormat == GL_RG16 ) && im2->width == (int)w2 && im2->height == (int)h2 && p2[2] >= 1.0f ) {
				tw->shadow2Image = im2;
				tw->shadow2Cover = ( im2->internalFormat == GL_RG16 ) ? qtrue : qfalse;
				tw->shadow2[0] = p2[0]; tw->shadow2[1] = p2[1]; tw->shadow2[2] = p2[2]; tw->shadow2[3] = (float)w2; tw->shadow2[4] = (float)h2;
				ri.Printf( PRINT_ALL, "R_LoadTWorldShadow: %s: finer map %u x %u, %.2f units per texel\n", i2, w2, h2, h->texelUnits / p2[2] );
			} else {
				ri.Printf( PRINT_WARNING, "R_LoadTWorldShadow: %s.dds is missing, not R16 or not the size its .tshadow2 file names\n", i2 );
			}
		}
		if ( b2 )
			ri.FS_FreeFile( b2 );
	}

	ri.Printf( PRINT_ALL, "R_LoadTWorldShadow: %s: %u x %u, %.2f units per texel, CPU copy %u x %u\n",
		imgName, h->width, h->height, h->texelUnits, h->lowWidth, h->lowHeight );
	ri.FS_FreeFile( buffer );
}

/*
=================
TW_SunVisibility

CPU lookup in the reduced shadow map: 1 when the point sees the sun, 0 when it is occluded.
=================
*/
static float TW_SunVisibility( const tworld_t *tw, const vec3_t p )
{
	float	c[3];
	int		i, x, y;

	for ( i = 0; i < 3; i++ )
		c[i] = tw->shadowRow[i][0] * p[0] + tw->shadowRow[i][1] * p[1] + tw->shadowRow[i][2] * p[2] + tw->shadowRow[i][3];
	x = (int)floorf( c[0] / tw->shadowLowScale[0] );
	y = (int)floorf( c[1] / tw->shadowLowScale[1] );
	if ( x < 0 || y < 0 || x >= tw->shadowLowW || y >= tw->shadowLowH )
		return 1.0f;
	// the reduced copy keeps the deepest value of each block; allow two of its texels of slope
	return ( c[2] - 2.0f * tw->shadowTexel * tw->shadowLowScale[0] / tw->shadowRange <= tw->shadowLow[y * tw->shadowLowW + x] / 65535.0f ) ? 1.0f : 0.0f;
}

#pragma pack(push, 1)
typedef struct {
	char		image[64];		// normal map, empty = none
	float		scale;			// its repeats per unit of UV
	float		roughness, metallic;
	uint32_t	flags;			// 1: roughness = 1 - base alpha, 2: metallic = normal map alpha, 4: metallic = normal map blue
} twPbrMaterial_t;				// 80 bytes

typedef struct {
	twPbrMaterial_t	pbr;
	char		tile[64];		// tiling colour layer, empty = none
	float		tileU, tileV;	// its repeats per unit of UV (whole numbers up to 255)
} twPbrMaterial2_t;				// 152 bytes, file version 2
#pragma pack(pop)

/*
=================
R_TWorldNoBloom

The source scene has no bloom; with the source's light and tone curve the picture matches it only without the
full-screen bloom pass (measured: sky and stone come out about 1.2 times as bright with r_bloom 1).
=================
*/
qboolean R_TWorldNoBloom( void )
{
	return (qboolean)( s_tworld && s_tworld->giInst && r_tworldSourceLight && r_tworldSourceLight->integer && r_tworldBloom && !r_tworldBloom->integer );
}

#pragma pack(push, 1)
typedef struct {
	uint32_t	material;
	char		rock[64], mask[64], dirt[64], grunge[64];
	float		p[44];			// the fragment shader's block "Layered", eleven vec4
} twLayerRec_t;					// 436 bytes
#pragma pack(pop)

typedef struct twLayer_s {
	float		p[44];
	image_t		*rock, *mask, *dirt, *grunge;
	uint32_t	uboOffset;		// this pass's copy of p in the per-frame buffer
} twLayer_t;

static int s_twLodDebug;
static int s_twDebugFlat;
static int s_twDebugSkip;		// r_tworldDebugSkip for this pass		// r_tworldDebugFlat for this pass
static int s_twShadowFineLod;		// r_tworldShadowFineLod for this pass			// r_tworldLodDebug for this pass (set before the records are written)
static int s_twLayered;			// this pass draws layered materials with their formula (set before the records are written)

/*
=================
R_LoadTWorldLayers

Optional maps/<name>.tlayer (tools/naboo/pipeline/cook_v1.py, layered_materials.py): "TLYR", version 1, count, then
one record per material. The source computes these stone materials from a tiling rock texture, a grunge pattern
projected from world position, a dirt layer on upward faces and two masks; the record holds that formula's
constants and textures, and tworld.frag evaluates it per pixel with the surface's own normal and position.
Without the file (or with r_tworldLayered 0) the materials use their baked texture.
=================
*/
static void R_LoadTWorldLayers( tworld_t *tw, const char *bspName )
{
	char		name[MAX_QPATH];
	byte		*buffer = NULL;
	long		len;
	int			i, n, ok = 0;
	const int fl = ( IMGFLAG_MIPMAP | IMGFLAG_NO_COMPRESSION | IMGFLAG_NOLIGHTSCALE );

	COM_StripExtension( bspName, name, sizeof( name ) );
	Q_strcat( name, sizeof( name ), ".tlayer" );
	len = ri.FS_ReadFile( name, (void **)&buffer );
	if ( len <= 0 || !buffer )
		return;
	n = ( len >= 12 ) ? (int)( (const uint32_t *)buffer )[2] : 0;
	if ( len < 12 || memcmp( buffer, "TLYR", 4 ) || ( (const uint32_t *)buffer )[1] != 1 || n < 0
		|| (size_t)len != 12 + (size_t)n * sizeof( twLayerRec_t ) || qfalse ) {
		ri.Printf( PRINT_WARNING, "R_LoadTWorldLayers: %s is not usable\n", name );
		ri.FS_FreeFile( buffer );
		return;
	}
	tw->layers = (twLayer_t *)ri.Hunk_Alloc( sizeof( twLayer_t ) * ( n + 1 ), h_low );
	tw->layerOf = (int *)ri.Hunk_Alloc( sizeof( int ) * ( tw->numTints + 1 ), h_low );
	for ( i = 0; i < n; i++ ) {
		twLayerRec_t rec;
		twLayer_t *ly = &tw->layers[tw->numLayers];
		Com_Memcpy( &rec, buffer + 12 + (size_t)i * sizeof( rec ), sizeof( rec ) );
		rec.rock[63] = rec.mask[63] = rec.dirt[63] = rec.grunge[63] = 0;
		if ( rec.material >= (uint32_t)tw->numTints )
			continue;
		ly->rock = R_FindImageFile( rec.rock, IMGTYPE_COLORALPHA, fl );
		ly->grunge = R_FindImageFile( rec.grunge, IMGTYPE_COLORALPHA, fl );
		ly->mask = rec.mask[0] ? R_FindImageFile( rec.mask, IMGTYPE_COLORALPHA, fl ) : NULL;
		ly->dirt = rec.dirt[0] ? R_FindImageFile( rec.dirt, IMGTYPE_COLORALPHA, fl ) : NULL;
		// only data that reached the GPU unmodified is usable: pre-compressed .dds files
		if ( !ly->rock || !( ly->rock->flags & IMGFLAG_THEED_DDS ) || !ly->grunge || !( ly->grunge->flags & IMGFLAG_THEED_DDS )
			|| ( rec.mask[0] && ( !ly->mask || !( ly->mask->flags & IMGFLAG_THEED_DDS ) ) )
			|| ( rec.dirt[0] && ( !ly->dirt || !( ly->dirt->flags & IMGFLAG_THEED_DDS ) ) ) )
			continue;
		Com_Memcpy( ly->p, rec.p, sizeof( ly->p ) );
		ly->uboOffset = ~0U;
		tw->layerOf[rec.material] = ++tw->numLayers;
		ok++;
	}
	ri.Printf( PRINT_ALL, "R_LoadTWorldLayers: %s: %i of %i layered materials\n", name, ok, n );
	ri.FS_FreeFile( buffer );
}

/*
=================
R_LoadTWorldLampOcclusion

Optional maps/<name>.tlampocc (tools/bake_lamp_occlusion.py): "TLOC", version 1, lamps, tile size, sun map height,
parameter row, first tile row, tiles per row. The lamp parameters and one octahedral occlusion tile per lamp are
rows of the shadow texture below the sun map. With it every lamp lights what it reaches at any distance; each
placement gets the (up to 8) lamps whose radius touches its bounds, nearest first.
=================
*/
static void R_LoadTWorldLampOcclusion( tworld_t *tw, const char *bspName )
{
	char		name[MAX_QPATH];
	uint32_t	*buf = NULL;
	long		len;
	int			i, k, tooMany = 0, lit = 0;

	tw->lampSunHeight = 0;
	tw->instLamps = NULL;
	if ( !tw->numLights || !tw->shadowImage )
		return;
	COM_StripExtension( bspName, name, sizeof( name ) );
	Q_strcat( name, sizeof( name ), ".tlampocc" );
	len = ri.FS_ReadFile( name, (void **)&buf );
	if ( !buf )
		return;
	if ( len != 32 || memcmp( buf, "TLOC", 4 ) || buf[1] != 3 || (int)buf[2] != tw->numLights || buf[3] != 64 || buf[2] > 4095
		|| buf[5] != buf[4] || (int)buf[6] != (int)buf[4] + 2 * ( ( (int)buf[2] + tw->shadowImage->width / 4 - 1 ) / ( tw->shadowImage->width / 4 ) )
		|| (int)buf[7] != tw->shadowImage->width / 64
		|| tw->shadowImage->height < (int)( buf[6] + ( ( buf[2] + buf[7] - 1 ) / buf[7] ) * 64 ) ) {
		ri.Printf( PRINT_WARNING, "R_LoadTWorldLampOcclusion: %s does not match the lamps or the shadow texture\n", name );
		ri.FS_FreeFile( buf );
		return;
	}
	tw->lampSunHeight = (int)buf[4];
	tw->lampTileRow = (int)buf[6];
	ri.FS_FreeFile( buf );

	tw->instLamps = (float (*)[4])ri.Hunk_Alloc( sizeof( float ) * 4 * ( tw->numInstances + 1 ), h_low );
	for ( i = 0; i < tw->numInstances; i++ ) {
		const tworldInst_t *in = &tw->instances[i];
		int		best[8];
		float	bestD[8];
		int		nb = 0, q;
		for ( k = 0; k < tw->numLights; k++ ) {
			const float *L = tw->lights + k * 8;
			const float gap = Distance( L, in->center ) - L[3] - in->radius;
			if ( gap >= 0.0f )
				continue;
			if ( nb == 8 ) {
				tooMany++;
				if ( gap >= bestD[7] )
					continue;
				nb = 7;
			}
			for ( q = nb; q > 0 && bestD[q - 1] > gap; q-- ) {
				best[q] = best[q - 1]; bestD[q] = bestD[q - 1];
			}
			best[q] = k; bestD[q] = gap; nb++;
		}
		for ( q = 0; q < 4; q++ ) {
			const int a = ( 2 * q < nb ) ? best[2 * q] + 1 : 0, b = ( 2 * q + 1 < nb ) ? best[2 * q + 1] + 1 : 0;
			tw->instLamps[i][q] = (float)( a + b * 4096 );		// two 12-bit values: exact in a float
		}
		if ( nb )
			lit++;
	}
	ri.Printf( PRINT_ALL, "R_LoadTWorldLampOcclusion: %s: %i lamps at any distance, %i placements lit (%i lamp lists capped at 8)\n",
		name, tw->numLights, lit, tooMany );
}

/*
=================
R_LoadTWorldPBR

Optional maps/<name>.tpbr: "TPBR", version 1, material count, then one twPbrMaterial_t per material of the
world file. Without it the physically based path still works, with default roughness and no normal maps.
=================
*/
static void R_LoadTWorldPBR( tworld_t *tw, const char *bspName )
{
	char	name[MAX_QPATH];
	byte	*buffer = NULL;
	long	len;
	int		i, n, nt = 0, version;
	size_t	stride;

	tw->pbrImages = (image_t **)ri.Hunk_Alloc( sizeof( image_t * ) * ( tw->numTints + 1 ), h_low );
	tw->pbrScales = (float *)ri.Hunk_Alloc( sizeof( float ) * ( tw->numTints + 1 ), h_low );
	tw->pbrPacks = (float *)ri.Hunk_Alloc( sizeof( float ) * ( tw->numTints + 1 ), h_low );
	tw->tileImages = (image_t **)ri.Hunk_Alloc( sizeof( image_t * ) * ( tw->numTints + 1 ), h_low );
	tw->tilePacks = (float *)ri.Hunk_Alloc( sizeof( float ) * ( tw->numTints + 1 ), h_low );

	COM_StripExtension( bspName, name, sizeof( name ) );
	Q_strcat( name, sizeof( name ), ".tpbr" );
	len = ri.FS_ReadFile( name, (void **)&buffer );
	if ( len <= 0 || !buffer )
		return;
	version = ( len >= 12 ) ? (int)( (const uint32_t *)buffer )[1] : 0;
	stride = ( version == 2 ) ? sizeof( twPbrMaterial2_t ) : sizeof( twPbrMaterial_t );
	if ( len < 12 || memcmp( buffer, "TPBR", 4 ) || ( version != 1 && version != 2 )
		|| ( (const uint32_t *)buffer )[2] != (uint32_t)tw->numTints
		|| (size_t)len != 12 + (size_t)tw->numTints * stride ) {
		ri.Printf( PRINT_WARNING, "R_LoadTWorldPBR: %s does not match the world file\n", name );
		ri.FS_FreeFile( buffer );
		return;
	}
	n = 0;
	for ( i = 0; i < tw->numTints; i++ ) {
		char img[MAX_QPATH];
		const twPbrMaterial_t *pmi = (const twPbrMaterial_t *)( buffer + 12 + (size_t)i * stride );
		const int r = (int)( Com_Clamp( 0.0f, 1.0f, pmi->roughness ) * 255.0f + 0.5f );
		const int m = (int)( Com_Clamp( 0.0f, 1.0f, pmi->metallic ) * 255.0f + 0.5f );
		tw->pbrPacks[i] = (float)( ( r < 1 ? 1 : r ) + 256 * m + 65536 * (int)( pmi->flags & 127 ) );
		tw->pbrScales[i] = ( pmi->scale > 0.0f ) ? pmi->scale : 1.0f;
		if ( version == 2 ) {
			const twPbrMaterial2_t *p2 = (const twPbrMaterial2_t *)pmi;
			const int tu = (int)( Com_Clamp( 0.0f, 255.0f, p2->tileU ) + 0.5f ), tv = (int)( Com_Clamp( 0.0f, 255.0f, p2->tileV ) + 0.5f );
			Q_strncpyz( img, p2->tile, sizeof( img ) );
			if ( img[0] && tu > 0 && tv > 0 && qtrue ) {
				image_t *im = R_FindImageFile( img, IMGTYPE_COLORALPHA, IMGFLAG_MIPMAP | IMGFLAG_NO_COMPRESSION | IMGFLAG_NOLIGHTSCALE );
				if ( im && ( im->flags & IMGFLAG_THEED_DDS ) ) {
					tw->tileImages[i] = im;
					tw->tilePacks[i] = (float)( 2 * tu + 1024 * tv );
					nt++;
				}
			}
		}
		Q_strncpyz( img, pmi->image, sizeof( img ) );
		if ( img[0] ) {
			image_t *im = R_FindImageFile( img, IMGTYPE_COLORALPHA, IMGFLAG_MIPMAP | IMGFLAG_NO_COMPRESSION | IMGFLAG_NOLIGHTSCALE );
			// only data that reached the GPU unmodified is usable as a normal map: a pre-compressed .dds
			if ( im && ( im->flags & IMGFLAG_THEED_DDS ) ) {
				tw->pbrImages[i] = im;
				n++;
			}
		}
	}
	tw->numPbrMaps = n;
	ri.Printf( PRINT_ALL, "R_LoadTWorldPBR: %s: %i materials, %i with a normal map, %i with a tiling colour layer\n", name, tw->numTints, n, nt );
	ri.FS_FreeFile( buffer );
}

#define TW_ERR( msg ) { ri.Printf( PRINT_WARNING, "R_LoadTWorld: %s: " msg "\n", name ); ri.FS_FreeFile( buffer ); return; }

/*
=================
R_LoadTWorld

Called once per map after the BSP has loaded. bspName is "maps/<name>.bsp".
=================
*/
void R_LoadTWorld( const char *bspName )
{
	char			name[MAX_QPATH];
	byte			*buffer = NULL;
	long			len;
	const twHeader_t	*h;
	const twMaterial_t	*fmat;
	const twMesh_t		*fmesh;
	const twSubmesh_t	*fsub;
	const twInstance_t	*finst;
	const twVertex_t	*fvert;
	const float			**uv2Table = NULL;
	byte				*aoBuf = NULL;
	const byte			*aoVerts = NULL;		// one byte per vertex of the file, or NULL
	byte				*giBuf = NULL;
	const byte			*giVerts = NULL;		// four bytes per vertex of the file, or NULL
	uint32_t			numInstFile = 0;
	byte				*uv2Buf = NULL;
	const uint32_t		*findex;
	shader_t		**shaders;
	tworld_t		*tw;
	uint32_t		i, j, l;
	size_t			need;
	int				startTime;

	s_tworld = NULL;

	r_tworld = ri.Cvar_Get( "r_tworld", "1", CVAR_ARCHIVE_ND, "Draw the cooked static world (maps/<name>.tworld) when a map has one" );
	r_tworldStats = ri.Cvar_Get( "r_tworldStats", "0", CVAR_TEMP, "Print cooked-world draw statistics once per second" );
	r_tworldLodHysteresis = ri.Cvar_Get( "r_tworldLodHysteresis", "0.15", CVAR_ARCHIVE_ND, "Cooked world: LOD and small-object hysteresis (default 0.15). A placement keeps its detail level (or stays drawn) until its distance passes the switch distance by this fraction, and switches back only when it comes this fraction closer than it (0 = off, one distance for both ways)" );
	r_tworldShadowFineLod = ri.Cvar_Get( "r_tworldShadowFineLod", "0", CVAR_ARCHIVE_ND, "Cooked world: placements drawn at a coarser detail level than this take their sun shadow from the main map, not the finer one (the finer map was baked from the full-detail meshes, and a coarse mesh lies below the curved surface it stands for: domes and roofs would shadow themselves in patches). 2 = always the finer map" );
	r_tworldLodDebug = ri.Cvar_Get( "r_tworldLodDebug", "0", CVAR_TEMP, "Cooked world debug: tint placements by detail level (full: unchanged, level 1: green, level 2: red)" );
	// sizes are bounding-sphere radius divided by distance (roughly 1/1000 per pixel of radius at 1080p)
	r_tworldCullSize = ri.Cvar_Get( "r_tworldCullSize", "0.004", CVAR_ARCHIVE_ND, "Cooked world: skip placements smaller than this (radius / distance)" );
	r_tworldLodSize1 = ri.Cvar_Get( "r_tworldLodSize1", "0.12", CVAR_ARCHIVE_ND, "Cooked world: use detail level 1 below this size (radius / distance)" );
	r_tworldLodMinDist = ri.Cvar_Get( "r_tworldLodMinDist", "1200", CVAR_ARCHIVE_ND, "Cooked world: solid (static, opaque) meshes keep their full detail up to this distance in world units, whatever their size; the second reduced level starts at three times this" );
	r_tworldLodSize2 = ri.Cvar_Get( "r_tworldLodSize2", "0.035", CVAR_ARCHIVE_ND, "Cooked world: use detail level 2 below this size (radius / distance)" );
	r_tworldLight = ri.Cvar_Get( "r_tworldLight", "1", CVAR_ARCHIVE_ND, "Cooked world: brightness scale of the sun and ambient light" );

	r_tworldShadows = ri.Cvar_Get( "r_tworldShadows", "1", CVAR_ARCHIVE_ND, "Cooked world: baked sun shadows, 0 = off, up to 1 = sun fully removed in shadow" );
	r_tworldShadowOffset = ri.Cvar_Get( "r_tworldShadowOffset", "2.0", CVAR_TEMP, "Cooked world shadows: receiver offset along its normal, in shadow map texels" );
	r_tworldShadowBias = ri.Cvar_Get( "r_tworldShadowBias", "1.5", CVAR_TEMP, "Cooked world shadows: depth bias, in shadow map texels" );
	r_tworldWaterBump = ri.Cvar_Get( "r_tworldWaterBump", "0.015", CVAR_ARCHIVE_ND, "Cooked world water: slope of the ripples (0 = mirror)" );
	r_tworldPBR = ri.Cvar_Get( "r_tworldPBR", "1", CVAR_ARCHIVE_ND, "Cooked world: 1 = physically based shading (normal maps, roughness, metallic), 0 = classic shading" );
	r_tworldFoliageLight = ri.Cvar_Get( "r_tworldFoliageLight", "0.6", CVAR_ARCHIVE_ND, "Cooked world: share of the ambient light that reaches foliage (1 = lit like open surfaces)" );
	r_tworldHaze = ri.Cvar_Get( "r_tworldHaze", "110000", CVAR_ARCHIVE_ND, "Cooked world: distance in world units at which haze has taken half of the view (0 = no haze)" );
	r_tworldHazeBox = ri.Cvar_Get( "r_tworldHazeBox", "1", CVAR_ARCHIVE_ND, "Cooked world: 1 = the haze counts only the part of the view inside the source scene's fog box (maps/<name>.tfog), as the source's fog does; 0 = the whole distance (far mountain backdrops fade to flat bands)" );
	r_tworldBench = ri.Cvar_Get( "r_tworldBench", "0", CVAR_TEMP, "Cooked world: benchmark section label; every change prints the frame-time figures of the section that ended (0 = off)" );
	r_tworldPortal = ri.Cvar_Get( "r_tworldPortal", "1", CVAR_ARCHIVE_ND, "Cooked world: inside an interior, draw the outside only through its openings (0 = draw everything)" );
	r_tworldAO = ri.Cvar_Get( "r_tworldAO", "0.6", CVAR_ARCHIVE_ND, "Cooked world: strength of the baked ambient occlusion of each mesh (0 = off)" );
	r_tworldLayered = ri.Cvar_Get( "r_tworldLayered", "1", CVAR_ARCHIVE_ND, "Cooked world: stone materials with a maps/<name>.tlayer record are computed from the source's formula per pixel (0 = their baked texture)" );
	r_tworldBloom = ri.Cvar_Get( "r_tworldBloom", "0", CVAR_ARCHIVE_ND, "Cooked world lit with the source scene's light: 1 = keep the full-screen bloom (r_bloom). Off by default: the bloom adds about a fifth to the brightness of a daylight scene, which the source render does not have" );
	r_tworldSkyMirror = ri.Cvar_Get( "r_tworldSkyMirror", "1", CVAR_ARCHIVE_ND, "Cooked world lit with source light: metal and polished surfaces mirror the source's sky at its real brightness (maps/<name>.tenv); 0 = the older, much dimmer reflection" );
	r_tworldShadowDetail = ri.Cvar_Get( "r_tworldShadowDetail", "1", CVAR_ARCHIVE_ND, "Cooked world: use the finer sun shadow map of the central area where the map has one (maps/<name>_shadow2.dds); 0 = the main map everywhere" );
	r_tworldLogView = ri.Cvar_Get( "r_tworldLogView", "0", CVAR_TEMP, "Cooked world: print the eye position and view direction whenever they change (for renders of the source scene from the same camera)" );
	r_tworldView = ri.Cvar_Get( "r_tworldView", "0", CVAR_TEMP, "Cooked world, for comparisons with the source render: 1 = surface colour only, 2 = light only (square root of light / 4), 3 = a grey ramp across the screen (what the display path does to a value)" );
	r_tworldSourceLight = ri.Cvar_Get( "r_tworldSourceLight", "1", CVAR_ARCHIVE_ND, "Cooked world: light it with the source scene's baked sky and bounce light, its sun and its tone curve (needs maps/<name>.tgi; 0 = the older lighting)" );
	r_tworldIndoor = ri.Cvar_Get( "r_tworldIndoor", "0.55", CVAR_ARCHIVE_ND, "Cooked world: share of the ambient light inside fully enclosed spaces (1 = no darkening)" );
	r_tworldLamps = ri.Cvar_Get( "r_tworldLamps", "1", CVAR_ARCHIVE_ND, "Cooked world: brightness of the local lights (lamps), 0 = off" );
	r_tworldLampDistance = ri.Cvar_Get( "r_tworldLampDistance", "4000", CVAR_ARCHIVE_ND, "Cooked world: lamp light is drawn up to this distance from the camera (world units), fading over the last quarter; 0 = no limit" );
	r_tworldLampDebug = ri.Cvar_Get( "r_tworldLampDebug", "0", CVAR_TEMP, "Cooked world: lamp debug view, 1 = no occlusion test, 2 = placements with lamps in red" );
	r_tworldInstancing = ri.Cvar_Get( "r_tworldInstancing", "1", CVAR_ARCHIVE_ND, "Cooked world: 1 = one instanced draw per mesh level and material, 0 = one draw per placement through the model path" );
	r_tworldThreads = ri.Cvar_Get( "r_tworldThreads", "-1", CVAR_ARCHIVE_ND, "Cooked world: worker threads for the per-frame culling and instance data, besides the main thread; -1 = automatic (hardware threads - 1, at most 7), 0 = single-threaded" );
	r_tworldThreadsCheck = ri.Cvar_Get( "r_tworldThreadsCheck", "0", CVAR_TEMP, "Cooked world debug: every frame, compare the threaded culling and instance data with the one-thread path; r_tworldStats prints the result" );

	COM_StripExtension( bspName, name, sizeof( name ) );
	Q_strcat( name, sizeof( name ), ".tworld" );

	if ( !r_tworld->integer || ri.FS_ReadFile( name, NULL ) <= 0 )
		return;		// most maps have none; r_tworld 0 does not load it
	if ( !TW_BuildProgram() ) {
		// say so instead of showing an empty map
		ri.Printf( PRINT_WARNING, "WARNING: %s is not drawn: this GL driver cannot run the cooked-world shaders\n", name );
		return;
	}

	len = ri.FS_ReadFile( name, (void **)&buffer );
	if ( len <= 0 || !buffer )
		return;		// most maps have none

	startTime = ri.Milliseconds();

	if ( len < (long)sizeof( twHeader_t ) )
		TW_ERR( "file too short" );

	h = (const twHeader_t *)buffer;
	if ( memcmp( h->magic, TWORLD_MAGIC, 4 ) || h->version != TWORLD_VERSION )
		TW_ERR( "wrong magic or version (this build reads version 2)" );

	need = sizeof( twHeader_t )
		+ (size_t)h->numMaterials * sizeof( twMaterial_t )
		+ (size_t)h->numMeshes * sizeof( twMesh_t )
		+ (size_t)h->numSubmeshes * sizeof( twSubmesh_t )
		+ (size_t)h->numInstances * sizeof( twInstance_t )
		+ (size_t)h->numVerts * sizeof( twVertex_t )
		+ (size_t)h->numIndexes * sizeof( uint32_t );
	if ( need != (size_t)len )
		TW_ERR( "size does not match the header counts" );

	fmat	= (const twMaterial_t *)( h + 1 );
	fmesh	= (const twMesh_t *)( fmat + h->numMaterials );
	fsub	= (const twSubmesh_t *)( fmesh + h->numMeshes );
	finst	= (const twInstance_t *)( fsub + h->numSubmeshes );
	fvert	= (const twVertex_t *)( finst + h->numInstances );
	findex	= (const uint32_t *)( fvert + h->numVerts );

	// validate every range before touching the GPU
	for ( i = 0; i < h->numMeshes; i++ ) {
		const twMesh_t *m = &fmesh[i];
		if ( (uint64_t)m->firstVert + m->numVerts > h->numVerts || (uint64_t)m->firstIndex + m->numIndexes > h->numIndexes
			|| m->numVerts == 0 || m->numLods < 1 || m->numLods > TWORLD_MAX_LODS )
			TW_ERR( "mesh range out of bounds" );
		for ( l = 0; l < m->numLods; l++ ) {
			if ( (uint64_t)m->lodFirstSub[l] + m->lodNumSubs[l] > h->numSubmeshes )
				TW_ERR( "mesh detail level out of bounds" );
			for ( j = 0; j < m->lodNumSubs[l]; j++ ) {
				const twSubmesh_t *s = &fsub[m->lodFirstSub[l] + j];
				if ( s->material >= h->numMaterials || (uint64_t)s->firstIndex + s->numIndexes > m->numIndexes )
					TW_ERR( "submesh range out of bounds" );
			}
		}
		for ( j = 0; j < m->numIndexes; j++ ) {
			if ( findex[m->firstIndex + j] >= m->numVerts )
				TW_ERR( "vertex index out of bounds" );
		}
	}
	for ( i = 0; i < h->numInstances; i++ ) {
		if ( finst[i].mesh >= h->numMeshes )
			TW_ERR( "instance mesh out of bounds" );
	}

	tw = (tworld_t *)ri.Hunk_Alloc( sizeof( *tw ), h_low );
	tw->surfaceType = SF_TWORLD;
	tw->numMeshes = h->numMeshes;
	tw->numSubs = h->numSubmeshes;
	tw->numInstances = h->numInstances;
	tw->numVerts = h->numVerts;
	tw->numIndexes = h->numIndexes;
	VectorCopy( h->mins, tw->mins );
	VectorCopy( h->maxs, tw->maxs );
	VectorCopy( h->sunDir, tw->sunDir );
	VectorNormalize( tw->sunDir );
	VectorCopy( h->sunColor, tw->sunColor );
	VectorCopy( h->ambientColor, tw->ambientColor );
	tw->metresPerUnit = ( h->unitsPerMetre > 0.001f ) ? 1.0f / h->unitsPerMetre : 0.0254f;
	Com_Memcpy( tw->originM, &h->reserved[2], sizeof( tw->originM ) );		// two floats; zero in older files
	{
		// the source scene's fog box (maps/<name>.tfog, tools/naboo/pipeline/write_tfog.py): the distance haze counts
		// only the part of the view ray inside it, as the source's fog does. Used when it is centred on the scene
		// origin in x and y (the shader finds the source metres from the origin alone); otherwise the haze counts the
		// whole distance, as before.
		char fname[MAX_QPATH];
		byte *fb = NULL;
		long fl;
		tw->fogBoxHalfM = 0.0f;
		COM_StripExtension( bspName, fname, sizeof( fname ) );
		Q_strcat( fname, sizeof( fname ), ".tfog" );
		fl = ri.FS_ReadFile( fname, (void **)&fb );
		if ( fl >= 32 && fb && !memcmp( fb, "TFOG", 4 ) && ( (const uint32_t *)fb )[1] == 1 ) {
			const float *b = (const float *)( fb + 8 );
			if ( fabsf( b[0] + b[3] ) < 1.0f && fabsf( b[1] + b[4] ) < 1.0f && b[3] > 1.0f && fabsf( b[3] - b[4] ) < 1.0f ) {
				tw->fogBoxHalfM = b[3];
				ri.Printf( PRINT_ALL, "R_LoadTWorld: %s: haze within %.0f m of the scene origin\n", fname, b[3] );
			} else {
				ri.Printf( PRINT_WARNING, "R_LoadTWorld: %s: the fog box is not centred on the scene origin, not used\n", fname );
			}
		}
		if ( fb )
			ri.FS_FreeFile( fb );
	}
	if ( h->reserved[0] || h->reserved[1] ) {
		for ( i = 0; i < 3; i++ ) {
			tw->skyZenith[i] = ( ( h->reserved[0] >> ( 16 - 8 * i ) ) & 255 ) / 255.0f;
			tw->skyHorizon[i] = ( ( h->reserved[1] >> ( 16 - 8 * i ) ) & 255 ) / 255.0f;
		}
	} else {
		VectorSet( tw->skyZenith, 0.35f, 0.50f, 0.80f );
		VectorSet( tw->skyHorizon, 0.75f, 0.80f, 0.85f );
	}
	tw->meshes = (tworldMesh_t *)ri.Hunk_Alloc( sizeof( tworldMesh_t ) * h->numMeshes, h_low );
	tw->subs = (tworldSub_t *)ri.Hunk_Alloc( sizeof( tworldSub_t ) * ( h->numSubmeshes + 1 ), h_low );
	tw->instances = (tworldInst_t *)ri.Hunk_Alloc( sizeof( tworldInst_t ) * ( h->numInstances + 1 ), h_low );
	tw->numTints = h->numMaterials;
	tw->tints = (vec3_t *)ri.Hunk_Alloc( sizeof( vec3_t ) * ( h->numMaterials + 1 ), h_low );

	// materials are ordinary shaders (scripts generated by the cooker) plus a constant tint
	shaders = (shader_t **)ri.Hunk_AllocateTempMemory( sizeof( shader_t * ) * ( h->numMaterials + 1 ) );
	for ( i = 0; i < h->numMaterials; i++ ) {
		char sname[MAX_QPATH];
		Q_strncpyz( sname, fmat[i].shader, sizeof( sname ) );
		shaders[i] = R_FindShader( sname, lightmapsNone, stylesDefault, qtrue );
		if ( !shaders[i] )
			shaders[i] = tr.defaultShader;
		VectorCopy( fmat[i].tint, tw->tints[i] );
		if ( ( fmat[i].flags & TWMAT_BLEND ) && !tw->blendSortShader && shaders[i] != tr.defaultShader )
			tw->blendSortShader = shaders[i];
	}
	tw->alphas = (float *)ri.Hunk_Alloc( sizeof( float ) * ( h->numMaterials + 1 ), h_low );
	for ( i = 0; i < h->numMaterials; i++ ) {
		const uint32_t a = ( fmat[i].flags >> 8 ) & 255;
		tw->alphas[i] = a ? a / 255.0f : 1.0f;
	}
	tw->details = (float *)ri.Hunk_Alloc( sizeof( float ) * ( h->numMaterials + 1 ), h_low );
	tw->anims = (byte *)ri.Hunk_Alloc( h->numMaterials + 1, h_low );
	for ( i = 0; i < h->numMaterials; i++ ) {
		tw->details[i] = (float)( ( fmat[i].flags >> 16 ) & 0xffff );
		tw->anims[i] = (byte)( ( fmat[i].flags >> 1 ) & 7 );
	}

	// the far plane and the cull distance must cover the cooked world, whatever the BSP's worldspawn says
	{
		vec3_t size;
		float need;
		VectorSubtract( h->maxs, h->mins, size );
		need = VectorLength( size ) / 1.732f;
		if ( need < 8.0e6f && tr.distanceCull < need )
			tr.distanceCull = need;
	}
	tw->visInst = (int *)ri.Hunk_Alloc( sizeof( int ) * ( h->numInstances + 1 ), h_low );
	tw->visLod = (byte *)ri.Hunk_Alloc( h->numInstances + 1, h_low );
	tw->visAllInst = (int *)ri.Hunk_Alloc( sizeof( int ) * ( h->numInstances + 1 ), h_low );
	tw->visAllLod = (byte *)ri.Hunk_Alloc( h->numInstances + 1, h_low );
	tw->visKey = (uint32_t *)ri.Hunk_Alloc( sizeof( uint32_t ) * ( h->numInstances + 1 ), h_low );
	tw->sortInst = (int *)ri.Hunk_Alloc( sizeof( int ) * ( h->numInstances + 1 ), h_low );
	tw->visAllMesh = (int *)ri.Hunk_Alloc( sizeof( int ) * ( h->numInstances + 1 ), h_low );
	tw->sortMesh = (int *)ri.Hunk_Alloc( sizeof( int ) * ( h->numInstances + 1 ), h_low );
	tw->sortLod = (byte *)ri.Hunk_Alloc( h->numInstances + 1, h_low );
	tw->lodState = (byte *)ri.Hunk_Alloc( h->numInstances + 1, h_low );
	Com_Memset( tw->lodState, TW_STATE_UNKNOWN, h->numInstances + 1 );
	tw->drawList = (int *)ri.Hunk_Alloc( sizeof( int ) * ( h->numSubmeshes + 1 ), h_low );
	tw->batchCount = (int *)ri.Hunk_Alloc( sizeof( int ) * ( h->numSubmeshes + 1 ) * 3, h_low );
	tw->batchStart = tw->batchCount + h->numSubmeshes + 1;
	tw->batchCursor = tw->batchStart + h->numSubmeshes + 1;
	tw->subOrder = (int *)ri.Hunk_Alloc( sizeof( int ) * ( h->numSubmeshes + 1 ), h_low );
	tw->fillCount = (int *)ri.Hunk_Alloc( sizeof( int ) * ( h->numSubmeshes + 1 ) * TW_FILL_JOBS, h_low );
	tw->blendSurfaceType = SF_TWORLD;

	// optional second UV set (maps/<name>.tuv2): "TUV2", version 1, count, then per entry the mesh index, its vertex
	// count and two floats per vertex. Meshes whose colour texture uses another UV set than their normal map.
	{
		char uname[MAX_QPATH];
		long ulen;
		COM_StripExtension( bspName, uname, sizeof( uname ) );
		Q_strcat( uname, sizeof( uname ), ".tuv2" );
		uv2Table = (const float **)ri.Hunk_AllocateTempMemory( sizeof( float * ) * ( h->numMeshes + 1 ) );
		Com_Memset( uv2Table, 0, sizeof( float * ) * ( h->numMeshes + 1 ) );
		ulen = ri.FS_ReadFile( uname, (void **)&uv2Buf );
		if ( ulen >= 12 && uv2Buf && !memcmp( uv2Buf, "TUV2", 4 ) && ( (const uint32_t *)uv2Buf )[1] == 1 ) {
			const uint32_t n = ( (const uint32_t *)uv2Buf )[2];
			size_t o = 12;
			uint32_t e, used = 0;
			for ( e = 0; e < n && o + 8 <= (size_t)ulen; e++ ) {
				const uint32_t mi = *(const uint32_t *)( uv2Buf + o ), nv = *(const uint32_t *)( uv2Buf + o + 4 );
				o += 8;
				if ( o + (size_t)nv * 8 > (size_t)ulen )
					break;
				if ( mi < h->numMeshes && nv == fmesh[mi].numVerts ) {
					uv2Table[mi] = (const float *)( uv2Buf + o );
					used++;
				}
				o += (size_t)nv * 8;
			}
			ri.Printf( PRINT_ALL, "R_LoadTWorld: %s: second UV set for %u meshes\n", uname, used );
		}
	}

	{
		// optional ambient occlusion per vertex: "TAO1", version 1, vertex count, then one byte per vertex
		char aname[MAX_QPATH];
		long alen;
		COM_StripExtension( bspName, aname, sizeof( aname ) );
		Q_strcat( aname, sizeof( aname ), ".tao" );
		alen = ri.FS_ReadFile( aname, (void **)&aoBuf );
		if ( alen >= 12 && aoBuf && !memcmp( aoBuf, "TAO1", 4 ) && ( (const uint32_t *)aoBuf )[1] == 1
			&& ( (const uint32_t *)aoBuf )[2] == h->numVerts && (size_t)alen == 12 + (size_t)h->numVerts ) {
			aoVerts = aoBuf + 12;
			ri.Printf( PRINT_ALL, "R_LoadTWorld: %s: ambient occlusion for %u vertices\n", aname, h->numVerts );
		}
	}

	{
		// optional baked sky and bounce light (tools/bake_vertex_gi.cpp): "TGI1", version 1, vertex count, placement
		// count, sun light RGB (3 floats), then 4 bytes per vertex and 4 per placement: r, g, b = 255 * sqrt( light / 2 ),
		// a = 255 where baked
		char gname[MAX_QPATH];
		long glen;
		COM_StripExtension( bspName, gname, sizeof( gname ) );
		Q_strcat( gname, sizeof( gname ), ".tgi" );
		glen = ri.FS_ReadFile( gname, (void **)&giBuf );
		if ( glen >= 28 && giBuf && !memcmp( giBuf, "TGI1", 4 ) && ( (const uint32_t *)giBuf )[1] == 1
			&& ( (const uint32_t *)giBuf )[2] == h->numVerts && ( (const uint32_t *)giBuf )[3] == h->numInstances
			&& (size_t)glen == 28 + (size_t)h->numVerts * 4 + (size_t)h->numInstances * 4 ) {
			giVerts = giBuf + 28;
			Com_Memcpy( tw->giSun, giBuf + 16, 12 );
			{
				char ename[MAX_QPATH];
				byte *eb = NULL;
				long el;
				COM_StripExtension( bspName, ename, sizeof( ename ) );
				Q_strcat( ename, sizeof( ename ), ".tenv" );
				el = ri.FS_ReadFile( ename, (void **)&eb );
				if ( el >= 48 && eb && !memcmp( eb, "TENV", 4 ) && ( (const uint32_t *)eb )[1] == 1 ) {
					Com_Memcpy( tw->envSky, eb + 8, 40 );
					tw->hasEnv = ( tw->envSky[9] > 0.01f && tw->envSky[9] < 0.99f ) ? qtrue : qfalse;
					ri.Printf( PRINT_ALL, "R_LoadTWorld: %s: the source sky for reflections\n", ename );
				}
				if ( eb )
					ri.FS_FreeFile( eb );
			}
			tw->giInst = (byte *)ri.Hunk_Alloc( h->numInstances * 4 + 4, h_low );
			Com_Memcpy( tw->giInst, giVerts + (size_t)h->numVerts * 4, (size_t)h->numInstances * 4 );
			{
				// the grid for models: upward-facing baked vertices of meshes placed once, by cell and height slot
				const int gw = (int)( ( h->maxs[0] - h->mins[0] ) / TW_GI_CELL ) + 1, gh = (int)( ( h->maxs[1] - h->mins[1] ) / TW_GI_CELL ) + 1;
				if ( gw > 0 && gh > 0 && gw <= 4096 && gh <= 4096 ) {
					const size_t slots = (size_t)gw * gh * 4;
					float *acc = (float *)Z_Malloc( (int)( slots * 4 * sizeof( float ) ), TAG_TEMP_WORKSPACE, qtrue );
					int *one = (int *)Z_Malloc( (int)( ( h->numMeshes + 1 ) * sizeof( int ) ), TAG_TEMP_WORKSPACE, qtrue );
					uint32_t mi, vi, ii;
					size_t e;
					tw->giGridZ = (short *)ri.Hunk_Alloc( (int)( slots * sizeof( short ) ), h_low );
					tw->giGridRGB = (byte *)ri.Hunk_Alloc( (int)( slots * 3 ), h_low );
					tw->giGridW = gw; tw->giGridH = gh;
					for ( e = 0; e < slots; e++ )
						tw->giGridZ[e] = TW_GI_EMPTY;
					for ( ii = 0; ii < h->numInstances; ii++ )		// 0: unused, -1: several placements, else placement + 1
						if ( finst[ii].mesh < h->numMeshes )
							one[finst[ii].mesh] = one[finst[ii].mesh] ? -1 : (int)ii + 1;
					for ( mi = 0; mi < h->numMeshes; mi++ ) {
						const float *M;
						if ( one[mi] <= 0 )
							continue;
						M = finst[one[mi] - 1].m;
						for ( vi = fmesh[mi].firstVert; vi < fmesh[mi].firstVert + fmesh[mi].numVerts; vi++ ) {
							const twVertex_t *v = &fvert[vi];
							const byte *g = giVerts + (size_t)vi * 4;
							float w[3];
							int cx, cy, zs, k;
							if ( !g[3] || g[1] < 10 || M[8] * v->normal[0] + M[9] * v->normal[1] + M[10] * v->normal[2] < 0.7f )
								continue;
							w[0] = M[0] * v->xyz[0] + M[1] * v->xyz[1] + M[2] * v->xyz[2] + M[3];
							w[1] = M[4] * v->xyz[0] + M[5] * v->xyz[1] + M[6] * v->xyz[2] + M[7];
							w[2] = M[8] * v->xyz[0] + M[9] * v->xyz[1] + M[10] * v->xyz[2] + M[11];
							cx = (int)( ( w[0] - h->mins[0] ) / TW_GI_CELL ); cy = (int)( ( w[1] - h->mins[1] ) / TW_GI_CELL );
							zs = (int)floorf( w[2] / TW_GI_SLOT );
							if ( cx < 0 || cy < 0 || cx >= gw || cy >= gh || zs <= TW_GI_EMPTY || zs > 32767 )
								continue;
							for ( k = 0; k < 4; k++ ) {
								e = ( (size_t)cy * gw + cx ) * 4 + k;
								if ( tw->giGridZ[e] == TW_GI_EMPTY )
									tw->giGridZ[e] = (short)zs;
								if ( tw->giGridZ[e] == zs ) {
									acc[e * 4] += g[0]; acc[e * 4 + 1] += g[1]; acc[e * 4 + 2] += g[2]; acc[e * 4 + 3] += 1.0f;
									break;
								}
							}
						}
					}
					for ( e = 0; e < slots; e++ ) {
						if ( acc[e * 4 + 3] > 0.0f ) {
							tw->giGridRGB[e * 3] = (byte)( acc[e * 4] / acc[e * 4 + 3] + 0.5f );
							tw->giGridRGB[e * 3 + 1] = (byte)( acc[e * 4 + 1] / acc[e * 4 + 3] + 0.5f );
							tw->giGridRGB[e * 3 + 2] = (byte)( acc[e * 4 + 2] / acc[e * 4 + 3] + 0.5f );
						}
					}
					Z_Free( acc ); Z_Free( one );
				}
			}
			ri.Printf( PRINT_ALL, "R_LoadTWorld: %s: baked sky and bounce light for %u vertices, %u placements\n", gname, h->numVerts, h->numInstances );
			{
				// repeated meshes: "TGX1", version 2, placements, samples, row width, then the first sample of every placement.
				// The samples are maps/<name>_gi.dds, a 16-bit data texture with two texels per sample (tools/naboo/pipeline/pack_gix.py)
				char xname[MAX_QPATH], iname[MAX_QPATH];
				byte *xb = NULL;
				long xl;
				Com_sprintf( xname, sizeof( xname ), "%sx", gname );
				COM_StripExtension( gname, iname, sizeof( iname ) );
				Q_strcat( iname, sizeof( iname ), "_gi" );
				xl = ( qtrue ) ? ri.FS_ReadFile( xname, (void **)&xb ) : 0;
				if ( xl >= 20 && xb ) {
					const uint32_t *xh = (const uint32_t *)xb;
					const uint32_t nInst = xh[2], nSamp = xh[3], w = xh[4];
					const uint32_t rows = w ? ( 2 * nSamp + w - 1 ) / w : 0;
					if ( !memcmp( xb, "TGX1", 4 ) && xh[1] == 2 && nInst == h->numInstances && w == 8192 && rows > 0 && rows <= 16384
						&& (size_t)xl == 20 + (size_t)nInst * 4 ) {
						image_t *gim = R_FindImageFile( iname, IMGTYPE_COLORALPHA, IMGFLAG_CLAMPTOEDGE | IMGFLAG_NO_COMPRESSION | IMGFLAG_NOLIGHTSCALE );
						if ( gim && gim->internalFormat == GL_R16 && gim->width == (int)w && gim->height == (int)rows ) {
							tw->giXBase = (int *)ri.Hunk_Alloc( (int)( nInst * sizeof( int ) ), h_low );
							Com_Memcpy( tw->giXBase, xb + 20, (size_t)nInst * 4 );
							tw->giXImage = gim;
							ri.Printf( PRINT_ALL, "R_LoadTWorld: %s: light per vertex for the placements of repeated meshes, %u samples\n", xname, nSamp );
						} else {
							ri.Printf( PRINT_WARNING, "R_LoadTWorld: %s.dds is missing, not R16 or not the size %s names\n", iname, xname );
						}
					} else {
						ri.Printf( PRINT_WARNING, "R_LoadTWorld: %s does not match the world file\n", xname );
					}
				}
				if ( xb )
					ri.FS_FreeFile( xb );
			}
		}
	}

	// one vertex buffer and one index buffer for all meshes (all detail levels); each mesh's indexes stay relative to
	// its first vertex, which every draw passes as its base vertex
	{
		uint32_t maxVerts = 0;
		for ( i = 0; i < h->numMeshes; i++ )
			if ( fmesh[i].numVerts > maxVerts )
				maxVerts = fmesh[i].numVerts;
		s_twGL.meshScratch = (byte *)Z_Malloc( (int)( (size_t)maxVerts * TW_VERTEX_BYTES ), TAG_TEMP_WORKSPACE, qtrue );
		qglGenVertexArrays( 1, &s_twGL.vao );
		TW_BindOwnVao();
		qglGenBuffers( 1, &s_twGL.vbo );
		qglBindBuffer( GL_ARRAY_BUFFER, s_twGL.vbo );
		qglBufferData( GL_ARRAY_BUFFER, (GLsizeiptr)h->numVerts * TW_VERTEX_BYTES, NULL, GL_STATIC_DRAW );
		qglGenBuffers( 1, &s_twGL.ibo );
		qglBindBuffer( GL_ELEMENT_ARRAY_BUFFER, s_twGL.ibo );		// recorded in our vertex array, not Rend2's
		qglBufferData( GL_ELEMENT_ARRAY_BUFFER, (GLsizeiptr)h->numIndexes * sizeof( uint32_t ), findex, GL_STATIC_DRAW );
	}
	for ( i = 0; i < h->numMeshes; i++ ) {
		const twMesh_t *m = &fmesh[i];
		byte *p = s_twGL.meshScratch;

		tw->meshes[i].zmin = tw->meshes[i].zmax = fvert[m->firstVert].xyz[2];
		for ( j = 0; j < m->numVerts; j++, p += TW_VERTEX_BYTES ) {
			const twVertex_t *v = &fvert[m->firstVert + j];
			float *out = (float *)p;
			uint32_t packed = 0;
			int c;
			if ( v->xyz[2] < tw->meshes[i].zmin ) tw->meshes[i].zmin = v->xyz[2];
			if ( v->xyz[2] > tw->meshes[i].zmax ) tw->meshes[i].zmax = v->xyz[2];
			out[0] = v->xyz[0]; out[1] = v->xyz[1]; out[2] = v->xyz[2];
			out[3] = aoVerts ? aoVerts[m->firstVert + j] * ( 1.0f / 255.0f ) : 1.0f;
			if ( giVerts && giVerts[( m->firstVert + j ) * 4 + 3] ) {
				// a baked vertex carries its light instead of its openness: -( 1 + r + 256 g + 65536 b ), exact in a float
				const byte *g = giVerts + (size_t)( m->firstVert + j ) * 4;
				out[3] = -( 1.0f + (float)g[0] + 256.0f * (float)g[1] + 65536.0f * (float)g[2] );
			}
			// the normal as three signed 10-bit values (its length matters: foam meshes keep a fade factor in it)
			for ( c = 0; c < 3; c++ ) {
				const float nc = Com_Clamp( -1.0f, 1.0f, v->normal[c] );
				const int q = (int)( nc * 511.0f + ( nc >= 0.0f ? 0.5f : -0.5f ) );
				packed |= (uint32_t)( q & 1023 ) << ( 10 * c );
			}
			Com_Memcpy( out + 4, &packed, 4 );
			out[5] = v->st[0]; out[6] = v->st[1];
			if ( uv2Table[i] ) {
				Com_Memcpy( out + 7, uv2Table[i] + j * 2, 8 );		// the file is not aligned
			} else {
				out[7] = v->st[0]; out[8] = v->st[1];
			}
		}
		qglBufferSubData( GL_ARRAY_BUFFER, (GLintptr)m->firstVert * TW_VERTEX_BYTES, (GLsizeiptr)m->numVerts * TW_VERTEX_BYTES, s_twGL.meshScratch );

		// cloth fixed to metal at its lower end (banners with a weighted bar, awnings on their frame): the height
		// where the still part of the mesh meets the cloth. The cloth waves only above it (tworld.vert)
		tw->meshes[i].clothTop = tw->meshes[i].zmax;
		tw->meshes[i].clothPin = -1e9f;
		if ( m->numLods > 0 ) {
			float cMin = 1e9f, cMax = -1e9f, sTop[64];
			int nStill = 0;
			for ( j = 0; j < m->lodNumSubs[0]; j++ ) {
				const twSubmesh_t *s = &fsub[m->lodFirstSub[0] + j];
				const qboolean cloth = ( tw->anims[s->material] == 3 ) ? qtrue : qfalse;
				float lo = 1e9f, hi = -1e9f;
				uint32_t k;
				if ( ( fmat[s->material].flags & TWMAT_BLEND ) && !cloth )
					continue;
				for ( k = 0; k < s->numIndexes; k++ ) {
					const float z = fvert[m->firstVert + findex[m->firstIndex + s->firstIndex + k]].xyz[2];
					if ( z < lo ) lo = z;
					if ( z > hi ) hi = z;
				}
				if ( cloth ) {
					if ( lo < cMin ) cMin = lo;
					if ( hi > cMax ) cMax = hi;
				} else if ( nStill < 64 ) {
					sTop[nStill++] = hi;
				}
			}
			if ( cMax > cMin ) {
				tw->meshes[i].clothTop = cMax;
				for ( j = 0; j < nStill; j++ ) {
					if ( sTop[j] > cMin ) {
						const float pin = ( sTop[j] < cMax ) ? sTop[j] : cMax;
						if ( pin > tw->meshes[i].clothPin )
							tw->meshes[i].clothPin = pin;
					}
				}
			}
		}

		tw->meshes[i].numLods = m->numLods;
		for ( l = 0; l < m->numLods; l++ ) {
			tw->meshes[i].lodFirstSub[l] = m->lodFirstSub[l];
			tw->meshes[i].lodNumSubs[l] = m->lodNumSubs[l];

			for ( j = 0; j < m->lodNumSubs[l]; j++ ) {
				const twSubmesh_t *s = &fsub[m->lodFirstSub[l] + j];
				tworldSub_t *out = &tw->subs[m->lodFirstSub[l] + j];

				out->shader = shaders[s->material];
				out->tintIndex = s->material;
				out->pass = ( fmat[s->material].flags & TWMAT_BLEND ) ? 1 : 0;
				{
					const shaderStage_t *st0 = out->shader->stages[0];
					const image_t *im0 = st0 ? st0->bundle[0].image[0] : NULL;
					out->texNoScale = ( im0 && ( im0->flags & IMGFLAG_NOLIGHTSCALE ) ) ? 1.0f : 0.0f;
				}
				tw->meshes[i].lodPassMask[l] |= 1 << out->pass;
				out->surf.indexOffset = m->firstIndex + s->firstIndex;
				out->surf.numIndexes = s->numIndexes;
				out->surf.baseVertex = m->firstVert;
				out->surf.numVerts = m->numVerts;
			}
		}
	}
	ri.Hunk_FreeTempMemory( shaders );

	{
		// vertex layout of our vertex array (tworld.glsl): 0 position + openness, 1 normal, 2 both UV sets; 3 .. 9 the
		// instance record, pointed at the instance buffer when a pass draws
		Z_Free( s_twGL.meshScratch );
		s_twGL.meshScratch = NULL;
		qglEnableVertexAttribArray( 0 );
		qglVertexAttribPointer( 0, 4, GL_FLOAT, GL_FALSE, TW_VERTEX_BYTES, BUFFER_OFFSET( 0 ) );
		qglEnableVertexAttribArray( 1 );
		qglVertexAttribPointer( 1, 4, GL_INT_2_10_10_10_REV, GL_TRUE, TW_VERTEX_BYTES, BUFFER_OFFSET( 16 ) );
		qglEnableVertexAttribArray( 2 );
		qglVertexAttribPointer( 2, 4, GL_FLOAT, GL_FALSE, TW_VERTEX_BYTES, BUFFER_OFFSET( 20 ) );
		qglGenBuffers( 1, &s_twGL.instBuf );
		qglBindBuffer( GL_ARRAY_BUFFER, s_twGL.instBuf );
		s_twGL.instCap = 4u << 20;
		qglBufferData( GL_ARRAY_BUFFER, (GLsizeiptr)s_twGL.instCap, NULL, GL_STREAM_DRAW );
		for ( j = 0; j < 7; j++ ) {
			qglEnableVertexAttribArray( 3 + j );
			qglVertexAttribDivisor( 3 + j, 1 );
		}
		TW_PointInstanceAttribs( 0 );
		qglGenBuffers( 1, &s_twGL.ubo );
		qglBindBuffer( GL_UNIFORM_BUFFER, s_twGL.ubo );
		s_twGL.uboCap = 64u << 10;
		qglBufferData( GL_UNIFORM_BUFFER, (GLsizeiptr)s_twGL.uboCap, NULL, GL_STREAM_DRAW );
		// back to Rend2's state
		qglBindVertexArray( (GLuint)s_twGL.prevVao );
		qglBindBuffer( GL_ARRAY_BUFFER, 0 );
		glState.currentVBO = NULL;
		qglBindBuffer( GL_UNIFORM_BUFFER, glState.currentGlobalUBO );
		GL_CheckErrors();
	}

	for ( i = 0; i < h->numSubmeshes; i++ )
		tw->subOrder[i] = i;
	s_sortSubs = tw->subs;
	qsort( tw->subOrder, h->numSubmeshes, sizeof( int ), TW_CompareSubs );

	for ( i = 0; i < h->numInstances; i++ ) {
		const twInstance_t *in = &finst[i];
		tworldInst_t *out = &tw->instances[i];
		float *mm = out->matrix;

		out->mesh = in->mesh;
		mm[0] = in->m[0];  mm[1] = in->m[4];  mm[2] = in->m[8];   mm[3] = 0.0f;
		mm[4] = in->m[1];  mm[5] = in->m[5];  mm[6] = in->m[9];   mm[7] = 0.0f;
		mm[8] = in->m[2];  mm[9] = in->m[6];  mm[10] = in->m[10]; mm[11] = 0.0f;
		mm[12] = in->m[3]; mm[13] = in->m[7]; mm[14] = in->m[11]; mm[15] = 1.0f;
		VectorCopy( in->center, out->center );
		out->radius = in->radius;
	}

	ri.Printf( PRINT_ALL, "R_LoadTWorld: %s: %u meshes, %u submeshes, %u instances, %u materials, %u verts, %u tris (all detail levels), %.1f MB file, %i ms\n",
		name, h->numMeshes, h->numSubmeshes, h->numInstances, h->numMaterials, h->numVerts, h->numIndexes / 3,
		len / ( 1024.0f * 1024.0f ), ri.Milliseconds() - startTime );

	numInstFile = h->numInstances;		// the header lives in the file buffer, which is released next
	ri.FS_FreeFile( buffer );
	if ( aoBuf )
		ri.FS_FreeFile( aoBuf );
	if ( giBuf )
		ri.FS_FreeFile( giBuf );
	if ( uv2Buf )
		ri.FS_FreeFile( uv2Buf );
	ri.Hunk_FreeTempMemory( uv2Table );
	{
		// optional sky occlusion: "TSKY", version 1, placement count, then one byte per placement
		char kname[MAX_QPATH];
		byte *kbuf = NULL;
		long klen;
		COM_StripExtension( bspName, kname, sizeof( kname ) );
		Q_strcat( kname, sizeof( kname ), ".tsky" );
		klen = ri.FS_ReadFile( kname, (void **)&kbuf );
		if ( klen >= 12 && kbuf && !memcmp( kbuf, "TSKY", 4 ) && ( (const uint32_t *)kbuf )[1] == 1
			&& ( (const uint32_t *)kbuf )[2] == numInstFile && (size_t)klen == 12 + (size_t)numInstFile ) {
			tw->skyOcc = (byte *)ri.Hunk_Alloc( numInstFile + 1, h_low );
			Com_Memcpy( tw->skyOcc, kbuf + 12, numInstFile );
			ri.Printf( PRINT_ALL, "R_LoadTWorld: %s: sky occlusion for %u placements\n", kname, numInstFile );
		}
		if ( kbuf )
			ri.FS_FreeFile( kbuf );
	}
	TW_BuildCells( tw );
	{
		// optional interior visibility: "TPRT", version 1, count, six floats (box), then six floats per opening
		char pname[MAX_QPATH];
		byte *pbuf = NULL;
		long plen;
		COM_StripExtension( bspName, pname, sizeof( pname ) );
		Q_strcat( pname, sizeof( pname ), ".tportal" );
		plen = ri.FS_ReadFile( pname, (void **)&pbuf );
		if ( plen >= 36 && pbuf && !memcmp( pbuf, "TPRT", 4 ) && ( (const uint32_t *)pbuf )[1] == 1 ) {
			const uint32_t n = ( (const uint32_t *)pbuf )[2];
			if ( n <= 256 && (size_t)plen == 36 + (size_t)n * 24 ) {
				Com_Memcpy( tw->portalMins, pbuf + 12, 12 );
				Com_Memcpy( tw->portalMaxs, pbuf + 24, 12 );
				Com_Memcpy( tw->portals, pbuf + 36, n * 24 );
				tw->numPortals = (int)n;
				tw->hasPortal = qtrue;
				ri.Printf( PRINT_ALL, "R_LoadTWorld: %s: interior box with %i openings\n", pname, tw->numPortals );
			}
		}
		if ( pbuf )
			ri.FS_FreeFile( pbuf );
	}
	{
		// optional local lights: "TLGT", version 1, count, then 8 floats per light
		char lname[MAX_QPATH];
		byte *lbuf = NULL;
		long llen;
		COM_StripExtension( bspName, lname, sizeof( lname ) );
		Q_strcat( lname, sizeof( lname ), ".tlights" );
		llen = ri.FS_ReadFile( lname, (void **)&lbuf );
		if ( llen >= 12 && lbuf ) {
			const uint32_t n = ( (const uint32_t *)lbuf )[2];
			if ( !memcmp( lbuf, "TLGT", 4 ) && ( (const uint32_t *)lbuf )[1] == 1 && n <= 4096 && (size_t)llen == 12 + (size_t)n * 32 ) {
				tw->lights = (float *)ri.Hunk_Alloc( (int)( n * 32 + 4 ), h_low );
				Com_Memcpy( tw->lights, lbuf + 12, n * 32 );
				tw->numLights = (int)n;
				ri.Printf( PRINT_ALL, "R_LoadTWorld: %s: %i local lights\n", lname, tw->numLights );
			}
		}
		if ( lbuf )
			ri.FS_FreeFile( lbuf );
	}
	R_LoadTWorldShadow( tw, bspName );
	R_LoadTWorldLampOcclusion( tw, bspName );
	R_LoadTWorldPBR( tw, bspName );
	R_LoadTWorldLayers( tw, bspName );
	s_tworld = tw;
	{
		// [Rend2] load diagnostics: GL errors left behind and the free video memory (NVIDIA only)
		GLenum err;
		GLint freeKB = -1;
		int nErr = 0;
		while ( ( err = qglGetError() ) != GL_NO_ERROR && nErr < 16 ) {
			ri.Printf( PRINT_WARNING, "R_LoadTWorld: GL error 0x%x after loading\n", err );
			nErr++;
		}
		if ( Q_stristr( glConfigExt.originalExtensionString, "GL_NVX_gpu_memory_info" ) )
			qglGetIntegerv( 0x9049 /* GL_GPU_MEMORY_INFO_CURRENT_AVAILABLE_VIDMEM_NVX */, &freeKB );
		ri.Printf( PRINT_ALL, "R_LoadTWorld: loaded; %d GL errors, %d MB video memory free\n", nErr, freeKB / 1024 );
	}
}

// the baked sky and bounce light at a point (source units), from the nearest height slot of its grid cell
static qboolean TW_GridLight( const tworld_t *tw, const vec3_t p, vec3_t out )
{
	const int cx0 = (int)floorf( ( p[0] - tw->mins[0] ) / TW_GI_CELL ), cy0 = (int)floorf( ( p[1] - tw->mins[1] ) / TW_GI_CELL );
	float best = 200.0f;		// further than this above or below: no value (a hall above buried terrain keeps the interior light)
	int ring, dx, dy, k, found = -1;

	if ( !tw->giGridZ )
		return qfalse;
	for ( ring = 0; ring < 2 && found < 0; ring++ ) {
		for ( dy = -ring; dy <= ring; dy++ ) {
			for ( dx = -ring; dx <= ring; dx++ ) {
				const int cx = cx0 + dx, cy = cy0 + dy;
				if ( cx < 0 || cy < 0 || cx >= tw->giGridW || cy >= tw->giGridH )
					continue;
				for ( k = 0; k < 4; k++ ) {
					const int e = ( cy * tw->giGridW + cx ) * 4 + k;
					float d;
					if ( tw->giGridZ[e] == TW_GI_EMPTY )
						continue;
					d = fabsf( ( tw->giGridZ[e] + 0.5f ) * TW_GI_SLOT - p[2] );
					if ( d < best ) {
						best = d; found = e;
					}
				}
			}
		}
	}
	if ( found < 0 )
		return qfalse;
	for ( k = 0; k < 3; k++ ) {
		const float v = tw->giGridRGB[found * 3 + k] * ( 1.0f / 255.0f );
		out[k] = v * v * 2.0f;
	}
	return qtrue;
}

/*
=================
R_TWorldEntityLight

Entity lighting on a map whose BSP has no light grid: use the cooked world's sun and ambient colour, so
players and other models are shaded like the geometry around them (same response curve in both shaders).
With a baked sun shadow map the sun part is scaled by how much of the entity sees the sun (five lookups
around its origin, so the change at a shadow edge is gradual).
=================
*/
qboolean R_TWorldEntityLight( trRefEntity_t *ent )
{
	float scale;

	if ( !s_tworld || !r_tworld || !r_tworld->integer )
		return qfalse;

	scale = 255.0f * tr.identityLight * r_tworldLight->value;
	VectorScale( s_tworld->ambientColor, scale, ent->ambientLight );
	VectorScale( s_tworld->sunColor, scale, ent->directedLight );
	VectorCopy( s_tworld->sunDir, ent->lightDir );
	if ( r_tworldSourceLight->integer && s_tworld->giInst ) {
		// source light: the ambient part from the baked light around the model. The ambient colour stands for
		// open shade on the ground, which the bake gives 0.199 (green) in source units: 0.74 * light ^ ( 1 / 2.2 ).
		vec3_t l;
		const float *o = ent->e.origin, *mn = s_tworld->portalMins, *mx = s_tworld->portalMaxs;
		// not inside (or in a doorway of) the interior: its floors stand above buried, unlit ground
		const qboolean interior = (qboolean)( s_tworld->hasPortal && o[0] > mn[0] - 200.0f && o[1] > mn[1] - 200.0f && o[2] > mn[2] - 200.0f
			&& o[0] < mx[0] + 200.0f && o[1] < mx[1] + 200.0f && o[2] < mx[2] + 200.0f );
		if ( !interior && TW_GridLight( s_tworld, ent->e.origin, l ) ) {
			ent->ambientLight[0] = 0.74f * powf( l[0], 1.0f / 2.2f ) * scale;
			ent->ambientLight[1] = 0.74f * powf( l[1], 1.0f / 2.2f ) * scale;
			ent->ambientLight[2] = 0.74f * powf( l[2], 1.0f / 2.2f ) * scale;
		}
	}

	if ( s_tworld->shadowImage && r_tworldShadows->value > 0.0f ) {
		static const float ofs[5][3] = { { 0, 0, 24 }, { 20, 0, 8 }, { -20, 0, 8 }, { 0, 20, 40 }, { 0, -20, 40 } };
		const float strength = ( r_tworldShadows->value > 1.0f ) ? 1.0f : r_tworldShadows->value;
		float vis = 0.0f;
		vec3_t p;
		int i;
		for ( i = 0; i < 5; i++ ) {
			VectorAdd( ent->e.origin, ofs[i], p );
			vis += TW_SunVisibility( s_tworld, p );
		}
		VectorScale( ent->directedLight, 1.0f - strength * ( 1.0f - vis * 0.2f ), ent->directedLight );
	}
	return qtrue;
}

/*
=================
R_AddTWorldSurface

Front end: one draw surface for the whole cooked world, and its bounds added
to the visible bounds so the far plane covers it.
=================
*/
void R_AddTWorldSurface( void )
{
	if ( !s_tworld || !r_tworld || !r_tworld->integer )
		return;

	AddPointToBounds( s_tworld->mins, tr.viewParms.visBounds[0], tr.viewParms.visBounds[1] );
	AddPointToBounds( s_tworld->maxs, tr.viewParms.visBounds[0], tr.viewParms.visBounds[1] );

	R_AddDrawSurf( &s_tworld->surfaceType, REFENTITYNUM_WORLD, tr.defaultShader, 0, 0, 0, 0 );

	if ( s_tworld->blendSortShader )
		R_AddDrawSurf( &s_tworld->blendSurfaceType, REFENTITYNUM_WORLD, s_tworld->blendSortShader, 0, 0, 0, 0 );
}

/*
=================
RB_TWorldInstanced

Instanced path: cull and pick detail levels as usual, then group the visible
placements by (mesh level, material) range, write one 64-byte record per
placement into the per-frame buffer and issue one instanced draw per group.
Returns qfalse only when the path is not available.
=================
*/
// the vertex and fragment shaders' block "Entity" (std140): the same layout as NicJK's vkUniformEntity_t
typedef struct {
	float	ambientLight[4];		// rgb ambient, a: time
	float	directedLight[4];		// rgb sun, a: 1 = the finer shadow map is on
	float	localLightOrigin[4];	// xyz towards the sun
	float	localViewOrigin[4];		// x intensity, y 1/gamma, z overbright scale (textures that skipped the light scale)
	float	modelMatrix[16];		// sun shadow map transform and settings, see tworld.vert
} twEntityBlock_t;					// 128 bytes

typedef struct {
	float	row0[4], row1[4], row2[4];
	float	tint[4];
	float	params[4];		// x: detail repeats per unit of UV
	float	lamps[4];		// lamps that reach the placement: two indices + 1 per value (a + 4096 * b), 0 = none
	float	gi[4];			// baked sky and bounce light of the placement per unit of the facing factor; a = 1: valid
} twInstData_t;				// 112 bytes (the instance attributes' stride, TW_PointInstanceAttribs)

// r_tworldThreadsCheck: the threaded results compared with the one-thread path every frame (a debug aid; the scratch
// buffers exist only while it is on)
static struct {
	int				*inst, *mesh;
	byte			*lod;
	int				capInst;
	twInstData_t	*data;
	int				capData;
	int				cullViews, cullBad, fillPasses, fillBad;
} s_twCheck;

static qboolean TW_CheckAlloc( const int numInst, const int numRecords ) {
	if ( numInst > s_twCheck.capInst ) {
		if ( s_twCheck.inst ) {
			Z_Free( s_twCheck.inst ); Z_Free( s_twCheck.mesh ); Z_Free( s_twCheck.lod );
		}
		s_twCheck.inst = (int *)Z_Malloc( sizeof( int ) * numInst, TAG_GENERAL, qfalse );
		s_twCheck.mesh = (int *)Z_Malloc( sizeof( int ) * numInst, TAG_GENERAL, qfalse );
		s_twCheck.lod = (byte *)Z_Malloc( numInst, TAG_GENERAL, qfalse );
		s_twCheck.capInst = numInst;
	}
	if ( numRecords > s_twCheck.capData ) {
		if ( s_twCheck.data )
			Z_Free( s_twCheck.data );
		s_twCheck.capData = numRecords + numRecords / 2;
		s_twCheck.data = (twInstData_t *)Z_Malloc( sizeof( twInstData_t ) * s_twCheck.capData, TAG_GENERAL, qfalse );
	}
	return qtrue;
}

static void TW_CheckFree( void ) {
	if ( s_twCheck.inst ) {
		Z_Free( s_twCheck.inst ); Z_Free( s_twCheck.mesh ); Z_Free( s_twCheck.lod );
	}
	if ( s_twCheck.data )
		Z_Free( s_twCheck.data );
	Com_Memset( &s_twCheck, 0, sizeof( s_twCheck ) );
}

// one placement's record for one material range of the instanced path
static inline void TW_WriteInstRecord( const tworld_t *tw, twInstData_t *out, const int instIndex, const tworldMesh_t *mesh, const tworldSub_t *sub, const float *m, const qboolean usePbr, const int lod )
{
	out->row0[0] = m[0]; out->row0[1] = m[4]; out->row0[2] = m[8];  out->row0[3] = m[12];
	out->row1[0] = m[1]; out->row1[1] = m[5]; out->row1[2] = m[9];  out->row1[3] = m[13];
	out->row2[0] = m[2]; out->row2[1] = m[6]; out->row2[2] = m[10]; out->row2[3] = m[14];
	VectorCopy( tw->tints[sub->tintIndex], out->tint );
	out->tint[3] = tw->alphas[sub->tintIndex];
	out->params[0] = tw->details[sub->tintIndex];
	out->params[1] = sub->texNoScale + ( ( s_twLayered && tw->layerOf && tw->layerOf[sub->tintIndex] ) ? 1024.0f * 253.0f : tw->tilePacks[sub->tintIndex] );
	if ( tw->instLamps ) {
		const float *il = tw->instLamps[instIndex];
		out->lamps[0] = il[0]; out->lamps[1] = il[1]; out->lamps[2] = il[2]; out->lamps[3] = il[3];
	} else {
		out->lamps[0] = out->lamps[1] = out->lamps[2] = out->lamps[3] = 0.0f;
	}
	if ( tw->giXBase && tw->giXBase[instIndex] >= 0 && tw->giInst && tw->giInst[instIndex * 4 + 3] ) {
		// its own light per vertex: the first sample's number in two exact parts, a = 2
		out->gi[0] = (float)( tw->giXBase[instIndex] & 4095 ); out->gi[1] = (float)( tw->giXBase[instIndex] >> 12 );
		out->gi[2] = (float)sub->surf.baseVertex;		// [Rend2] gl_VertexID counts from the shared buffer's start: the shader subtracts this
		out->gi[3] = 2.0f;
	} else if ( tw->giInst && tw->giInst[instIndex * 4 + 3] ) {
		const byte *g = tw->giInst + instIndex * 4;
		out->gi[0] = g[0] * g[0] * ( 2.0f / 65025.0f ); out->gi[1] = g[1] * g[1] * ( 2.0f / 65025.0f ); out->gi[2] = g[2] * g[2] * ( 2.0f / 65025.0f );
		out->gi[3] = 1.0f;
	} else {
		out->gi[0] = out->gi[1] = out->gi[2] = out->gi[3] = 0.0f;
	}
	// animation type, plus the placement's sky occlusion in the fraction (0 .. 0.98)
	out->params[2] = (float)tw->anims[sub->tintIndex] + ( tw->skyOcc ? tw->skyOcc[instIndex] * ( 0.98f / 255.0f ) : 0.0f );
	// material flags 16 (leaves let light through), 32 (the source reads the normal map as sRGB) and 64 (clear
	// glass) ride on the animation type, so swaying vegetation, whose fourth value is its base height, has them too
	if ( tw->pbrPacks )
		out->params[2] += (float)( (int)( tw->pbrPacks[sub->tintIndex] * ( 1.0f / 65536.0f ) ) & 112 );
	if ( tw->anims[sub->tintIndex] == 0 || tw->anims[sub->tintIndex] >= 6 ) {
		// physically based path: packed material values; a normal map takes the second texture slot
		out->params[3] = tw->pbrPacks[sub->tintIndex];
		if ( usePbr && out->params[0] <= 0.0f && tw->pbrImages[sub->tintIndex] && ( (int)tw->tilePacks[sub->tintIndex] >> 10 ) != 254 )
			out->params[0] = -tw->pbrScales[sub->tintIndex];
	}
	else if ( tw->anims[sub->tintIndex] == 4 )
		out->params[3] = sub->shader->stages[1] ? 1.0f : 0.0f;		// foam: a second noise texture is present
	else if ( tw->anims[sub->tintIndex] == 3 ) {
		// cloth: the top of its cloth, plus 4096 * ( 1 + length down to the still part holding it ) when one does
		const float top = mesh->clothTop;
		float n = 0.0f;
		if ( mesh->clothPin > -1e8f && top < 2000.0f && top > -2000.0f )
			n = 1.0f + floorf( top - mesh->clothPin + 0.5f );
		out->params[3] = top + 4096.0f * n;
	}
	else
		out->params[3] = mesh->zmin;
	if ( lod > s_twShadowFineLod )
		out->params[2] += 128.0f;		// flag 128: coarse mesh, sun shadow from the main map only (tworld.frag)
	if ( s_twLodDebug && lod > 0 ) {
		// debug view: detail level 1 green, level 2 red
		out->tint[0] = ( lod == 1 ) ? 0.3f : 1.0f;
		out->tint[1] = ( lod == 1 ) ? 1.0f : 0.25f;
		out->tint[2] = 0.25f;
	}
}

// the instance-data job: visible placements job * chunk .. (job + 1) * chunk - 1, written at the cursors counted for this job
typedef struct {
	const tworld_t	*tw;
	twInstData_t	*data;
	int				pass, numVis, chunk, stride;
	qboolean		usePbr;
} twFillCtx_t;

static void TW_FillJob( void *ctx, int job )
{
	const twFillCtx_t	*c = (const twFillCtx_t *)ctx;
	const tworld_t		*tw = c->tw;
	int					*cursor = tw->fillCount + job * c->stride;
	const int			end = ( job + 1 ) * c->chunk < c->numVis ? ( job + 1 ) * c->chunk : c->numVis;
	int					i, j;

	for ( i = job * c->chunk; i < end; i++ ) {
		const tworldInst_t *inst = &tw->instances[tw->visInst[i]];
		const tworldMesh_t *mesh = &tw->meshes[inst->mesh];
		const int lod = tw->visLod[i];
		for ( j = 0; j < mesh->lodNumSubs[lod]; j++ ) {
			const int s = mesh->lodFirstSub[lod] + j;
			const tworldSub_t *sub = &tw->subs[s];
			if ( sub->pass != c->pass || !sub->surf.numIndexes )
				continue;
			TW_WriteInstRecord( tw, &c->data[cursor[s]++], tw->visInst[i], mesh, sub, inst->matrix, c->usePbr, lod );
		}
	}
}

// the view tests of one view (pass 0), shared by every culling job
typedef struct {
	tworld_t		*tw;
	const cplane_t	*frustum;
	const float		*viewOrg;
	const float		**act;		// openings that count for this view
	int				numAct;
	qboolean		cull, inside;
	float			cullSize, kCull, kLod1, kLod2, lodMinDist;
	float			hystUp, hystDown;	// LOD hysteresis: 1 + h and 1 - h (both 1 when off)
	qboolean		writeState;			// the player's view: remember each decision in lodState
} twCullCtx_t;

/*
Tests the placements of cells cellFirst .. cellEnd - 1 against the view and writes the ones that pass, with their
detail level and distance bucket, to sortInst / sortMesh / sortLod / visKey from index outBase on (the first record
index of those cells, so jobs never overlap). Returns how many it wrote; *smallOut counts the ones too small to draw, *switchOut the ones whose decision changed.

LOD hysteresis (r_tworldLodHysteresis h > 0): every switch distance T (between two detail levels, or between drawn and
too small) becomes a band. A placement on the finer side (or drawn) moves to the coarser side (or out) only beyond
T * (1 + h); one on the coarser side comes back only nearer than T * (1 - h). So a placement near a switch distance no
longer flips back and forth with small camera moves, and turning away and back keeps its level. The decision is
remembered per placement (lodState) by the player's view only; mirrors and portals read it. A cell is written by one
job only, so the jobs never write the same placement.
*/
static int TW_CullCells( const twCullCtx_t *c, const int cellFirst, const int cellEnd, const int outBase, int *smallOut, int *switchOut )
{
	tworld_t		*tw = c->tw;
	const cplane_t	*frustum = c->frustum;
	const float		*viewOrg = c->viewOrg;
	const float		**act = c->act;
	const int		numAct = c->numAct;
	const qboolean	cull = c->cull, inside = c->inside;
	const float		cullSize = c->cullSize, kCull = c->kCull, kLod1 = c->kLod1, kLod2 = c->kLod2, lodMinDist = c->lodMinDist;
	const float		hUp = c->hystUp, hDown = c->hystDown;
	const float		hUp2 = hUp * hUp, hDown2 = hDown * hDown;
	const qboolean	hyst = (qboolean)( hUp > 1.0f );
	const float		cellCullSize = hyst ? cullSize / hUp : cullSize;	// a drawn placement stays until T * (1 + h)
	byte			*state = tw->lodState;
	const qboolean	writeState = c->writeState;
	int				ci, k, p, n = 0, nSmall = 0, nSwitch = 0;

	for ( ci = cellFirst; ci < cellEnd; ci++ ) {
		const twCell_t *cell = &tw->cells[ci];
		const twCullRec_t *rec = &tw->cullRecs[cell->first];
		qboolean testEach = cull;			// qfalse when the whole cell lies inside the view
		if ( cull ) {
			vec3_t cd;
			float cdist;
			float minSide = 1e30f;
			for ( p = 0; p < 4; p++ ) {
				const float side = DotProduct( cell->center, frustum[p].normal ) - frustum[p].dist;
				if ( side < -cell->radius )
					break;
				if ( side < minSide )
					minSide = side;
			}
			if ( p < 4 )
				continue;
			if ( minSide > cell->radius )
				testEach = qfalse;
			// too far for even the largest placement of the cell to pass the size test
			VectorSubtract( cell->center, viewOrg, cd );
			cdist = VectorLength( cd ) - cell->radius;
			if ( cdist > 1.0f && cell->maxInstRadius < cellCullSize * cdist ) {
				nSmall += cell->count;
				continue;
			}
		}
		if ( inside && cell->maxInstRadius < 1500.0f ) {
			// a whole cell outside the interior that cannot be seen through any opening
			const float m = cell->radius + 150.0f;
			if ( cell->center[0] < tw->portalMins[0] - m || cell->center[0] > tw->portalMaxs[0] + m
				|| cell->center[1] < tw->portalMins[1] - m || cell->center[1] > tw->portalMaxs[1] + m ) {
				vec3_t cd2;
				int pi;
				VectorSubtract( cell->center, viewOrg, cd2 );
				for ( pi = 0; pi < numAct; pi++ ) {
					const float *po = act[pi];
					const int ax = ( po[0] > 0.5f ) ? 1 : 0, ox = 1 - ax;
					float tt, grow;
					if ( fabsf( cd2[ax] ) < 1e-3f )
						break;				// cannot tell: keep the cell
					tt = ( po[1] - viewOrg[ax] ) / cd2[ax];
					if ( tt <= 0.0f )
						continue;
					if ( tt > 1.0f )
						tt = 1.0f;
					grow = cell->radius * tt + 16.0f;
					if ( fabsf( viewOrg[ox] + cd2[ox] * tt - po[2] ) < po[4] + grow )
						break;
				}
				if ( pi == numAct ) {
					nSmall += cell->count;
					continue;
				}
			}
		}
		for ( k = 0; k < cell->count; k++, rec++ ) {
			vec3_t	d;
			float	d2, t;
			int		lod = 0;

			if ( testEach ) {
				for ( p = 0; p < 4; p++ ) {
					if ( DotProduct( rec->center, frustum[p].normal ) - frustum[p].dist < -rec->radius )
						break;
				}
				if ( p < 4 )
					continue;
			}
			VectorSubtract( rec->center, viewOrg, d );
			// (placements that are themselves enclosed belong to the interior wherever they stand)
			if ( inside && rec->radius < 1500.0f && !( tw->skyOcc && tw->skyOcc[rec->inst] >= 120 ) ) {
				const float m = rec->radius + 150.0f;
				if ( rec->center[0] < tw->portalMins[0] - m || rec->center[0] > tw->portalMaxs[0] + m
					|| rec->center[1] < tw->portalMins[1] - m || rec->center[1] > tw->portalMaxs[1] + m
					|| rec->center[2] < tw->portalMins[2] - m || rec->center[2] > tw->portalMaxs[2] + m ) {
					// outside the interior: visible only through an opening. The line from the eye to the placement
					// must cross the opening's plane inside its rectangle, grown by the placement's radius.
					int pi;
					for ( pi = 0; pi < numAct; pi++ ) {
						const float *po = act[pi];
						const int ax = ( po[0] > 0.5f ) ? 1 : 0, ox = 1 - ax;
						const float den = d[ax];
						float tt, hx, hz, grow;
						if ( fabsf( den ) < 1e-3f )
							continue;
						tt = ( po[1] - viewOrg[ax] ) / den;
						if ( tt <= 0.0f || tt > 1.0f )
							continue;
						grow = rec->radius * tt + 16.0f;
						hx = viewOrg[ox] + d[ox] * tt - po[2];
						hz = viewOrg[2] + d[2] * tt - po[3];
						if ( fabsf( hx ) < po[4] + grow && fabsf( hz ) < po[5] + grow )
							break;
					}
					if ( pi == numAct ) {
						nSmall++;
						continue;
					}
				}
			}
			d2 = DotProduct( d, d );
			t = rec->radius + 1.0f;
			if ( d2 > t * t ) {
				// hysteresis: the squared-distance factor of each switch, from the last decision (1 without one)
				const int prev = hyst ? state[rec->inst] : TW_STATE_UNKNOWN;
				const int prevLevel = ( prev == TW_STATE_SMALL ) ? 3 : prev;	// too small counts as coarser than every level
				float f;
				t = rec->radius * kCull;
				f = ( prev == TW_STATE_UNKNOWN ) ? 1.0f : ( prev == TW_STATE_SMALL ? hDown2 : hUp2 );
				if ( kCull > 0.0f && d2 > t * t * f ) {
					nSmall++;
					if ( writeState && state[rec->inst] != TW_STATE_SMALL ) {
						if ( state[rec->inst] != TW_STATE_UNKNOWN )
							nSwitch++;
						state[rec->inst] = TW_STATE_SMALL;
					}
					continue;
				}
				// solid meshes: no reduced level nearer than lodMinDist (the second one not nearer than 3 x that). A short
				// balustrade piece has the same balusters as a long one and must not lose them five times sooner.
				t = rec->radius * kLod2;
				if ( rec->pad && t < lodMinDist * 3.0f )
					t = lodMinDist * 3.0f;
				f = ( prev == TW_STATE_UNKNOWN ) ? 1.0f : ( prevLevel >= 2 ? hDown2 : hUp2 );
				if ( rec->numLods > 2 && d2 > t * t * f )
					lod = 2;
				else {
					t = rec->radius * kLod1;
					if ( rec->pad && t < lodMinDist )
						t = lodMinDist;
					f = ( prev == TW_STATE_UNKNOWN ) ? 1.0f : ( prevLevel >= 1 ? hDown2 : hUp2 );
					if ( rec->numLods > 1 && d2 > t * t * f )
						lod = 1;
				}
			}
			if ( writeState && state[rec->inst] != (byte)lod ) {
				if ( state[rec->inst] != TW_STATE_UNKNOWN )
					nSwitch++;
				state[rec->inst] = (byte)lod;
			}
			{
				const int at = outBase + n;
				// bucket = exponent of the squared distance to the placement's near side, two buckets per doubling
				float nearD = sqrtf( d2 ) - rec->radius;
				uint32_t bits;
				int b;
				tw->sortInst[at] = rec->inst;
				tw->sortMesh[at] = rec->mesh;
				tw->sortLod[at] = (byte)lod;
				if ( nearD < 1.0f ) nearD = 1.0f;
				Com_Memcpy( &bits, &nearD, 4 );
				b = (int)( bits >> 22 ) - ( 127 << 1 );
				tw->visKey[at] = (uint32_t)( b < 0 ? 0 : ( b > 63 ? 63 : b ) );
			}
			n++;
		}
	}
	*smallOut = nSmall;
	*switchOut = nSwitch;
	return n;
}

static void TW_CullJob( void *ctx, int job )
{
	const twCullCtx_t *c = (const twCullCtx_t *)ctx;
	tworld_t *tw = c->tw;
	tw->cullJobCount[job] = TW_CullCells( c, tw->cullJobFirst[job], tw->cullJobFirst[job + 1], tw->cullJobBase[job], &tw->cullJobSmall[job], &tw->cullJobSwitch[job] );
}

static qboolean RB_TWorldInstanced( tworld_t *tw, const int pass )
{
	const cplane_t	*frustum = backEnd.viewParms.frustum;
	const qboolean	cull = (qboolean)( !r_nocull->integer );
	const float		cullSize = r_tworldCullSize->value;
	const float		lodSize1 = r_tworldLodSize1->value;
	const float		lodSize2 = r_tworldLodSize2->value;
	const float		light = r_tworldLight->value;
	const float		*viewOrg = backEnd.viewParms.ori.origin;
	const int		mirror = ( backEnd.viewParms.isMirror ) ? 1 : 0;
	int				i, j, p, ci, k, numVis = 0, total = 0, run = 0, draws = 0, indexes = 0, numDrawList = 0;
	const qboolean	usePbr = (qboolean)( r_tworldPBR->integer != 0 );
	twInstData_t	*data;
	twEntityBlock_t	u = {};
	float			m[48] = {};		// the TWorld block (camera, sky, haze, lamps)

	if ( pass == 0 ) {
		tw->c_instances = tw->c_draws = tw->c_indexes = tw->c_small = tw->c_uboFail = 0;
		tw->c_lod[0] = tw->c_lod[1] = tw->c_lod[2] = 0;
	}

	const double tA = TW_Now();
	Com_Memset( tw->batchCount, 0, sizeof( int ) * tw->numSubs );

	if ( pass == 0 ) {
		// view tests, once per view. size = radius / ( distance - radius ) < limit  <=>  distance > radius * ( 1 + limit ) / limit
		const float kCull = ( cullSize > 0.0f ) ? ( 1.0f + cullSize ) / cullSize : 0.0f;
		const float kLod1 = ( lodSize1 > 0.0f ) ? ( 1.0f + lodSize1 ) / lodSize1 : 1e30f;
		const float kLod2 = ( lodSize2 > 0.0f ) ? ( 1.0f + lodSize2 ) / lodSize2 : 1e30f;
		int nAll = 0;
		// openings that count for this view: doors always, windows while they are near (the nearest 24)
		const float	*act[40];
		int		numAct = 0;
		// camera inside the interior box (not for mirror or portal views)
		const qboolean inside = (qboolean)( tw->hasPortal && r_tworldPortal->integer && !backEnd.viewParms.isPortal
			&& viewOrg[0] > tw->portalMins[0] && viewOrg[0] < tw->portalMaxs[0] && viewOrg[1] > tw->portalMins[1] && viewOrg[1] < tw->portalMaxs[1]
			&& viewOrg[2] > tw->portalMins[2] && viewOrg[2] < tw->portalMaxs[2] );
		if ( inside ) {
			float	wd[24];
			int		wi[24], nw = 0, q, q2;
			for ( q = 0; q < tw->numPortals; q++ ) {
				const float *po = tw->portals[q];
				const int ax = ( po[0] > 0.5f ) ? 1 : 0, ox = 1 - ax;
				float dx, dy, dz, dd;
				if ( po[5] > 150.0f ) {
					if ( numAct < 16 )
						act[numAct++] = po;
					continue;
				}
				dx = po[1] - viewOrg[ax]; dy = po[2] - viewOrg[ox]; dz = po[3] - viewOrg[2];
				dd = dx * dx + dy * dy + dz * dz;
				if ( dd > 3000.0f * 3000.0f )
					continue;
				// keep the 24 nearest
				for ( q2 = nw; q2 > 0 && wd[q2 - 1] > dd; q2-- ) {
					if ( q2 < 24 ) { wd[q2] = wd[q2 - 1]; wi[q2] = wi[q2 - 1]; }
				}
				if ( q2 < 24 ) {
					wd[q2] = dd; wi[q2] = q;
					if ( nw < 24 ) nw++;
				}
			}
			for ( q = 0; q < nw; q++ )
				act[numAct++] = tw->portals[wi[q]];
		}
		{
			// the view tests: on the worker threads in jobs of whole cells (r_tworldThreads), or in one run here
			twCullCtx_t	cc;
			int			numJobs = 1, jb, b;
			int			cnt[65];
			cc.tw = tw; cc.frustum = frustum; cc.viewOrg = viewOrg; cc.act = act; cc.numAct = numAct;
			cc.cull = cull; cc.inside = inside; cc.cullSize = cullSize; cc.kCull = kCull; cc.kLod1 = kLod1; cc.kLod2 = kLod2; cc.lodMinDist = r_tworldLodMinDist->value;
			{
				const float h = Com_Clamp( 0.0f, 0.5f, r_tworldLodHysteresis->value );
				cc.hystUp = 1.0f + h; cc.hystDown = 1.0f - h;
			}
			cc.writeState = (qboolean)( !backEnd.viewParms.isPortal && !( backEnd.refdef.rdflags & RDF_NOWORLDMODEL ) );
			TW_PoolSize( r_tworldThreads->integer );
			if ( s_twPool.numThreads && tw->numCullJobs > 1 ) {
				numJobs = tw->numCullJobs;
				TW_PoolRun( TW_CullJob, &cc, numJobs );
			} else {
				tw->cullJobBase[0] = 0;
				tw->cullJobCount[0] = TW_CullCells( &cc, 0, tw->numCells, 0, &tw->cullJobSmall[0], &tw->cullJobSwitch[0] );
			}
			// counting sort, nearest first, over the jobs' results in job order (the order of the cells)
			Com_Memset( cnt, 0, sizeof( cnt ) );
			for ( jb = 0; jb < numJobs; jb++ ) {
				const int base = tw->cullJobBase[jb], end = base + tw->cullJobCount[jb];
				for ( k = base; k < end; k++ )
					cnt[tw->visKey[k] + 1]++;
				nAll += tw->cullJobCount[jb];
				tw->c_small += tw->cullJobSmall[jb];
				if ( cc.writeState )
					tw->c_lodSwitch += tw->cullJobSwitch[jb];
			}
			for ( b = 1; b < 65; b++ )
				cnt[b] += cnt[b - 1];
			for ( jb = 0; jb < numJobs; jb++ ) {
				const int base = tw->cullJobBase[jb], end = base + tw->cullJobCount[jb];
				for ( k = base; k < end; k++ ) {
					const int at = cnt[tw->visKey[k]]++;
					tw->visAllInst[at] = tw->sortInst[k];
					tw->visAllMesh[at] = tw->sortMesh[k];
					tw->visAllLod[at] = tw->sortLod[k];
				}
			}
			if ( numJobs > 1 && r_tworldThreadsCheck->integer && TW_CheckAlloc( tw->numInstances + 1, 0 ) ) {
				// debug: the same view tests in one run, compared with the jobs' result (placements, order, levels)
				// (the hysteresis decisions are stable: a second run over the state the jobs just wrote decides the same)
				int sm = 0, sw = 0, nRef, bad = 0;
				twCullCtx_t ccRef = cc;
				ccRef.writeState = qfalse;
				nRef = TW_CullCells( &ccRef, 0, tw->numCells, 0, &sm, &sw );
				Com_Memset( cnt, 0, sizeof( cnt ) );
				for ( k = 0; k < nRef; k++ )
					cnt[tw->visKey[k] + 1]++;
				for ( b = 1; b < 65; b++ )
					cnt[b] += cnt[b - 1];
				for ( k = 0; k < nRef; k++ ) {
					const int at = cnt[tw->visKey[k]]++;
					s_twCheck.inst[at] = tw->sortInst[k];
					s_twCheck.mesh[at] = tw->sortMesh[k];
					s_twCheck.lod[at] = tw->sortLod[k];
				}
				if ( nRef != nAll || sm != tw->c_small ) {
					bad = 1;
				} else {
					for ( k = 0; k < nAll && !bad; k++ )
						bad = ( s_twCheck.inst[k] != tw->visAllInst[k] || s_twCheck.mesh[k] != tw->visAllMesh[k] || s_twCheck.lod[k] != tw->visAllLod[k] );
				}
				s_twCheck.cullViews++;
				s_twCheck.cullBad += bad;
			}
		}
		tw->numVisAll = nAll;
	}

	// the instance data written in jobs on the worker threads (r_tworldThreads): the visible placements split into runs
	// of fillChunk; each job writes its run's records at positions counted here, exactly where the one-thread loop
	// below would put them
	const int		fillStride = tw->numSubs + 1;
	const int		fillJobs = ( s_twPool.numThreads && tw->fillCount && tw->numVisAll >= 2048 )
							? ( ( s_twPool.numThreads + 1 ) * 2 < TW_FILL_JOBS ? ( s_twPool.numThreads + 1 ) * 2 : TW_FILL_JOBS ) : 0;
	const int		fillChunk = fillJobs ? ( tw->numVisAll + fillJobs - 1 ) / fillJobs : 0;

	// this pass: the placements whose mesh has something to draw in it
	for ( k = 0; k < tw->numVisAll; k++ ) {
		const int i = tw->visAllInst[k];
		const int lod = tw->visAllLod[k];
		const tworldMesh_t *mesh = &tw->meshes[tw->visAllMesh[k]];

		if ( !( mesh->lodPassMask[lod] & ( 1 << pass ) ) )
			continue;

		int *fillRow = fillJobs ? tw->fillCount + ( numVis / fillChunk ) * fillStride : NULL;
		tw->visInst[numVis] = i;
		tw->visLod[numVis] = (byte)lod;
		numVis++;

		for ( j = 0; j < mesh->lodNumSubs[lod]; j++ ) {
			const int s = mesh->lodFirstSub[lod] + j;
			if ( tw->subs[s].pass == pass && tw->subs[s].surf.numIndexes ) {
				if ( tw->batchCount[s]++ == 0 ) {
					tw->drawList[numDrawList++] = s;		// first seen = nearest
					if ( fillJobs ) {
						int fj;
						for ( fj = 0; fj < fillJobs; fj++ )
							tw->fillCount[fj * fillStride + s] = 0;
					}
				}
				if ( fillRow )
					fillRow[s]++;
				total++;
			}
		}

		if ( pass == 0 ) {
			tw->c_instances++;
			tw->c_lod[lod]++;
		}
	}

	const double tB = TW_Now();
	s_twTime[0] += tB - tA;
	if ( !total )
		return qtrue;

	{
		// [Rend2] the records are written to a CPU area (by the fill jobs) and uploaded in one call
		const size_t need = (size_t)total * sizeof( twInstData_t );
		if ( need > s_twGL.instScratchCap ) {
			if ( s_twGL.instScratch )
				Z_Free( s_twGL.instScratch );
			s_twGL.instScratchCap = need + need / 2;
			s_twGL.instScratch = (byte *)Z_Malloc( (int)s_twGL.instScratchCap, TAG_GENERAL, qfalse );
		}
		data = (twInstData_t *)s_twGL.instScratch;
	}
	VectorScale( tw->ambientColor, light, u.ambientLight );
	u.ambientLight[3] = (float)backEnd.refdef.floatTime;		// animation time
	VectorScale( tw->sunColor, light, u.directedLight );
	VectorCopy( tw->sunDir, u.localLightOrigin );
	// light scale for pre-compressed textures, the same curve R_LightScaleTexture bakes into uncompressed ones
	// [Rend2] the scene goes through Rend2's own gamma / tone mapping at the end of the frame
	u.localViewOrigin[0] = r_intensity->value;
	u.localViewOrigin[1] = 1.0f;
	u.localViewOrigin[2] = 1.0f;
	if ( tw->shadowImage && r_tworldShadows->value > 0.0f ) {
		Com_Memcpy( u.modelMatrix, tw->shadowRow, sizeof( tw->shadowRow ) );
		u.modelMatrix[12] = r_tworldShadowOffset->value * tw->shadowTexel;
		u.modelMatrix[13] = r_tworldShadowBias->value * tw->shadowTexel / tw->shadowRange;
		u.modelMatrix[14] = r_tworldShadows->value;		// above 1: debug views, see tworld.frag
	}
	// where the sun map ends and the lamp rows begin (0 = no lamp rows: the sun lookup uses the whole texture)
	u.modelMatrix[15] = (float)tw->lampSunHeight;
	// directedLight.a = 1: the finer shadow map is on (its rectangle is in the main block, see below)
	u.directedLight[3] = ( tw->shadow2Image && r_tworldShadowDetail->integer && ( tw->instLamps || !tw->numLights ) && tw->shadowImage && r_tworldShadows->value > 0.0f ) ? 1.0f : 0.0f;
	{
		// the pass's own block (TWorld): camera and sky, for water reflections
		float *f = m;
		int u2on = 0;
		VectorCopy( viewOrg, f );					f[3] = tw->metresPerUnit;
		VectorCopy( tw->skyZenith, f + 4 );			f[7] = r_tworldWaterBump->value;
		VectorCopy( tw->skyHorizon, f + 8 );
		// spare.x: sign = physically based path on / off, magnitude - 1 = the fog box half size in metres (0 = none)
		f[12] = ( usePbr ? 1.0f : -1.0f ) * ( 1.0f + ( r_tworldHazeBox->integer ? tw->fogBoxHalfM : 0.0f ) );
		f[13] = r_tworldFoliageLight->value;
		f[14] = ( r_tworldHaze->value > 1.0f ) ? 0.693147f / r_tworldHaze->value : 0.0f;
		f[35] = Com_Clamp( 0.0f, 1.0f, r_tworldIndoor->value );
		f[43] = Com_Clamp( 0.0f, 1.0f, r_tworldAO->value );
		// source light: lightPos[3].xyz = the source sun (its w stays 0, so the lamp loop skips it), lightColor[3].a = on
		if ( tw->giInst && r_tworldSourceLight->integer && ( tw->instLamps || !tw->numLights ) ) {
			f[28] = tw->giSun[0] * light; f[29] = tw->giSun[1] * light; f[30] = tw->giSun[2] * light;
			f[47] = 1.0f + Com_Clamp( 0.0f, 4.0f, (float)r_tworldView->integer );		// 2 / 3 / 4: the comparison views
			// the sky that metal and polished stone mirror, in slots the lamp list leaves free here: lightColor[0].rgb
			// horizon, lightPos[2].xyz part of the way up, lightColor[3].rgb straight up, lightPos[1].z how far up
			// the middle colour sits (0 = no such data)
			if ( tw->hasEnv && r_tworldSkyMirror->integer ) {
				f[32] = tw->envSky[0] * light; f[33] = tw->envSky[1] * light; f[34] = tw->envSky[2] * light;
				f[24] = tw->envSky[3] * light; f[25] = tw->envSky[4] * light; f[26] = tw->envSky[5] * light;
				f[44] = tw->envSky[6] * light; f[45] = tw->envSky[7] * light; f[46] = tw->envSky[8] * light;
				f[22] = tw->envSky[9];
			}
		}
		{
			// how enclosed the viewer is: the sky occlusion of the small placements within 500 units, nearer ones
			// counting more, eased over a few frames (window panes show daylight only to a viewer indoors)
			static float viewerIndoor = 0.0f;
			static int indoorTick = 0;
			float sum = 0.0f, wsum = 0.0f, target = 0.0f;
			if ( tw->skyOcc && pass == 0 && ( indoorTick++ & 7 ) == 0 ) {
				int ii;
				float sum = 0.0f, wsum = 0.0f, target = 0.0f;
				for ( ii = 0; ii < tw->numInstances; ii++ ) {
					const twCullRec_t *rec = &tw->cullRecs[ii];
					vec3_t dd;
					float d2;
					if ( rec->radius < 40.0f || rec->radius > 900.0f )
						continue;
					VectorSubtract( rec->center, viewOrg, dd );
					d2 = DotProduct( dd, dd );
					if ( d2 < 500.0f * 500.0f ) {
						const float wgt = 1.0f / ( 100.0f + sqrtf( d2 ) );
						sum += wgt * tw->skyOcc[rec->inst]; wsum += wgt;
					}
				}
				if ( wsum > 0.0f )
					target = Com_Clamp( 0.0f, 1.0f, ( sum / wsum / 255.0f - 0.35f ) / 0.3f );
				viewerIndoor += ( target - viewerIndoor ) * 0.6f;
			}
			f[39] = viewerIndoor;
		}
		f[11] = tw->originM[0];
		f[15] = tw->originM[1];
		// the finer shadow map's rectangle, in the colour slots of lamps 1 and 2: free unless the four-nearest-lamps
		// path below fills them (maps with lamps but without baked lamp occlusion)
		if ( tw->shadow2Image && r_tworldShadowDetail->integer && ( tw->instLamps || !tw->numLights ) ) {
			f[36] = tw->shadow2[0]; f[37] = tw->shadow2[1]; f[38] = tw->shadow2[2];
			f[40] = tw->shadow2[3]; f[41] = tw->shadow2[4]; f[42] = tw->shadow2Cover ? 2.0f : 1.0f;
			u2on = 1;
		}
		if ( tw->instLamps ) {
			// every lamp at any distance: the placements carry their lamp lists, the shader reads the lamps from the
			// shadow texture. lightPos[*].w = 0 switches the nearest-four path off; lightPos[0].x is the brightness
			f[16] = r_tworldLamps->value;
			f[17] = 1.0f;
			f[18] = r_tworldLampDebug->value;
			f[20] = (float)tw->lampTileRow;		// lightPos[1].x (lightPos[1].w stays 0)
			f[21] = r_tworldLampDistance->value > 0.0f ? r_tworldLampDistance->value : 1e9f;		// lightPos[1].y
		} else if ( tw->numLights && r_tworldLamps->value > 0.0f ) {
			// the four lights nearest the camera (distance beyond their radius)
			int best[5] = { -1, -1, -1, -1, -1 };
			float bestD[5] = { 1e30f, 1e30f, 1e30f, 1e30f, 1e30f };
			int li, lj, lk;
			for ( li = 0; li < tw->numLights; li++ ) {
				const float *L = tw->lights + li * 8;
				vec3_t dd;
				float dist;
				VectorSubtract( L, viewOrg, dd );
				dist = VectorLength( dd ) - L[3];
				for ( lj = 0; lj < 5; lj++ ) {
					if ( dist < bestD[lj] ) {
						for ( lk = 4; lk > lj; lk-- ) { best[lk] = best[lk - 1]; bestD[lk] = bestD[lk - 1]; }
						best[lj] = li; bestD[lj] = dist;
						break;
					}
				}
			}
			for ( lj = 0; lj < 4; lj++ ) {
				if ( best[lj] >= 0 && bestD[lj] < 20000.0f ) {
					const float *L = tw->lights + best[lj] * 8;
					VectorCopy( L, f + 16 + lj * 4 );
					f[16 + lj * 4 + 3] = 1.0f / ( L[3] * L[3] );
					// fade each lamp out as it approaches the distance of the fifth nearest: it reaches zero just
					// before another lamp takes its place, so lamps never switch on or off visibly
					float fadeL = 1.0f;
					if ( best[4] >= 0 ) {
						const float span = ( bestD[4] > 0.0f ? bestD[4] : 0.0f ) * 0.3f + 60.0f;
						fadeL = Com_Clamp( 0.0f, 1.0f, ( bestD[4] - bestD[lj] ) / span );
					}
					VectorScale( L + 4, r_tworldLamps->value * fadeL, f + 32 + lj * 4 );
				}
			}
		}
	}
	if ( r_tworldLogView->integer && pass == 0 && !mirror && !backEnd.viewParms.isPortal ) {
		static float last[6];
		const float *fw = backEnd.viewParms.ori.axis[0];
		if ( fabsf( last[0] - viewOrg[0] ) + fabsf( last[1] - viewOrg[1] ) + fabsf( last[2] - viewOrg[2] ) > 0.01f
			|| fabsf( last[3] - fw[0] ) + fabsf( last[4] - fw[1] ) + fabsf( last[5] - fw[2] ) > 0.0005f ) {
			VectorCopy( viewOrg, last ); VectorCopy( fw, last + 3 );
			ri.Printf( PRINT_ALL, "TWVIEW %.3f %.3f %.3f  %.5f %.5f %.5f  fov %.3f %.3f\n", viewOrg[0], viewOrg[1], viewOrg[2], fw[0], fw[1], fw[2], backEnd.viewParms.fovX, backEnd.viewParms.fovY );
		}
	}
	// layered stone: every layer's constants for this pass. If one does not fit, the pass uses the baked textures
	s_twLodDebug = r_tworldLodDebug->integer;
	s_twShadowFineLod = r_tworldShadowFineLod->integer;
	s_twLayered = ( tw->numLayers && r_tworldLayered->integer ) ? 1 : 0;
	// [Rend2] this pass's uniform blocks, laid out for one upload: TWorld, Entity, an all-zero Layered block for
	// materials without a layer, then every layer's block
	const size_t	uboStep = ( ( 176 + s_twGL.uboAlign - 1 ) / s_twGL.uboAlign ) * s_twGL.uboAlign;
	const size_t	uboEntity = ( ( sizeof( m ) + s_twGL.uboAlign - 1 ) / s_twGL.uboAlign ) * s_twGL.uboAlign;
	const size_t	uboNoLayer = uboEntity + ( ( sizeof( u ) + s_twGL.uboAlign - 1 ) / s_twGL.uboAlign ) * s_twGL.uboAlign;
	const size_t	uboLayers = uboNoLayer + uboStep;
	const size_t	uboSize = uboLayers + ( s_twLayered ? (size_t)tw->numLayers * uboStep : 0 );
	static byte		*uboData;
	static size_t	uboDataCap;
	if ( uboSize > uboDataCap ) {
		if ( uboData )
			Z_Free( uboData );
		uboDataCap = uboSize + 4096;
		uboData = (byte *)Z_Malloc( (int)uboDataCap, TAG_GENERAL, qtrue );
	}
	Com_Memset( uboData, 0, uboSize );
	Com_Memcpy( uboData, m, sizeof( m ) );
	Com_Memcpy( uboData + uboEntity, &u, sizeof( u ) );
	if ( s_twLayered ) {
		for ( i = 0; i < tw->numLayers; i++ ) {
			tw->layers[i].uboOffset = (uint32_t)( uboLayers + (size_t)i * uboStep );
			Com_Memcpy( uboData + tw->layers[i].uboOffset, tw->layers[i].p, sizeof( tw->layers[i].p ) );
		}
	}

	const double tC = TW_Now();
	s_twTime[1] += tC - tB;
	for ( i = 0; i < tw->numSubs; i++ ) {
		tw->batchStart[i] = tw->batchCursor[i] = run;
		run += tw->batchCount[i];
	}

	if ( fillJobs ) {
		// each job's first record per material range: the ranges' starts plus the earlier jobs' counts
		twFillCtx_t fc;
		int fj, d;
		for ( d = 0; d < numDrawList; d++ ) {
			const int s = tw->drawList[d];
			int cur = tw->batchStart[s];
			for ( fj = 0; fj < fillJobs; fj++ ) {
				const int n = tw->fillCount[fj * fillStride + s];
				tw->fillCount[fj * fillStride + s] = cur;
				cur += n;
			}
		}
		fc.tw = tw; fc.data = data; fc.pass = pass; fc.numVis = numVis; fc.chunk = fillChunk; fc.stride = fillStride; fc.usePbr = usePbr;
		TW_PoolRun( TW_FillJob, &fc, fillJobs );
		if ( r_tworldThreadsCheck->integer && TW_CheckAlloc( 0, total ) ) {
			// debug: the same records written in one run into a scratch buffer, compared byte for byte
			for ( i = 0; i < numVis; i++ ) {
				const tworldInst_t *inst = &tw->instances[tw->visInst[i]];
				const tworldMesh_t *mesh = &tw->meshes[inst->mesh];
				const int lod = tw->visLod[i];
				for ( j = 0; j < mesh->lodNumSubs[lod]; j++ ) {
					const int s = mesh->lodFirstSub[lod] + j;
					const tworldSub_t *sub = &tw->subs[s];
					if ( sub->pass != pass || !sub->surf.numIndexes )
						continue;
					TW_WriteInstRecord( tw, &s_twCheck.data[tw->batchCursor[s]++], tw->visInst[i], mesh, sub, inst->matrix, usePbr, lod );
				}
			}
			s_twCheck.fillPasses++;
			s_twCheck.fillBad += ( memcmp( s_twCheck.data, data, (size_t)total * sizeof( twInstData_t ) ) != 0 ) ? 1 : 0;
		}
	} else {
		for ( i = 0; i < numVis; i++ ) {
			const tworldInst_t *inst = &tw->instances[tw->visInst[i]];
			const tworldMesh_t *mesh = &tw->meshes[inst->mesh];
			const int lod = tw->visLod[i];
			for ( j = 0; j < mesh->lodNumSubs[lod]; j++ ) {
				const int s = mesh->lodFirstSub[lod] + j;
				const tworldSub_t *sub = &tw->subs[s];
				if ( sub->pass != pass || !sub->surf.numIndexes )
					continue;
				TW_WriteInstRecord( tw, &data[tw->batchCursor[s]++], tw->visInst[i], mesh, sub, inst->matrix, usePbr, lod );
			}
		}
	}

	const double tD = TW_Now();
	s_twTime[2] += tD - tC;
	// [Rend2] upload this pass's records and uniform blocks, bind our program and vertex array
	{
		float mvp[16];
		const size_t instBytes = (size_t)total * sizeof( twInstData_t );
		Matrix16Multiply( backEnd.viewParms.projectionMatrix, backEnd.viewParms.world.modelViewMatrix, mvp );
		qglUseProgram( s_twGL.prog[1].program );
		qglUniformMatrix4fv( s_twGL.prog[1].locMvp, 1, GL_FALSE, mvp );
		for ( int pi = 2; pi < 4; pi++ ) {
			if ( s_twGL.prog[pi].program ) {
				qglUseProgram( s_twGL.prog[pi].program );
				qglUniformMatrix4fv( s_twGL.prog[pi].locMvp, 1, GL_FALSE, mvp );
			}
		}
		qglUseProgram( s_twGL.prog[0].program );
		qglUniformMatrix4fv( s_twGL.prog[0].locMvp, 1, GL_FALSE, mvp );
		glState.currentProgram = NULL;
		TW_BindOwnVao();
		qglBindBuffer( GL_ARRAY_BUFFER, s_twGL.instBuf );
		if ( instBytes > s_twGL.instCap )
			s_twGL.instCap = instBytes + instBytes / 2;
		qglBufferData( GL_ARRAY_BUFFER, (GLsizeiptr)s_twGL.instCap, NULL, GL_STREAM_DRAW );		// orphan: the last pass may still read it
		qglBufferSubData( GL_ARRAY_BUFFER, 0, (GLsizeiptr)instBytes, data );
		qglBindBuffer( GL_UNIFORM_BUFFER, s_twGL.ubo );
		if ( uboSize > s_twGL.uboCap )
			s_twGL.uboCap = uboSize + 4096;
		qglBufferData( GL_UNIFORM_BUFFER, (GLsizeiptr)s_twGL.uboCap, NULL, GL_STREAM_DRAW );
		qglBufferSubData( GL_UNIFORM_BUFFER, 0, (GLsizeiptr)uboSize, uboData );
		qglBindBufferRange( GL_UNIFORM_BUFFER, TW_UBO_TWORLD, s_twGL.ubo, 0, sizeof( m ) );
		qglBindBufferRange( GL_UNIFORM_BUFFER, TW_UBO_ENTITY, s_twGL.ubo, (GLintptr)uboEntity, sizeof( u ) );
		qglBindBufferRange( GL_UNIFORM_BUFFER, TW_UBO_LAYERED, s_twGL.ubo, (GLintptr)uboNoLayer, 176 );
		GL_BindToTMU( tw->shadowImage ? tw->shadowImage : tr.whiteImage, 2 );
		GL_BindToTMU( tw->giXImage ? tw->giXImage : tr.whiteImage, 5 );
		GL_BindToTMU( tw->shadow2Image ? tw->shadow2Image : tr.whiteImage, 6 );
		GL_DepthRange( 0.0f, 1.0f );
	}
	int lastAlphaType = -1, lastLayerBound = 0;
	{
		static cvar_t *r_tworldDebugFlat;
		if ( !r_tworldDebugFlat )
			r_tworldDebugFlat = ri.Cvar_Get( "r_tworldDebugFlat", "0", CVAR_TEMP, "Cooked world profiling: 1 = every pixel one constant colour (the fragment shader's work left out)" );
		s_twDebugFlat = r_tworldDebugFlat->integer;
		static cvar_t *r_tworldDebugSkip;
		if ( !r_tworldDebugSkip )
			r_tworldDebugSkip = ri.Cvar_Get( "r_tworldDebugSkip", "0", CVAR_TEMP, "Cooked world profiling: leave out draws, 1 = alpha-tested materials, 2 = shading of solid ones, 4 = blended ones" );
		s_twDebugSkip = r_tworldDebugSkip->integer;
	}

	// [Rend2] depth prepass (r_tworldDepthPrepass): the solid materials first write depth only, with the program that
	// does no fragment work; then they are shaded where their depth is the one that stayed (depth test "equal", no
	// depth write), so each visible pixel of the city runs the full fragment shader once. Measured on the Theed views:
	// the fragment shader is about seven eighths of the pass and the city overlaps itself several times over.
	static cvar_t *r_tworldDepthPrepass;
	if ( !r_tworldDepthPrepass )
		r_tworldDepthPrepass = ri.Cvar_Get( "r_tworldDepthPrepass", "1", CVAR_ARCHIVE, "Cooked world: 1 = solid materials write depth first and are shaded once per visible pixel (Rend2)" );
	const int prepass = ( pass == 0 && r_tworldDepthPrepass->integer && s_twGL.prog[2].program && !s_twDebugFlat ) ? 1 : 0;
	// [Rend2] the depth prepass of solid, not alpha-tested materials: one program, no textures, almost no state
	// changes, so it goes to the GPU as a few indirect multi-draws (grouped by culling and polygon offset) instead of
	// one call per material range. Drawn before the alpha-tested ones: the solid occluders first.
	qboolean prepassBatched = qfalse;
	static cvar_t *r_tworldIndirectPrepass;
	if ( !r_tworldIndirectPrepass )
		r_tworldIndirectPrepass = ri.Cvar_Get( "r_tworldIndirectPrepass", "1", CVAR_ARCHIVE, "Cooked world: 1 = the depth prepass of solid materials as indirect multi-draws (GL_ARB_multi_draw_indirect), 0 = one draw each" );
	if ( prepass && s_twGL.multiDrawIndirect && r_tworldIndirectPrepass->integer ) {
		int groupCount[6] = { 0, 0, 0, 0, 0, 0 }, groupStart[6], groupCursor[6], numCmds = 0, g;
		for ( k = 0; k < 2; k++ ) {
			// k = 0: count per group, k = 1: write the commands
			if ( k == 1 ) {
				if ( numCmds > s_twGL.cmdCap ) {
					if ( s_twGL.cmds )
						Z_Free( s_twGL.cmds );
					s_twGL.cmdCap = numCmds + numCmds / 2;
					s_twGL.cmds = (twDrawCmd_t *)Z_Malloc( (int)( sizeof( twDrawCmd_t ) * s_twGL.cmdCap ), TAG_GENERAL, qfalse );
				}
				for ( g = 0, j = 0; g < 6; g++ ) {
					groupStart[g] = groupCursor[g] = j;
					j += groupCount[g];
				}
			}
			for ( i = 0; i < numDrawList; i++ ) {
				const int s = tw->drawList[i];
				const tworldSub_t *sub = &tw->subs[s];
				const shaderStage_t *stage = sub->shader->stages[0];
				int cullKey;
				if ( !tw->batchCount[s] || !stage || stage->alphaTestType != ALPHA_TEST_NONE
					|| ( stage->stateBits & ( GLS_SRCBLEND_BITS | GLS_DSTBLEND_BITS ) ) || !( stage->stateBits & GLS_DEPTHMASK_TRUE ) )
					continue;
				if ( sub->shader->cullType == CT_TWO_SIDED ) {
					cullKey = 0;
				} else {
					qboolean cullFront = (qboolean)( sub->shader->cullType == CT_FRONT_SIDED );
					if ( mirror )
						cullFront = (qboolean)!cullFront;
					cullKey = cullFront ? 1 : 2;
				}
				g = cullKey * 2 + ( sub->shader->polygonOffset ? 1 : 0 );
				if ( k == 0 ) {
					groupCount[g]++;
					numCmds++;
				} else {
					twDrawCmd_t *c = &s_twGL.cmds[groupCursor[g]++];
					c->count = sub->surf.numIndexes;
					c->instanceCount = (GLuint)tw->batchCount[s];
					c->firstIndex = sub->surf.indexOffset;
					c->baseVertex = (GLint)sub->surf.baseVertex;
					c->baseInstance = (GLuint)tw->batchStart[s];
				}
			}
		}
		if ( numCmds ) {
			if ( !s_twGL.indirectBuf )
				qglGenBuffers( 1, &s_twGL.indirectBuf );
			qglBindBuffer( GL_DRAW_INDIRECT_BUFFER, s_twGL.indirectBuf );
			qglBufferData( GL_DRAW_INDIRECT_BUFFER, (GLsizeiptr)( sizeof( twDrawCmd_t ) * numCmds ), s_twGL.cmds, GL_STREAM_DRAW );
			qglUseProgram( s_twGL.prog[2].program );
			for ( g = 0; g < 6; g++ ) {
				if ( !groupCount[g] )
					continue;
				GL_State( GLS_DEPTHMASK_TRUE | GLS_COLORMASK_BITS | ( ( g & 1 ) ? GLS_POLYGON_OFFSET_FILL : 0 ) );
				GL_Cull( ( g >> 1 ) == 0 ? CT_TWO_SIDED : ( ( g >> 1 ) == 1 ? CT_FRONT_SIDED : CT_BACK_SIDED ) );
				s_twGL.multiDrawIndirect( GL_TRIANGLES, GL_UNSIGNED_INT, BUFFER_OFFSET( (size_t)groupStart[g] * sizeof( twDrawCmd_t ) ), groupCount[g], 0 );
			}
			qglBindBuffer( GL_DRAW_INDIRECT_BUFFER, 0 );
		}
		prepassBatched = qtrue;
	}

	GLuint curProg = 0;

	// the per-range setup: render state, program and textures of one material range. dp 0 = depth prepass, 1 = shading
	auto setupRange = [&]( tworldSub_t *sub, const shaderStage_t *stage, const qboolean alphaTested, const qboolean solid, const int dp ) {
		image_t *image;
		{
			// render state from the material's shader script: blend, depth write, depth test, polygon offset, culling
			// (a mirror view flips which side is culled)
			uint32_t bits = stage->stateBits;
			if ( dp == 0 )
				bits = GLS_DEPTHMASK_TRUE | GLS_COLORMASK_BITS;
			else if ( prepass && solid )
				bits = ( bits & ~( GLS_DEPTHMASK_TRUE | GLS_DEPTHFUNC_BITS ) ) | GLS_DEPTHFUNC_EQUAL;
			if ( sub->shader->polygonOffset )
				bits |= GLS_POLYGON_OFFSET_FILL;
			GL_State( bits );
			if ( sub->shader->cullType == CT_TWO_SIDED ) {
				GL_Cull( CT_TWO_SIDED );
			} else {
				qboolean cullFront = (qboolean)( sub->shader->cullType == CT_FRONT_SIDED );
				if ( mirror )
					cullFront = (qboolean)!cullFront;
				GL_Cull( cullFront ? CT_FRONT_SIDED : CT_BACK_SIDED );
			}
			{
				// the program: prepass 2 (depth only) or 3 (depth only with the alpha test); shading 0 (no test: solid
				// materials, and alpha-tested ones whose depth the prepass already decided) or 1 (with the test)
				int pi;
				if ( dp == 0 )
					pi = alphaTested ? 3 : 2;
				else if ( s_twDebugFlat )
					pi = 2;
				else
					pi = ( alphaTested && !( prepass && solid ) ) ? 1 : 0;
				if ( !s_twGL.prog[pi].program )
					pi = ( pi == 3 ) ? 1 : 0;
				if ( s_twGL.prog[pi].program != curProg ) {
					curProg = s_twGL.prog[pi].program;
					qglUseProgram( curProg );
					lastAlphaType = -1;
				}
				if ( ( pi == 1 || pi == 3 ) && (int)stage->alphaTestType != lastAlphaType ) {
					// the shader's alpha test functions: 1 discard a == v, 2 discard a >= v, 3 discard a < v
					int func = 0;
					float value = 0.0f;
					lastAlphaType = (int)stage->alphaTestType;
					switch ( stage->alphaTestType ) {
					case ALPHA_TEST_GT0:	func = 1; value = 0.0f; break;
					case ALPHA_TEST_LT128:	func = 2; value = 0.5f; break;
					case ALPHA_TEST_GE128:	func = 3; value = 0.5f; break;
					case ALPHA_TEST_GE192:	func = 3; value = 0.75f; break;
					default: break;
					}
					qglUniform1i( s_twGL.prog[pi].locAlphaFunc, func );
					qglUniform1f( s_twGL.prog[pi].locAlphaValue, value );
				}
			}
		}

		if ( dp == 0 ) {
			// the depth-only program reads only the alpha of the first texture, and only when it tests it
			if ( alphaTested ) {
				const twLayer_t *ly = ( s_twLayered && tw->layerOf[sub->tintIndex] ) ? &tw->layers[tw->layerOf[sub->tintIndex] - 1] : NULL;
				image = ly ? ( ly->dirt ? ly->dirt : tr.whiteImage ) : ( stage->bundle[0].image[0] ? stage->bundle[0].image[0] : tr.whiteImage );
				GL_BindToTMU( image, 0 );
			}
			return;
		}
		image = stage->bundle[0].image[0] ? stage->bundle[0].image[0] : tr.whiteImage;
		GL_BindToTMU( image, 0 );
		{
			const shaderStage_t *ds = ( tw->details[sub->tintIndex] > 0.0f || tw->anims[sub->tintIndex] == 1 || tw->anims[sub->tintIndex] == 4 ) ? sub->shader->stages[1] : NULL;
			image_t *detail = ( ds && ds->bundle[0].image[0] ) ? ds->bundle[0].image[0] : tr.whiteImage;
			// blended ground (tile code 254): the second texture is its weight map, with or without the PBR path
			if ( !ds && ( tw->anims[sub->tintIndex] == 0 || tw->anims[sub->tintIndex] >= 6 ) && tw->pbrImages[sub->tintIndex] && ( usePbr || ( (int)tw->tilePacks[sub->tintIndex] >> 10 ) == 254 ) )
				detail = tw->pbrImages[sub->tintIndex];
			GL_BindToTMU( detail, 1 );
		}
		GL_BindToTMU( tw->tileImages[sub->tintIndex] ? tw->tileImages[sub->tintIndex] : tr.whiteImage, 3 );
		{
			const twLayer_t *ly = ( s_twLayered && tw->layerOf[sub->tintIndex] ) ? &tw->layers[tw->layerOf[sub->tintIndex] - 1] : NULL;
			if ( ly ) {
				// the formula's textures: dirt, masks (the material's normal map), rock, grunge; its constants
				GL_BindToTMU( ly->dirt ? ly->dirt : tr.whiteImage, 0 );
				if ( ly->mask )
					GL_BindToTMU( ly->mask, 1 );
				GL_BindToTMU( ly->rock, 3 );
				GL_BindToTMU( ly->grunge, 4 );
				qglBindBufferRange( GL_UNIFORM_BUFFER, TW_UBO_LAYERED, s_twGL.ubo, (GLintptr)ly->uboOffset, 176 );
				lastLayerBound = 1;
			} else {
				GL_BindToTMU( tr.whiteImage, 4 );
				if ( lastLayerBound ) {
					qglBindBufferRange( GL_UNIFORM_BUFFER, TW_UBO_LAYERED, s_twGL.ubo, (GLintptr)uboNoLayer, 176 );
					lastLayerBound = 0;
				}
			}
		}
	};

	// [THEED-OPENJK-009] shading of the opaque pass by material (r_tworldIndirectShading): with the depth prepass the order no longer
	// matters for overdraw, so the ranges are sorted by material and every material's ranges go to the GPU as one
	// indirect multi-draw after one setup, instead of one setup and one draw each
	static cvar_t *r_tworldIndirectShading;
	if ( !r_tworldIndirectShading )
		r_tworldIndirectShading = ri.Cvar_Get( "r_tworldIndirectShading", "1", CVAR_ARCHIVE, "Cooked world: 1 = the opaque pass is shaded by material, each material's ranges as one indirect multi-draw (after the depth prepass)" );
	const qboolean shadeBatched = (qboolean)( prepass && s_twGL.multiDrawIndirect && r_tworldIndirectShading->integer && !s_twDebugFlat && !s_twDebugSkip );

	for ( int dp = prepass ? 0 : 1; dp < 2; dp++ ) {
	lastAlphaType = -1;
	// after the prepass (dp 0), before the rest of the shading
		if ( dp == 1 && shadeBatched ) {
			// order: counting sort of the opaque ranges by material (stable: near to far within a material)
			static int *matCount, *ord;
			static int matCap, ordCap;
			int numOrd = 0, numCmds = 0, m;
			if ( tw->numTints + 1 > matCap ) {
				if ( matCount )
					Z_Free( matCount );
				matCap = tw->numTints + 1;
				matCount = (int *)Z_Malloc( sizeof( int ) * matCap, TAG_GENERAL, qfalse );
			}
			if ( numDrawList > ordCap ) {
				if ( ord )
					Z_Free( ord );
				ordCap = numDrawList + numDrawList / 2;
				ord = (int *)Z_Malloc( sizeof( int ) * ordCap, TAG_GENERAL, qfalse );
			}
			Com_Memset( matCount, 0, sizeof( int ) * matCap );
			for ( i = 0; i < numDrawList; i++ ) {
				const tworldSub_t *sub = &tw->subs[tw->drawList[i]];
				const shaderStage_t *stage = sub->shader->stages[0];
				if ( !tw->batchCount[tw->drawList[i]] || !stage || ( stage->stateBits & ( GLS_SRCBLEND_BITS | GLS_DSTBLEND_BITS ) ) || !( stage->stateBits & GLS_DEPTHMASK_TRUE ) )
					continue;
				matCount[sub->tintIndex]++;
				numOrd++;
			}
			for ( m = 0, j = 0; m < tw->numTints; m++ ) {
				const int c = matCount[m];
				matCount[m] = j;
				j += c;
			}
			for ( i = 0; i < numDrawList; i++ ) {
				const tworldSub_t *sub = &tw->subs[tw->drawList[i]];
				const shaderStage_t *stage = sub->shader->stages[0];
				if ( !tw->batchCount[tw->drawList[i]] || !stage || ( stage->stateBits & ( GLS_SRCBLEND_BITS | GLS_DSTBLEND_BITS ) ) || !( stage->stateBits & GLS_DEPTHMASK_TRUE ) )
					continue;
				ord[matCount[sub->tintIndex]++] = tw->drawList[i];
			}
			// commands in that order
			if ( numOrd > s_twGL.cmdCap ) {
				if ( s_twGL.cmds )
					Z_Free( s_twGL.cmds );
				s_twGL.cmdCap = numOrd + numOrd / 2;
				s_twGL.cmds = (twDrawCmd_t *)Z_Malloc( (int)( sizeof( twDrawCmd_t ) * s_twGL.cmdCap ), TAG_GENERAL, qfalse );
			}
			for ( i = 0; i < numOrd; i++ ) {
				const int s = ord[i];
				const tworldSub_t *sub = &tw->subs[s];
				twDrawCmd_t *c = &s_twGL.cmds[numCmds++];
				c->count = sub->surf.numIndexes;
				c->instanceCount = (GLuint)tw->batchCount[s];
				c->firstIndex = sub->surf.indexOffset;
				c->baseVertex = (GLint)sub->surf.baseVertex;
				c->baseInstance = (GLuint)tw->batchStart[s];
				draws++;
				indexes += sub->surf.numIndexes * tw->batchCount[s];
			}
			if ( !s_twGL.indirectBuf )
				qglGenBuffers( 1, &s_twGL.indirectBuf );
			qglBindBuffer( GL_DRAW_INDIRECT_BUFFER, s_twGL.indirectBuf );
			qglBufferData( GL_DRAW_INDIRECT_BUFFER, (GLsizeiptr)( sizeof( twDrawCmd_t ) * ( numCmds ? numCmds : 1 ) ), s_twGL.cmds, GL_STREAM_DRAW );
			// one setup and one multi-draw per run of ranges with the same material and shader
			for ( i = 0; i < numOrd; ) {
				tworldSub_t *sub = &tw->subs[ord[i]];
				const shaderStage_t *stage = sub->shader->stages[0];
				int n = 1;
				while ( i + n < numOrd && tw->subs[ord[i + n]].tintIndex == sub->tintIndex && tw->subs[ord[i + n]].shader == sub->shader )
					n++;
				setupRange( sub, stage, (qboolean)( stage->alphaTestType != ALPHA_TEST_NONE ), qtrue, 1 );
				s_twGL.multiDrawIndirect( GL_TRIANGLES, GL_UNSIGNED_INT, BUFFER_OFFSET( (size_t)i * sizeof( twDrawCmd_t ) ), n, 0 );
				i += n;
			}
			qglBindBuffer( GL_DRAW_INDIRECT_BUFFER, 0 );
		}


	// opaque pass: nearest batch first; blended pass: the fixed order
	for ( i = 0; i < ( pass == 0 ? numDrawList : tw->numSubs ); i++ ) {
		const int s = ( pass == 0 ) ? tw->drawList[i] : tw->subOrder[i];
		const int count = tw->batchCount[s];
		tworldSub_t *sub = &tw->subs[s];
		const shaderStage_t *stage;

		if ( !count )
			continue;

		stage = sub->shader->stages[0];
		if ( !stage )
			continue;
		// in the depth prepass: every opaque material that writes depth, alpha-tested ones included (foliage: its
		// prepass program reads only the texture's alpha). Shaded afterwards with depth test "equal" and no discard
		const qboolean alphaTested = (qboolean)( stage->alphaTestType != ALPHA_TEST_NONE );
		const qboolean solid = (qboolean)( pass == 0 && !( stage->stateBits & ( GLS_SRCBLEND_BITS | GLS_DSTBLEND_BITS ) )
			&& ( stage->stateBits & GLS_DEPTHMASK_TRUE ) );
		if ( dp == 0 && ( !solid || ( prepassBatched && !alphaTested ) ) )
			continue;
		if ( dp == 1 && shadeBatched && solid )
			continue;		// shaded by material above
		// profiling (r_tworldDebugSkip): 1 = leave out alpha-tested materials, 2 = leave out the shading of solid ones,
		// 4 = leave out blended ones
		if ( dp == 1 && s_twDebugSkip && ( ( ( s_twDebugSkip & 1 ) && alphaTested )
			|| ( ( s_twDebugSkip & 2 ) && solid && !alphaTested ) || ( ( s_twDebugSkip & 4 ) && pass == 1 ) ) )
			continue;

		setupRange( sub, stage, alphaTested, solid, dp );

		if ( s_twGL.drawBaseInstance ) {
			s_twGL.drawBaseInstance( GL_TRIANGLES, (GLsizei)sub->surf.numIndexes, GL_UNSIGNED_INT,
				BUFFER_OFFSET( (size_t)sub->surf.indexOffset * sizeof( uint32_t ) ), count, (GLint)sub->surf.baseVertex, (GLuint)tw->batchStart[s] );
		} else {
			TW_PointInstanceAttribs( (size_t)tw->batchStart[s] * sizeof( twInstData_t ) );
			qglDrawElementsInstancedBaseVertex( GL_TRIANGLES, (GLsizei)sub->surf.numIndexes, GL_UNSIGNED_INT,
				BUFFER_OFFSET( (size_t)sub->surf.indexOffset * sizeof( uint32_t ) ), count, (GLint)sub->surf.baseVertex );
		}

		if ( dp == 1 ) {
			draws++;
			indexes += sub->surf.numIndexes * count;
		}
	}
	}

	// [Rend2] back to the state Rend2's caches describe
	if ( !s_twGL.drawBaseInstance )
		TW_PointInstanceAttribs( 0 );
	qglBindVertexArray( (GLuint)s_twGL.prevVao );
	qglBindBuffer( GL_ARRAY_BUFFER, 0 );
	glState.currentVBO = NULL;
	qglBindBuffer( GL_UNIFORM_BUFFER, glState.currentGlobalUBO );
	qglUseProgram( 0 );
	glState.currentProgram = NULL;
	s_twTime[3] += TW_Now() - tD;

	if ( pass == 0 ) {
		tw->c_draws = draws;
		tw->c_indexes = indexes;
	}
	return qtrue;
}

/*
=================
RB_SurfaceTWorld

Back end: cull placements, pick a detail level, set the model-view matrix and
a private lighting uniform per placement, and draw each material range
through the normal stage iterator.
=================
*/
static void RB_TWorldStats( tworld_t *tw, const int pass );

/*
=================
RB_SurfaceTWorld / RB_TWorldDeferred

[Rend2] Rend2 turns surfaces into draw items and draws them sorted at the end of the view (RB_SubmitRenderPass), so
this surface function draws the opaque pass at once (before the view's own items: the city then fills the depth
buffer early) and only notes the blended pass, which RB_RenderDrawSurfList draws after the view's sorted items
(RB_TWorldDeferred). Depth-only views (depth prepass, sun and point shadow maps) leave the cooked world out: its
sun shadows are baked.
=================
*/
void RB_SurfaceTWorld( void *surface )
{
	tworld_t		*tw = s_tworld;
	const int		pass = ( tw && surface == (void *)&tw->blendSurfaceType ) ? 1 : 0;

	if ( !tw || !s_twGL.program || backEnd.depthFill || ( backEnd.viewParms.flags & ( VPF_DEPTHSHADOW | VPF_SHADOWCASCADES | VPF_POINTSHADOW ) ) )
		return;
	if ( backEnd.refdef.rdflags & RDF_NOWORLDMODEL )
		return;

	if ( pass == 1 ) {
		s_twGL.blendPending = qtrue;
		return;
	}
	{
		// r_tworldDeferOpaque 1: the opaque pass also waits for the end of the view's sorted draws (a renderer whose
		// surface functions run with another target bound than the one the view ends in)
		static cvar_t *r_tworldDeferOpaque;
		if ( !r_tworldDeferOpaque )
			r_tworldDeferOpaque = ri.Cvar_Get( "r_tworldDeferOpaque", TW_DEFER_OPAQUE_DEFAULT, CVAR_ARCHIVE, "Cooked world: 1 = draw the opaque pass after the view's sorted draws instead of at its own surface" );
		if ( r_tworldDeferOpaque->integer ) {
			s_twGL.opaquePending = qtrue;
			return;
		}
	}
	RB_TWorldInstanced( tw, 0 );
	RB_TWorldStats( tw, 0 );
}

void RB_TWorldDeferred( void )
{
	tworld_t *tw = s_tworld;
	const qboolean opaque = s_twGL.opaquePending, blend = s_twGL.blendPending;
	s_twGL.opaquePending = s_twGL.blendPending = qfalse;
	if ( !tw || !s_twGL.program )
		return;
	if ( opaque ) {
		RB_TWorldInstanced( tw, 0 );
		RB_TWorldStats( tw, 0 );
	}
	if ( blend )
		RB_TWorldInstanced( tw, 1 );
}

static void RB_TWorldStats( tworld_t *tw, const int pass )
{
	// benchmark recorder: frame times between two changes of r_tworldBench (a label). Each change prints the
	// finished section: frames, average, 1 % low (99th-percentile frame time) and the worst frame.
	if ( pass == 0 && r_tworldBench && !backEnd.viewParms.isPortal ) {
		static double	lastT = 0.0, sumMs = 0.0, worstMs = 0.0;
		static int		hist[800], frames = 0, lastMod = -1;		// 0.25 ms bins up to 200 ms
		static char		label[64] = "";
		const double	t = TW_Now();
		if ( lastT > 0.0 && label[0] ) {
			const double ms = t - lastT;
			int b = (int)( ms * 4.0 );
			hist[b < 0 ? 0 : ( b > 799 ? 799 : b )]++;
			sumMs += ms; frames++;
			if ( ms > worstMs ) worstMs = ms;
		}
		lastT = t;
		if ( r_tworldBench->modificationCount != lastMod ) {
			lastMod = r_tworldBench->modificationCount;
			if ( label[0] && frames > 10 ) {
				int acc = 0, b = 799;
				const int cut = frames / 100;
				for ( ; b > 0; b-- ) {
					acc += hist[b];
					if ( acc > cut )
						break;
				}
				ri.Printf( PRINT_ALL, "TWBENCH %s: frames %i, avg %.1f fps (%.2f ms), 1%% low %.1f fps (%.2f ms), worst frame %.1f ms, %i x %i, %i placements, %i draws, %i tris\n",
					label, frames, 1000.0 * frames / sumMs, sumMs / frames, 1000.0 / ( ( b + 1 ) * 0.25 ), ( b + 1 ) * 0.25, worstMs,
					glConfig.vidWidth, glConfig.vidHeight, tw->c_instances, tw->c_draws, tw->c_indexes / 3 );
			}
			Q_strncpyz( label, r_tworldBench->string, sizeof( label ) );
			if ( !Q_stricmp( label, "0" ) || !Q_stricmp( label, "off" ) )
				label[0] = 0;
			Com_Memset( hist, 0, sizeof( hist ) );
			sumMs = worstMs = 0.0; frames = 0;
		}
	}
	if ( pass == 0 && r_tworldStats && r_tworldStats->integer && !backEnd.viewParms.isPortal ) {
		const int now = ri.Milliseconds();
		static int statFrames = 0;
		statFrames++;
		if ( now - tw->lastStatsTime >= 1000 ) {
			const float fps = statFrames * 1000.0f / (float)( now - tw->lastStatsTime );
			const double statN = statFrames > 0 ? statFrames : 1;
			statFrames = 0;
			tw->lastStatsTime = now;
			if ( r_tworldThreadsCheck->integer )
				ri.Printf( PRINT_ALL, "TWORLD threads check (%i workers): culling %i views, %i differ; instance data %i passes, %i differ\n",
					s_twPool.numThreads, s_twCheck.cullViews, s_twCheck.cullBad, s_twCheck.fillPasses, s_twCheck.fillBad );
			ri.Printf( PRINT_ALL, "TWORLD cpu ms per frame: cull %.2f, uniforms %.2f, fill %.2f, draw %.2f (frame %.2f)\n",
				s_twTime[0] / statN, s_twTime[1] / statN, s_twTime[2] / statN, s_twTime[3] / statN, 1000.0f / fps );
			s_twTime[0] = s_twTime[1] = s_twTime[2] = s_twTime[3] = 0.0;
			ri.Printf( PRINT_ALL, "TWORLD view: %.0f fps, %i of %i instances (lod %i/%i/%i, %i too small), %i draws, %i tris%s\n",
				fps, tw->c_instances, tw->numInstances, tw->c_lod[0], tw->c_lod[1], tw->c_lod[2], tw->c_small,
				tw->c_draws, tw->c_indexes / 3, tw->c_uboFail ? " UNIFORM BUFFER FULL" : "" );
			ri.Printf( PRINT_ALL, "TWORLD lod switches: %.1f per frame (hysteresis %.2f)\n", tw->c_lodSwitch / statN, r_tworldLodHysteresis->value );
			tw->c_lodSwitch = 0;
		}
	}
}
