# [THEED-OPENJK-004] cooked-world shaders: NicJK rd-vulkan GLSL 450 -> Rend2 GLSL 1.50 (+ extensions)
#
# Usage:  python vk_to_gl_tworld.py <nicjk>/codemp/rd-vulkan/shaders/glsl/tworld  codemp/rd-rend2/glsl/tworld.glsl
#
# The shader bodies are kept as they are; only the interface changes:
#   - Vulkan descriptor sets / bindings -> plain uniforms (tr_tworld.cpp sets the sampler units and block bindings)
#   - push constant block              -> uniform mat4 mvp
#   - specialization constants         -> uniforms in the alpha-tested program (TW_ALPHA_TEST), constants (0) otherwise
#   - varyings lose their locations (GLSL 1.50 matches them by name); vertex inputs and the colour output keep theirs
#     (GL_ARB_explicit_attrib_location)
#   - gl_VertexIndex                   -> the mesh-local vertex number (gl_VertexID minus the mesh's first vertex,
#                                        which the instance record carries in in_gi.b)
#   - dFdy                             -> -dFdy: GL's window y runs up, Vulkan's down (normal maps, flat normals)
#   - textureGather( s, p, 0 )         -> textureGather( s, p ) (GL_ARB_texture_gather; component 0 is the default)
#   - names GLSL 1.50 reserves (packed, sample, filter, ...) get a tw_ prefix
# The output is one Rend2 .glsl file with /*[Vertex]*/ and /*[Fragment]*/ sections (compact_glsl turns it into
# fallback_tworldProgram).
import re
import sys
from pathlib import Path


RESERVED_150 = ('packed', 'input', 'output', 'filter', 'sample', 'active', 'common', 'partition', 'half', 'fixed',
                'superp', 'interface', 'long', 'short', 'double', 'unsigned', 'resource', 'patch', 'subroutine')


def convert(src: str, stage: str) -> str:
    out = []
    lines = src.replace('\r\n', '\n').split('\n')
    i = 0
    while i < len(lines):
        ln = lines[i]
        s = ln.strip()
        if s.startswith('#version'):
            i += 1
            continue
        # push constants
        if s.startswith('layout(push_constant)'):
            j = i
            while not lines[j].strip().startswith('};'):
                j += 1
            out.append('uniform mat4 mvp;\t\t\t\t// world -> clip')
            i = j + 1
            continue
        # gl_PerVertex redeclaration
        if s.startswith('out gl_PerVertex'):
            j = i
            while not lines[j].strip().startswith('};'):
                j += 1
            i = j + 1
            continue
        # specialization constants
        m = re.match(r'\s*layout\s*\(\s*constant_id\s*=\s*\d+\s*\)\s*const\s+(\w+)\s+(\w+)\s*=.*;', ln)
        if m:
            # a uniform only in the alpha-tested program (TW_ALPHA_TEST); a constant elsewhere, so the compiler drops the
            # discard and the GPU keeps its early depth test for solid materials (Vulkan gets that from the constant)
            zero = '0' if m.group(1) == 'int' else '0.0'
            out.append('#ifdef TW_ALPHA_TEST\nuniform %s %s;\n#else\nconst %s %s = %s;\n#endif' % (m.group(1), m.group(2), m.group(1), m.group(2), zero))
            i += 1
            continue
        # samplers and uniform blocks
        ln = re.sub(r'layout\s*\(\s*set\s*=\s*\d+\s*,\s*binding\s*=\s*\d+\s*\)\s*uniform\s+sampler', 'uniform sampler', ln)
        ln = re.sub(r'layout\s*\(\s*set\s*=\s*\d+\s*,\s*binding\s*=\s*\d+\s*\)\s*uniform\s+(\w+)\s*\{', r'layout(std140) uniform \1 {', ln)
        # varyings: strip locations; keep vertex inputs and fragment outputs
        m = re.match(r'(\s*)layout\s*\(\s*location\s*=\s*\d+\s*\)\s*((?:flat\s+)?)(in|out)\b(.*)$', ln)
        if m:
            direction = m.group(3)
            is_varying = (stage == 'vertex' and direction == 'out') or (stage == 'fragment' and direction == 'in')
            if is_varying:
                ln = m.group(1) + m.group(2) + direction + m.group(4)
        # names that GLSL 1.50 reserves (allowed in 4.50): renamed outside comments
        code, sep, comment = ln.partition('//')
        for w in RESERVED_150:
            code = re.sub(r'\b' + w + r'\b', 'tw_' + w, code)
        ln = code + sep + comment
        ln = ln.replace('gl_VertexIndex', '( gl_VertexID - int( in_gi.b ) )')
        ln = re.sub(r'\bdFdy\s*\(', 'tw_dFdy(', ln)
        ln = re.sub(r'textureGather\(\s*([^,]+),\s*([^;]+?),\s*0\s*\)', r'textureGather( \1, \2 )', ln)
        out.append(ln)
        i += 1
    return '\n'.join(out)


HELPERS = '''// GL window y runs up, Vulkan's down: dFdy has the opposite sign there
vec2 tw_dFdy( vec2 v ) { return -dFdy( v ); }
vec3 tw_dFdy( vec3 v ) { return -dFdy( v ); }
float tw_dFdy( float v ) { return -dFdy( v ); }
'''


def main():
    src_dir = Path(sys.argv[1])
    dst = Path(sys.argv[2])
    vert = convert((src_dir / 'tworld.vert').read_text(encoding='utf-8'), 'vertex')
    frag = convert((src_dir / 'tworld.frag').read_text(encoding='utf-8'), 'fragment')
    # the depth prepass and the shading pass use different programs with this vertex shader: their depths must be
    # bit-identical for the shading pass's "equal" depth test
    vert = 'invariant gl_Position;\n' + vert
    # the helpers go after the last block declaration, before the first function of the fragment shader
    k = frag.find('\nvec3 local_lights(')
    if k < 0:
        k = frag.find('\nvoid main(')
    frag = frag[:k] + '\n' + HELPERS + frag[k:]
    # the original main becomes tw_main; the new main also writes Rend2's second colour output (the glow buffer of
    # r_dynamicGlow 1, which Movie Duels turns on by default): the cooked world does not glow, so black. Without it
    # the buffer keeps whatever was there and the glow pass blurs it over the screen.
    # TW_FLAT (r_tworldDebugFlat, the depth prepass): a constant colour and nothing else.
    k = frag.find('\nvoid main() {')
    frag = frag[:k] + '\nvoid tw_main() {' + frag[k + len('\nvoid main() {'):]
    frag = frag.replace('layout(location = 0) out vec4 out_color;',
                        'layout(location = 0) out vec4 out_color;\nlayout(location = 1) out vec4 out_Glow;\t\t// Rend2 glow buffer (r_dynamicGlow)')
    # TW_FLAT + TW_ALPHA_TEST: the depth prepass of alpha-tested materials (foliage) - the same test on the first
    # texture's alpha as the full shader, nothing else
    frag = frag.rstrip('\n') + ('\n\nvoid main() {\n#ifdef TW_FLAT\n'
                                '#ifdef TW_ALPHA_TEST\n\tfloat ta = texture( texture0, frag_tex_coord ).a;\n'
                                '\tif ( alpha_test_func == 1 ) { if ( ta == alpha_test_value ) discard; }\n'
                                '\telse if ( alpha_test_func == 2 ) { if ( ta >= alpha_test_value ) discard; }\n'
                                '\telse if ( alpha_test_func == 3 ) { if ( ta < alpha_test_value ) discard; }\n#endif\n'
                                '\tout_color = vec4( 0.5, 0.5, 0.5, 1.0 );\n'
                                '#else\n\ttw_main();\n#endif\n\tout_Glow = vec4( 0.0, 0.0, 0.0, out_color.a );\n}\n')
    header = ('// Generated by tools/theed/vk_to_gl_tworld.py from NicJK rd-vulkan shaders/glsl/tworld (tworld.vert, tworld.frag).\n'
              '// [THEED-OPENJK-004] cooked-world shaders. Edit the converter or the Vulkan originals, not this file.\n')
    dst.write_text('/*[Vertex]*/\n' + header + vert.strip('\n') + '\n\n/*[Fragment]*/\n' + header + frag.strip('\n') + '\n',
                   encoding='utf-8', newline='\n')
    print('wrote', dst, len(vert.splitlines()), 'vertex lines,', len(frag.splitlines()), 'fragment lines')


if __name__ == '__main__':
    main()
