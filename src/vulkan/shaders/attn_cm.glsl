// For attention with 16 x 16 x 16 cooperative matrices whose elements a shader sets itself (attn_decode_cm, attn_prefill_cm, attn_gather_cm).
// They need the element layout coop_probe checks (its result 2): lane l has row l % 16 of an A matrix, columns 8 (l / 16) ..
// + 7, and column l % 16 of a B or accumulator matrix, rows 8 (l / 16) .. + 7. With K Q^T and then V^T W^T a lane keeps the
// scores and the output of one query, and the scores lie as the weights must.
#ifndef HD
#define HD 128
#endif
#define MA coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define MB coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#define ACC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer UV4 { uvec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer UV2 { uvec2 v[]; };

// Values 8 c .. + 7 of cache row r as f16 pairs. Only f16 and q8 caches (`common.glsl` has the layouts).
uvec4 ld8(U16 k, uint mode, uint r, uint c) {
    if (mode == 0u) return UV4(uint64_t(k)).v[r * (HD / 8) + c];
    uvec2 x = UV2(uint64_t(k)).v[r * (HD / 8 + HD / 128) + c] ^ 0x80808080u;
    float16_t d = uint16BitsToHalf(k.v[r * (HD / 2 + HD / 32) + HD / 2 + c / 4]);
    uvec4 h = uvec4(x, x) >> uvec4(0, 0, 16, 16);
    h = ((h & 0xffu) | (h & 0xff00u) << 8) | 0x64006400u;  // as ldkv4
    f16vec2 m = f16vec2(1152.0hf);
    return uvec4(packFloat2x16((unpackFloat2x16(h.x) - m) * d), packFloat2x16((unpackFloat2x16(h.z) - m) * d),
                 packFloat2x16((unpackFloat2x16(h.y) - m) * d), packFloat2x16((unpackFloat2x16(h.w) - m) * d));
}
