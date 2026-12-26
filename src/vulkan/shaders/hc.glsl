// Shared by the fused hyper-connection kernels; include it after common.glsl.
// quant_x's rounding (one scale per 32 values) for 8 values an invocation already holds: 4 neighbouring lanes share a scale.
void quant8(float v[8], out uint lo, out uint hi, out float d) {
    float mx = 0.0;
    [[unroll]] for (uint j = 0; j < 8; j++) mx = max(mx, abs(v[j]));
    mx = max(mx, subgroupShuffleXor(mx, 1));
    mx = max(mx, subgroupShuffleXor(mx, 2));
    d = rcp_d(mx, 127.0);
    float id = mx > 0.0 ? rcp_d(127.0, mx) : 0.0;
    int r[8];
    [[unroll]] for (uint j = 0; j < 8; j++) r[j] = int(roundEven(v[j] * id));
    lo = pack4(r[0], r[1], r[2], r[3]);
    hi = pack4(r[4], r[5], r[6], r[7]);
}
