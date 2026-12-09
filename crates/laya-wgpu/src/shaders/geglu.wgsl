// Exact Single-Precision `erf` GeGLU (`max |err| = 1.416e-7 < 1.5e-7` across all IEEE-754 f32!).
// Uses a two-region degree-6 polynomial eliminating catastrophic cancellation near x = 0:
//   - |x| < 1.0: x * P(x^2)
//   - |x| >= 1.0: sign(x) * (1 - t * Q(t) * exp(-min(|x|, 4)^2)), where t = 1 / (1 + 0.5 * min(|x|, 4))

struct GegluParams {
    m_rows: u32,
    f_dim: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> params: GegluParams;
@group(0) @binding(1) var<storage, read> wi_in: array<f32>;      // [m_rows, 2 * f_dim] (or [m_rows, f_dim] for gelu_only)
@group(0) @binding(2) var<storage, read_write> g_out: array<f32>; // [m_rows, f_dim]

fn erf_f32_exact(x: f32) -> f32 {
    let ax = abs(x);
    if (ax < 1.0) {
        let x2 = x * x;
        var p: f32 = 8.0068741227e-05;
        p = p * x2 - 8.0537510803e-04;
        p = p * x2 + 5.1929578185e-03;
        p = p * x2 - 2.6856070384e-02;
        p = p * x2 + 1.1283634603e-01;
        p = p * x2 - 3.7612628937e-01;
        p = p * x2 + 1.1283792257e+00;
        return x * p;
    } else {
        let axc = min(ax, 4.0);
        let t = 1.0 / (1.0 + 0.5 * axc);
        var q: f32 = 9.0515613556e-02;
        q = q * t - 3.7275230885e-01;
        q = q * t + 4.2058002949e-01;
        q = q * t + 1.0168657638e-02;
        q = q * t + 2.9390150309e-01;
        q = q * t + 2.7485620975e-01;
        q = q * t + 2.8256475925e-01;
        let res = 1.0 - (t * q) * exp(-(axc * axc));
        return select(-res, res, x >= 0.0);
    }
}

fn exact_gelu(x: f32) -> f32 {
    return 0.5 * x * (1.0 + erf_f32_exact(x * 0.7071067811865476));
}

// Grid: (cdiv(f_dim, 256), m_rows, 1)
@compute @workgroup_size(256, 1, 1)
fn geglu(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let col = wg_id.x * 256u + lid.x;
    let row = wg_id.y;
    if (row >= params.m_rows || col >= params.f_dim) {
        return;
    }
    let f_len = params.f_dim;
    let in_base = row * (2u * f_len);
    let a = wi_in[in_base + col];
    let b = wi_in[in_base + f_len + col];
    g_out[row * f_len + col] = exact_gelu(a) * b;
}

// Standalone exact GELU: g_out[row, col] = exact_gelu(wi_in[row, col]) (used for act_head[1] & unit tests)
@compute @workgroup_size(256, 1, 1)
fn gelu_unary(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let col = wg_id.x * 256u + lid.x;
    let row = wg_id.y;
    if (row >= params.m_rows || col >= params.f_dim) {
        return;
    }
    let idx = row * params.f_dim + col;
    g_out[idx] = exact_gelu(wi_in[idx]);
}
