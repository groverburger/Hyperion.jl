# ─── Live shadow GPU kernel + cross-platform driver ──────────────────────
#
# The kernel is backend-agnostic — it uses only KernelAbstractions macros
# and IEEE-mandated Float32 ops (+, −, *, /, sqrt, fma), with transcendentals
# replaced by deterministic LUTs. Every output stage is verified byte-exact
# across Apple Silicon CPU ↔ Metal ↔ NVIDIA CUDA on 15 representative
# timestamps at 896×512 scale (630 SHAs, 100% match — kernel raw UInt8,
# palette-applied RGB, PNG roundtrip, and Float32 diagnostics). By
# construction the same guarantees extend to any IEEE 754 + hardware-FMA
# backend (AMD ROCm, Intel oneAPI, Linux x86 CPU).
#
# Before modifying the arithmetic in this file, read
# docs/cross-vendor-determinism.md — especially the `(a*b) ± c` rule
# (items 5 + 8): any mul-then-add/sub pattern reconstructible from
# connected statements must be wrapped in explicit `fma` or it becomes
# a per-vendor fusion coin flip.
#
# The caller provides the backend + device-array constructor. Typical use:
#
#   using Metal
#   sun, dsn = generate_live_shadow_frame_gpu(
#       ldem, origin_r, origin_c, H, W, sun_pos, earth_pos, 0.0;
#       max_mipmaps = max_mm, min_mipmaps = min_mm,
#       backend = Metal.MetalBackend(), DeviceArray = Metal.MtlArray)
#
# On NVIDIA:
#
#   using CUDA
#   sun, dsn = generate_live_shadow_frame_gpu(
#       ...; backend = CUDA.CUDABackend(), DeviceArray = CUDA.CuArray)
#
# Float32 throughout so the kernel runs on any GPU regardless of
# Float64 support.

using KernelAbstractions

# ─── GPU-side helpers ────────────────────────────────────────────────────

@inline function _gpu_atan2_lut_live(y::Float32, x::Float32,
                                     atan_lut, atan_scale::Float32)::Float32
    (x == 0f0 && y == 0f0) && return 0f0
    neg_x = x < 0f0; neg_y = y < 0f0
    ax = neg_x ? -x : x; ay = neg_y ? -y : y
    swap = ay > ax
    num = swap ? ax : ay; den = swap ? ay : ax
    t = den == 0f0 ? 0f0 : num / den
    scaled = t * atan_scale
    i0 = unsafe_trunc(Int32, scaled)
    i0 = clamp(i0, Int32(0), Int32(ATAN_LUT_SIZE - 2))
    frac = scaled - Float32(i0)
    v0 = atan_lut[i0 + 1]; v1 = atan_lut[i0 + 2]
    # Linear interpolation: explicit fma so neither Metal nor CUDA can pick
    # `(a*b) + c` fusion independently. Without this, NVPTX (fp-contract=fast)
    # fuses while Apple Air does not, producing a 1-ULP drift in `angle` that
    # propagates to the per-ray Float32 horizon hashes (de, d_0..d_7). Both
    # vendors emit air.fma.f32 / fma.rn.f32 from the explicit form.
    angle = fma(frac, v1 - v0, v0)
    swap && (angle = PI_HALF_F32 - angle)
    if neg_x && neg_y; angle = -(PI_F32 - angle)
    elseif neg_x;      angle = PI_F32 - angle
    elseif neg_y;      angle = -angle
    end
    return angle
end

# Convert a (num, den_sq) slope representation to degrees via the atan LUT.
# slope = num/sqrt(den_sq). One sqrt + one division (inside the LUT) total —
# moved out of the ray-cast inner loop to keep that hot path div/sqrt-free.
# The den_sq=0 sentinel maps to atan2(-1, 0) = -π/2 exactly (= -90°).
@inline function _gpu_slope_to_deg_sq(num::Float32, den_sq::Float32,
                                       atan_lut, atan_scale::Float32)::Float32
    rad = _gpu_atan2_lut_live(num, sqrt(den_sq), atan_lut, atan_scale)
    return rad * Float32(180.0 / π)
end

# ─── Hierarchical ray cast (GPU) ──────────────────────────────────────────
# Mipmaps are passed as 5 separate arrays (element type generic — Int16 for
# the 20 m LDEM, Float32 for site DEMs; KernelAbstractions doesn't take
# tuples-of-arrays well for Metal). Levels are always 5.

# Approximate slope in (num, den_sq) form so the caller can compare via
# squared cross-multiplication — no in-loop division by a variable. The
# constant `(2*R_m)` division from the flat-Earth drop term is replaced by
# multiplication with the CPU-precomputed `inv_2R_m`. `pixel_size_m`
# converts pixel-units distance to meters; the LDEM (20m) path passes
# `20.0f0` and the 1m site path passes `1.0f0` — both are runtime
# parameters but their bit pattern is the same as the prior literal so
# bit-exactness is preserved.
@inline function _gpu_approx_slope_sq(elev_m::Float32, dist_pix::Float32,
                                       q_elev_m::Float32,
                                       pixel_size_m::Float32,
                                       slope_safety::Float32)
    horizontal_m = dist_pix * pixel_size_m
    hsq = horizontal_m * horizontal_m
    # delta = (elev_m − q_elev_m) − hsq·INV_2R_M, plus a slope-units
    # safety margin (added as `+ slope_safety · horizontal_m` to delta —
    # equivalent to slope_safe = slope + slope_safety) to bound the
    # approximation error vs the level-0 stereographic projection. The
    # missing term in the level-0 formula contributes up to `rho_q/R`
    # in slope units (see docs/cross-vendor-determinism.md bug 16),
    # which dominates for the 1 m site DEM and is negligible for the
    # LDEM. Pass `slope_safety = qrho_km · INV_R_KM_F32 + ε` per
    # query to make the approximation reliably pessimistic, restoring
    # bit-exactness with mipmaps enabled. All `(a*b) ± c` patterns are
    # explicit fmas (rules 5/8/14).
    delta_no_safety = fma(-hsq, INV_2R_M_F32, elev_m - q_elev_m)
    delta = fma(slope_safety, horizontal_m, delta_no_safety)
    return delta, hsq
end

# slope_a > slope_b, where each slope = num/sqrt(den_sq). Cross-multiplied
# squared form avoids the in-loop sqrt+div that diverges between Metal's
# IEEE-precise ops and CUDA's approximate `div.approx.f32` / `sqrt.approx.f32`.
# Sentinel: (num=-1, den_sq=0) represents -Inf and is strictly less than any
# slope with den_sq > 0 (handled by the sign-split below).
@inline function _gpu_gt_slope_sq(an::Float32, ad::Float32,
                                   bn::Float32, bd::Float32)::Bool
    a_pos = an >= 0f0
    b_pos = bn >= 0f0
    a_pos && !b_pos && return true
    !a_pos && b_pos && return false
    lhs = (an * an) * bd
    rhs = (bn * bn) * ad
    return a_pos ? (lhs > rhs) : (lhs < rhs)
end

# num/sqrt(den_sq) >= threshold. Split on threshold sign so we compare
# squared quantities only when signs agree; opposite signs resolve trivially.
@inline function _gpu_ge_threshold_sq(num::Float32, den_sq::Float32,
                                       thr::Float32, thr_sq::Float32)::Bool
    if thr >= 0f0
        return (num >= 0f0) && ((num * num) >= thr_sq * den_sq)
    else
        num >= 0f0 && return true
        return (num * num) <= thr_sq * den_sq
    end
end

@inline function _gpu_accumulate_level0_sample_sq(
        dem, row_i::Int32, col_i::Int32,
        cx::Float32, cy::Float32,
        q_elev_m::Float32,
        qx::Float32, qy::Float32,
        qz_pos::Float32,
        M31::Float32, M32::Float32, M33::Float32,
        observer_km::Float32,
        threshold::Float32, threshold_sq::Float32,
        s0::Float32, l0::Float32,
        pixel_size_km::Float32,
        elev_scale_to_m::Float32,
        R_km::Float32,
        max_num::Float32, max_den_sq::Float32)
    @inbounds e11 = Float32(dem[row_i + Int32(1), col_i + Int32(1)])
    @inbounds e21 = Float32(dem[row_i + Int32(1), col_i + Int32(2)])
    @inbounds e12 = Float32(dem[row_i + Int32(2), col_i + Int32(1)])
    @inbounds e22 = Float32(dem[row_i + Int32(2), col_i + Int32(2)])
    fx = cx - Float32(col_i)
    fy = cy - Float32(row_i)
    # Bilinear with explicit fma chain for vendor-independent
    # single-rounding semantics.
    w11 = (1.0f0 - fx) * (1.0f0 - fy)
    w21 =       fx   * (1.0f0 - fy)
    w12 = (1.0f0 - fx) *       fy
    w22 =       fx   *       fy
    elev_raw = fma(w22, e22,
                 fma(w12, e12,
                   fma(w21, e21, w11 * e11)))
    elev_m = elev_raw * elev_scale_to_m

    # Stereographic projection — zero sqrt, one division per step.
    e_km = (cx - s0) * pixel_size_km
    n_km = (l0 - cy) * pixel_size_km
    rho2 = fma(n_km, n_km, e_km * e_km)
    R_total = fma(elev_m, 0.001f0, R_km)
    dn = fma(rho2, INV_4R_KM2_F32, 1.0f0)
    two_u2 = rho2 * (Float32(2.0) * INV_4R_KM2_F32)
    inv_dn = 1.0f0 / dn
    scale = R_total * inv_dn
    common = scale * INV_R_KM_F32
    dx = fma(common, n_km, -qx)
    dy = fma(common, e_km, -qy)
    sample_minus_qz = fma(scale, two_u2, -qz_pos)
    dz = fma(q_elev_m - elev_m, 0.001f0, sample_minus_qz)
    lz_geom = fma(M33, dz, fma(M32, dy, M31 * dx))
    lz = lz_geom - observer_km

    d_sq = fma(dz, dz, fma(dy, dy, dx * dx))
    alen_sq = fma(-lz_geom, lz_geom, d_sq)
    hit = false
    if alen_sq > 0.0f0 && _gpu_gt_slope_sq(lz, alen_sq, max_num, max_den_sq)
        max_num = lz
        max_den_sq = alen_sq
        hit = _gpu_ge_threshold_sq(lz, alen_sq, threshold, threshold_sq)
    end
    return max_num, max_den_sq, hit
end

@inline function _gpu_cast_ray_state(
        max0, max1, max2, max3, max4,
        ldem_H::Int32, ldem_W::Int32,
        query_col::Float32, query_row::Float32,
        q_elev_m::Float32,
        qx::Float32, qy::Float32, qz::Float32,
        qz_pos::Float32, slope_safety::Float32,
        M31::Float32, M32::Float32, M33::Float32,
        ray_cos::Float32, ray_sin::Float32,
        observer_km::Float32,
        threshold::Float32,
        max_d_pixels::Float32,
        ldem_s0::Float32, ldem_l0::Float32,
        R_km::Float32,
        pixel_size_km::Float32, pixel_size_m::Float32,
        mipmap_base::Float32, elev_scale_to_m::Float32,
        max_num::Float32, max_den_sq::Float32,
        start_d_pixels::Float32)
    # Track the running max slope in (num, den_sq) form so the hot path uses
    # only *, +, fma, and <. Sentinel (-1, 0) encodes "-Inf slope" and is
    # strictly less than any real (num, den_sq>0) pair.
    threshold_sq = threshold * threshold
    base_step = Float32(0.70710698)
    d = max(start_d_pixels, 1.0f0)
    exit_d = d
    terminated = false
    @inbounds while d <= max_d_pixels && !terminated
        # Direct compares — log2 differs across compilers (CPU vs Metal
        # log2 diverges ~3 ULP, crossing integer boundaries at dm≈2^n-ε).
        lvl = d < mipmap_base         ? Int32(0) :
              d < 2.0f0*mipmap_base   ? Int32(1) :
              d < 4.0f0*mipmap_base   ? Int32(2) :
              d < 8.0f0*mipmap_base   ? Int32(3) : Int32(4)

        # Explicit fma: ray position determines which mipmap cell we sample
        # every step. If Metal contracts this to fma and CUDA doesn't (or
        # picks a different rounding), `unsafe_trunc` can land on different
        # integer cells at cell boundaries → divergent terrain samples →
        # different max_slope → different UInt8 output. This was the single
        # biggest contributor to the residual Metal↔CUDA drift.
        cx = fma(ray_cos, d, query_col)
        cy = fma(ray_sin, d, query_row)
        col_i = unsafe_trunc(Int32, cx)
        row_i = unsafe_trunc(Int32, cy)
        if col_i < Int32(0) || col_i >= ldem_W || row_i < Int32(0) || row_i >= ldem_H
            exit_d = d
            break
        end

        skip_to_next = false
        if lvl > Int32(0)
            shift = lvl
            mm_col = (col_i >> shift) + Int32(1)
            mm_row = (row_i >> shift) + Int32(1)
            # Read max only — most cells skip, saves the min read on those.
            mx_v = lvl == Int32(1) ? max1[mm_row, mm_col] :
                   lvl == Int32(2) ? max2[mm_row, mm_col] :
                   lvl == Int32(3) ? max3[mm_row, mm_col] :
                                     max4[mm_row, mm_col]
            max_elev_m = Float32(mx_v) * elev_scale_to_m
            cell_w = Float32(Int32(1) << lvl)
            half_diag = cell_w * 0.707107f0
            d_near = max(0.5f0, d - half_diag)
            cmax_num, cmax_den_sq = _gpu_approx_slope_sq(max_elev_m, d_near, q_elev_m, pixel_size_m, slope_safety)
            # cmax < max_slope iff max_slope > cmax — reuse the gt helper.
            if _gpu_gt_slope_sq(max_num, max_den_sq, cmax_num, cmax_den_sq)
                # Advance d by `n_skip` repeated `+ base_step` additions —
                # bit-exact equivalent to taking n_skip level-0 base_step
                # iterations without sampling. We MUST loop instead of
                # `d += n_skip * base_step` because Float32 multiplication
                # rounds differently than n accumulated additions, and a
                # 1-ULP drift in d cascades through `unsafe_trunc(cx)`,
                # bilinear cell selection, and running_max evolution.
                # n_skip = ceil(2^lvl / 0.7071): 3, 6, 12, 23 for lvls 1-4.
                # Chosen so the post-skip d lands on the mipmap-off path's
                # sample grid (`1 + k·bs`), making the next level-0 sample
                # bit-identical to where the no-skip path would arrive.
                #
                # We must also check bounds at each intermediate step:
                # otherwise a ray exiting the DEM mid-skip would be detected
                # by the no-mipmap path (which checks bounds at every step)
                # but missed by the mipmap path (which would skip over the
                # boundary and sample invalid out-of-bounds terrain).
                # Use `terminated` as a sentinel signalling "exited bounds
                # mid-skip"; the outer while-loop sees `!terminated` and
                # exits naturally.
                n_skip = lvl == Int32(1) ? Int32(3) :
                         lvl == Int32(2) ? Int32(6) :
                         lvl == Int32(3) ? Int32(12) :
                                           Int32(23)
                exited_in_skip = false
                @inbounds for _ in Int32(1):n_skip
                    d += base_step
                    cx_chk = fma(ray_cos, d, query_col)
                    cy_chk = fma(ray_sin, d, query_row)
                    ci_chk = unsafe_trunc(Int32, cx_chk)
                    ri_chk = unsafe_trunc(Int32, cy_chk)
                    if ci_chk < Int32(0) || ci_chk >= ldem_W || ri_chk < Int32(0) || ri_chk >= ldem_H
                        exited_in_skip = true
                        exit_d = d
                        break
                    end
                end
                if exited_in_skip
                    break    # break the outer while-loop — ray exited bounds
                end
                skip_to_next = true
            end
            # The cmin (whole-cell-blocks) early termination was removed:
            # when triggered, it set `max_num = threshold; max_den_sq = 1`
            # which produces a *different* atan2 result than the level-0
            # sample termination (which sets max_num/max_den_sq to the
            # specific sample's lz / alen_sq, slightly larger than the
            # threshold). For bit-exactness with the mipmap-off path —
            # where termination always runs through the level-0 path —
            # we always fall through to the level-0 sample below. The
            # level-0 sample within a cell that satisfies cmin > threshold
            # is guaranteed to give slope ≥ cmin > threshold (bilinear
            # preserves the cell's elevation range), so termination still
            # fires there. The cost is one extra level-0 sample for the
            # ~rare cells that would have cmin-terminated, negligible
            # against the cmax-skip optimization which dominates.
        end

        if !skip_to_next && !terminated
            if col_i + Int32(1) >= ldem_W || row_i + Int32(1) >= ldem_H
                d += base_step
                exit_d = d
            else
                max_num, max_den_sq, terminated =
                    _gpu_accumulate_level0_sample_sq(
                        max0, row_i, col_i, cx, cy,
                        q_elev_m, qx, qy, qz_pos, M31, M32, M33,
                        observer_km, threshold, threshold_sq,
                        ldem_s0, ldem_l0, pixel_size_km,
                        elev_scale_to_m, R_km,
                        max_num, max_den_sq)
                d += base_step
                exit_d = d
            end
        end
    end
    return max_num, max_den_sq, exit_d, terminated
end

@inline function _gpu_cast_ray(
        max0, max1, max2, max3, max4,
        ldem_H::Int32, ldem_W::Int32,
        query_col::Float32, query_row::Float32,
        q_elev_m::Float32,
        qx::Float32, qy::Float32, qz::Float32,
        qz_pos::Float32, slope_safety::Float32,
        M31::Float32, M32::Float32, M33::Float32,
        ray_cos::Float32, ray_sin::Float32,
        observer_km::Float32,
        threshold::Float32,
        max_d_pixels::Float32,
        ldem_s0::Float32, ldem_l0::Float32,
        R_km::Float32,
        pixel_size_km::Float32, pixel_size_m::Float32,
        mipmap_base::Float32, elev_scale_to_m::Float32,
        atan_lut, atan_scale::Float32)
    max_num, max_den_sq, _, _ = _gpu_cast_ray_state(
        max0, max1, max2, max3, max4,
        ldem_H, ldem_W,
        query_col, query_row, q_elev_m,
        qx, qy, qz, qz_pos, slope_safety,
        M31, M32, M33, ray_cos, ray_sin,
        observer_km, threshold, max_d_pixels,
        ldem_s0, ldem_l0, R_km,
        pixel_size_km, pixel_size_m,
        mipmap_base, elev_scale_to_m,
        -1.0f0, 0.0f0, 1.0f0)
    # One-shot conversion back to degrees — the only sqrt+div in this call.
    return _gpu_slope_to_deg_sq(max_num, max_den_sq, atan_lut, atan_scale)
end

@inline function _gpu_sun_fraction_from_rays(
        sun_el_deg::Float32,
        d_0::Float32, d_1::Float32, d_2::Float32, d_3::Float32,
        d_4::Float32, d_5::Float32, d_6::Float32, d_7::Float32)
    frac = SUN_TICK_FRAC_INITIAL
    pos = Int32(0)
    left_el = d_0
    right_el = d_1
    bucket_delta = right_el - left_el
    px = 0.0f0
    @inbounds for i in Int32(1):Int32(16)
        sc = i == Int32(1)  ? 0.09395602f0 :
             i == Int32(2)  ? 0.15739954f0 :
             i == Int32(3)  ? 0.19606979f0 :
             i == Int32(4)  ? 0.22323528f0 :
             i == Int32(5)  ? 0.24278899f0 :
             i == Int32(6)  ? 0.25647780f0 :
             i == Int32(7)  ? 0.26521143f0 :
             i == Int32(8)  ? 0.26947215f0 :
             i == Int32(9)  ? 0.26947215f0 :
             i == Int32(10) ? 0.26521143f0 :
             i == Int32(11) ? 0.25647780f0 :
             i == Int32(12) ? 0.24278899f0 :
             i == Int32(13) ? 0.22323528f0 :
             i == Int32(14) ? 0.19606979f0 :
             i == Int32(15) ? 0.15739954f0 :
                              0.09395602f0
        horizon_el = fma(frac, bucket_delta, left_el)
        delta = (sun_el_deg + sc) - horizon_el
        px += clamp(delta, 0.0f0, 2.0f0 * sc)
        frac += SUN_TICK_STEP
        if frac >= 1.0f0
            pos += Int32(1)
            left_el = right_el
            right_el = pos == Int32(1) ? d_2 :
                       pos == Int32(2) ? d_3 :
                       pos == Int32(3) ? d_4 :
                       pos == Int32(4) ? d_5 :
                       pos == Int32(5) ? d_6 : d_7
            bucket_delta = right_el - left_el
            frac -= 1.0f0
        end
    end
    return px * INV_MAX_PHOTONS
end

@inline function _gpu_encode_sun_u8(sun_frac::Float32)
    return UInt8(clamp(unsafe_trunc(Int32, 255.0f0 * sun_frac),
                       Int32(0), Int32(255)))
end

@inline function _gpu_encode_dsn_u8(over_hz_deg::Float32)
    return UInt8(clamp(unsafe_trunc(Int32, floor(over_hz_deg * 10.0f0)),
                       Int32(0), Int32(250)))
end

@inline function _gpu_stereo_query_setup(
        col::Float32, row::Float32, elev_m::Float32,
        s0::Float32, l0::Float32,
        pixel_size_km::Float32, R_km::Float32)
    qe_km = (col - s0) * pixel_size_km
    qn_km = (l0 - row) * pixel_size_km
    rho2_q = fma(qn_km, qn_km, qe_km * qe_km)
    R_total_q = fma(elev_m, 0.001f0, R_km)
    denom_q = fma(rho2_q, INV_4R_KM2_F32, 1.0f0)
    inv_denom_q = 1.0f0 / denom_q
    u2_q_m1 = fma(rho2_q, INV_4R_KM2_F32, -1.0f0)
    factor_M = INV_R_KM_F32 * inv_denom_q
    M31 = qn_km * factor_M
    M32 = qe_km * factor_M
    M33 = u2_q_m1 * inv_denom_q
    qx = R_total_q * M31
    qy = R_total_q * M32
    qz = R_total_q * M33
    qz_pos = R_total_q * ((rho2_q * (Float32(2.0) * INV_4R_KM2_F32)) *
                           inv_denom_q)
    return qx, qy, qz, qz_pos, M31, M32, M33, rho2_q
end

# ─── Chunked dispatch ────────────────────────────────────────────────────

# macOS kills a Metal command buffer that holds the GPU long enough to stall
# the display (kIOGPUCommandBufferCallbackErrorImpactingInteractivity), so a
# frame is launched as several short dispatches instead of one. A fixed pixel
# count cannot bound the time of a dispatch: per-pixel cost varies ~40x across
# one frame (terrain, sun angle), and an M1 is several times slower than an
# M4. So on a GPU each chunk is synchronized and timed, and the next one is
# sized to take about the target time. Each pixel is independent, so
# splitting does not change any output bit.
#
# The floor matters as much as the target. The costliest pixels each take
# ~140 ms of serial work in one GPU thread (M4 Pro), so no chunk can be faster
# than that, however small. A chunk smaller than the number of threads the GPU
# runs at once only leaves cores idle: with a 256-pixel floor a frame took
# hours. GPU_CHUNK_MIN keeps chunks large enough to fill an M1-class GPU.
const GPU_CHUNK_TARGET_MS = 40.0   # override with ENV["HYP_GPU_CHUNK_MS"]
const GPU_CHUNK_MIN = 8192         # override with ENV["HYP_GPU_CHUNK_MIN"]
const GPU_CHUNK_MAX = 65536

function _positive_env(name, default, parse_as)
    v = get(ENV, name, "")
    isempty(v) && return default
    x = tryparse(parse_as, v)
    (x === nothing || !(x > 0)) && error("$name must be a positive number, got \"$v\"")
    return x
end
_gpu_chunk_target_ms() = _positive_env("HYP_GPU_CHUNK_MS", GPU_CHUNK_TARGET_MS, Float64)
_gpu_chunk_min() = _positive_env("HYP_GPU_CHUNK_MIN", GPU_CHUNK_MIN, Int)

# Chunk count and slowest chunk (ms) since the last reset; for diagnostics
# such as test/quick_gpu_check.jl. Updated only for time-sized GPU launches.
const _GPU_CHUNK_STATS = Ref((chunks = 0, max_ms = 0.0))
_reset_gpu_chunk_stats!() = (_GPU_CHUNK_STATS[] = (chunks = 0, max_ms = 0.0); nothing)

# Next chunk size from the last chunk's measured time. Shrinks as far as
# needed in one step, but not below `lo`; grows at most 2x per step, because
# cost changes from one region of the frame to the next and a cheap region
# says little about the next one.
function _next_chunk_size(last_n::Integer, last_ns::Integer, target_ns::Real, current::Integer;
                          lo::Integer = _gpu_chunk_min())
    ideal = floor(Int, min(last_n * target_ns / max(last_ns, 1), typemax(Int32)))
    hi = max(lo, min(2 * current, GPU_CHUNK_MAX))
    return clamp(ideal, lo, hi)
end

# The largest workgroup a GPU accepts depends on the compiled kernel, not just
# the device: a kernel that needs more registers per thread gets a smaller
# limit. These kernels are register-heavy, and GPUs with a fixed register file
# (M1-M2) can reject a size that an M3/M4 accepts. Metal.jl reports the limit
# with an ArgumentError before encoding anything; CUDA reports it as a launch
# that needs too many resources. Neither touches the output buffers.
_is_workgroup_too_large(err) = occursin(
    r"should not exceed|too many resources|OUT_OF_RESOURCES|exceeds kernel limit",
    sprint(showerror, err))

# Call `launch(idx_offset::Int32, ndrange::Int, workgroupsize)` once per chunk
# covering work items 1..n. The kernel adds `idx_offset` to `@index(Global)`.
#
# With a GPU `backend`, chunks are sized by time (see GPU_CHUNK_TARGET_MS) and
# each one is synchronized before the next is sent. With no backend or the CPU
# backend, the whole range is one launch. A fixed `chunk` overrides both.
#
# Build kernels without a static workgroup size and pass `workgroupsize`
# through. If the GPU rejects `workgroup_size` for this kernel, the remaining
# chunks run with `workgroupsize = nothing`, which lets the backend pick the
# largest size the compiled kernel supports. Pixels are independent, so the
# workgroup size never changes an output bit.
function _launch_chunked(launch, n::Integer, workgroup_size::Union{Integer,Nothing} = nothing;
                         backend = nothing, chunk::Union{Integer,Nothing} = nothing)
    adaptive = chunk === nothing && backend !== nothing &&
               !(backend isa KernelAbstractions.CPU)
    size = chunk !== nothing ? Int(chunk) : adaptive ? _gpu_chunk_min() : Int(n)
    target_ns = adaptive ? _gpu_chunk_target_ms() * 1e6 : 0.0
    wg = workgroup_size
    lo = 0
    while lo < n
        m = min(size, n - lo)
        t0 = time_ns()
        wg = _launch_one_chunk(launch, Int32(lo), m, wg)
        if adaptive
            Base.invokelatest(KernelAbstractions.synchronize, backend)
            dt = time_ns() - t0
            st = _GPU_CHUNK_STATS[]
            _GPU_CHUNK_STATS[] = (chunks = st.chunks + 1, max_ms = max(st.max_ms, dt / 1e6))
            size = _next_chunk_size(m, dt, target_ns, size)
            haskey(ENV, "HYP_DEBUG_CHUNKS") &&
                println(stderr, "gpu chunk: first=$lo n=$m ms=$(round(dt / 1e6, digits = 1)) next_n=$size")
        end
        lo += m
    end
    return nothing
end

# Launch one chunk; return the workgroup size to use for the next one.
function _launch_one_chunk(launch, off::Int32, m::Int, wg)
    if wg !== nothing
        try
            launch(off, m, wg)
            return wg
        catch err
            _is_workgroup_too_large(err) || rethrow()
            @warn "This GPU does not support workgroup size $wg for this kernel; " *
                  "using the largest size it supports instead" exception=err maxlog=1
        end
    end
    launch(off, m, nothing)
    return nothing
end

# ─── Main kernel: one work item per pixel ────────────────────────────────

# Scalar inputs of the live kernel, passed as one argument. Metal.jl binds
# every kernel argument (each array and each scalar) to its own buffer slot,
# and M1/M2 GPUs allow 31 slots per kernel. With the 18 scalars passed one by
# one the kernel needed 32 and failed to compile there ("indirect argument
# buffer resources exceeded for buffers (32/31)"). The default constructor
# converts each value to the field type, as the old typed arguments did.
struct _LiveKernelParams
    atan_scale::Float32
    ldem_H::Int32
    ldem_W::Int32
    H::Int32
    W::Int32
    ldem_origin_row::Int32
    ldem_origin_col::Int32
    observer_km::Float32
    ldem_s0::Float32
    ldem_l0::Float32
    R_km::Float32
    pixel_size_km::Float32
    pixel_size_m::Float32
    max_terrain_pix_scale::Float32
    mipmap_base::Float32
    elev_scale_to_m::Float32
    sun_half_angle_deg::Float32
    max_terrain_m::Float32
end


@kernel function _gpu_live_pixel_kernel!(
    sun_out, dsn_out,
    de_debug,                           # (H, W) Float32 — DSN horizon deg (pre-floor)
    sun_rays_debug,                     # (H, W, 8) Float32 — d_0..d_7 pre-integration
    @Const(max0), @Const(max1), @Const(max2), @Const(max3), @Const(max4),
    @Const(azel_packed),                # (H, W, 8) — see reads below
    @Const(atan_lut),
    params::_LiveKernelParams,
    idx_offset::Int32,
    ::Val{PSR}) where {PSR}

    (; atan_scale, ldem_H, ldem_W, H, W, ldem_origin_row, ldem_origin_col,
       observer_km, ldem_s0, ldem_l0, R_km, pixel_size_km, pixel_size_m,
       max_terrain_pix_scale, mipmap_base, elev_scale_to_m,
       sun_half_angle_deg, max_terrain_m) = params

    psr_mode = PSR

    idx = @index(Global)
    idx += idx_offset
    # PSR launches contain only surviving pixel coordinates, packed as exact Float32 integers.
    local_row = psr_mode ? unsafe_trunc(Int32, azel_packed[idx, Int32(1), Int32(9)]) : (idx - Int32(1)) ÷ W
    local_col = psr_mode ? unsafe_trunc(Int32, azel_packed[idx, Int32(1), Int32(10)]) : (idx - Int32(1)) % W
    packed_row = psr_mode ? idx : local_row + Int32(1)
    packed_col = psr_mode ? Int32(1) : local_col + Int32(1)
    if local_row < H
    ldem_col = ldem_origin_col + local_col
    ldem_row = ldem_origin_row + local_row

    # Query pixel 3D + ENU — sqrt-free, fma-explicit formulation. Only the
    # ENU row-3 (up) entries are needed because `alen_sq` is computed via
    # orthonormality inside the ray cast. Note this no longer matches the
    # CPU `_live_query_setup_f32` byte-for-byte; the CPU version is kept as
    # the source of truth for `_precompute_azel` and tests.
    qelev_raw = Float32(max0[ldem_row + Int32(1), ldem_col + Int32(1)])
    qelev_m = qelev_raw * elev_scale_to_m
    qx, qy, qz, qz_pos, M31, M32, M33, rho2_q =
        _gpu_stereo_query_setup(Float32(ldem_col), Float32(ldem_row),
                                qelev_m, ldem_s0, ldem_l0,
                                pixel_size_km, R_km)

    # `slope_safety` bounds the approximation error in `_gpu_approx_slope_sq`
    # vs the full level-0 stereographic projection. The missing term in
    # the approximation contributes up to `rho_q/R` in slope units; pad
    # by 0.01 (≈ 0.6° in angle) to cover residual second-order
    # discrepancies. Per-pixel constant. (The bilinear-footprint issue —
    # pool max not bounding bilinear samples within the cell — is fixed
    # separately by the halo'd 3×3 mipmap pool in _build_pool.)
    qrho_km = sqrt(rho2_q)
    slope_safety = fma(qrho_km, INV_R_KM_F32, Float32(0.01))

    # ── Read 8 precomputed channels (CPU-side; cross-platform bit-exact) ──
    # 1: sun_ray_cos     (sun direction in LDEM-grid frame, unit cos)
    # 2: sun_ray_sin     (unit sin)
    # 3: sun_el_deg
    # 4: earth_ray_cos
    # 5: earth_ray_sin
    # 6: earth_el_deg
    # 7: sun_slope_tan   (tan of sun-disk-top elevation, early-return threshold)
    # 8: dsn_slope_tan   (tan of earth elevation)
    sun_rc_base   = azel_packed[packed_row, packed_col, Int32(1)]
    sun_rs_base   = azel_packed[packed_row, packed_col, Int32(2)]
    sun_el_deg    = azel_packed[packed_row, packed_col, Int32(3)]
    earth_rc      = azel_packed[packed_row, packed_col, Int32(4)]
    earth_rs      = azel_packed[packed_row, packed_col, Int32(5)]
    earth_el_deg  = azel_packed[packed_row, packed_col, Int32(6)]
    sun_slope_thresh = azel_packed[packed_row, packed_col, Int32(7)]
    dsn_slope_thresh = azel_packed[packed_row, packed_col, Int32(8)]

    # Twilight skip at -10°. Matches TWILIGHT_SKIP_DEG in live_helpers.jl;
    # kept as a literal here (identical Float32 bit pattern) rather than
    # referencing the host const inside kernel source.
    sun_top_el_deg = sun_el_deg + sun_half_angle_deg
    sun_below = sun_top_el_deg <= -10.0f0
    earth_below = psr_mode || earth_el_deg <= -10.0f0

    # Dynamic max ray distance. Consolidated to one mul + one div (was two
    # divs + one mul) so vendor-specific `/ const` rounding can't accumulate.
    # `max_terrain_pix_scale` = 1.5 / pixel_size_m, computed CPU-side; for
    # the LDEM 20m path this is `0.075f0` (= 1.5/20) — same Float32 bit
    # pattern as the prior literal, so bit-exactness is preserved.
    HARD_CAP = 15000.0f0
    max_terrain_scaled = max_terrain_m * max_terrain_pix_scale
    sun_max_d = sun_slope_thresh > 0.005f0 ?
        min(HARD_CAP, max_terrain_scaled / sun_slope_thresh) : HARD_CAP
    dsn_max_d = dsn_slope_thresh > 0.005f0 ?
        min(HARD_CAP, max_terrain_scaled / dsn_slope_thresh) : HARD_CAP

    # ── Ray direction helpers ────────────────────────────────────────
    # Sun: 8 rays at ±{1/7, 3/7, 5/7, 1}×SUN_HALF_ANGLE (see
    # SUN_RAY_OFFSET_DEG in live_helpers.jl). Each ray is the sun-center
    # direction rotated by a small, compile-time offset.
    # Rotation: (rc, rs) = R(θ_k) · (sun_rc_base, sun_rs_base).
    # DSN: 1 ray at the exact earth direction (no interpolation).
    d_0 = Float32(-90.0); d_1 = Float32(-90.0)
    d_2 = Float32(-90.0); d_3 = Float32(-90.0)
    d_4 = Float32(-90.0); d_5 = Float32(-90.0)
    d_6 = Float32(-90.0); d_7 = Float32(-90.0)
    de = Float32(-90.0)

    if !sun_below
        c_k = SUN_RAY_OFFSET_COS[1]; s_k = SUN_RAY_OFFSET_SIN[1]
        rc = fma(-sun_rs_base, s_k, sun_rc_base * c_k)
        rs = fma( sun_rc_base, s_k, sun_rs_base * c_k)
        d_0 = _gpu_cast_ray(
            max0, max1, max2, max3, max4,
            ldem_H, ldem_W, Float32(ldem_col), Float32(ldem_row),
            qelev_m, qx, qy, qz, qz_pos, slope_safety, M31, M32, M33,
            rc, rs, observer_km, sun_slope_thresh, sun_max_d,
            ldem_s0, ldem_l0, R_km,
            pixel_size_km, pixel_size_m, mipmap_base,
            elev_scale_to_m, atan_lut, atan_scale)

        c_k = SUN_RAY_OFFSET_COS[2]; s_k = SUN_RAY_OFFSET_SIN[2]
        rc = fma(-sun_rs_base, s_k, sun_rc_base * c_k)
        rs = fma( sun_rc_base, s_k, sun_rs_base * c_k)
        d_1 = _gpu_cast_ray(
            max0, max1, max2, max3, max4,
            ldem_H, ldem_W, Float32(ldem_col), Float32(ldem_row),
            qelev_m, qx, qy, qz, qz_pos, slope_safety, M31, M32, M33,
            rc, rs, observer_km, sun_slope_thresh, sun_max_d,
            ldem_s0, ldem_l0, R_km,
            pixel_size_km, pixel_size_m, mipmap_base,
            elev_scale_to_m, atan_lut, atan_scale)

        c_k = SUN_RAY_OFFSET_COS[3]; s_k = SUN_RAY_OFFSET_SIN[3]
        rc = fma(-sun_rs_base, s_k, sun_rc_base * c_k)
        rs = fma( sun_rc_base, s_k, sun_rs_base * c_k)
        d_2 = _gpu_cast_ray(
            max0, max1, max2, max3, max4,
            ldem_H, ldem_W, Float32(ldem_col), Float32(ldem_row),
            qelev_m, qx, qy, qz, qz_pos, slope_safety, M31, M32, M33,
            rc, rs, observer_km, sun_slope_thresh, sun_max_d,
            ldem_s0, ldem_l0, R_km,
            pixel_size_km, pixel_size_m, mipmap_base,
            elev_scale_to_m, atan_lut, atan_scale)

        c_k = SUN_RAY_OFFSET_COS[4]; s_k = SUN_RAY_OFFSET_SIN[4]
        rc = fma(-sun_rs_base, s_k, sun_rc_base * c_k)
        rs = fma( sun_rc_base, s_k, sun_rs_base * c_k)
        d_3 = _gpu_cast_ray(
            max0, max1, max2, max3, max4,
            ldem_H, ldem_W, Float32(ldem_col), Float32(ldem_row),
            qelev_m, qx, qy, qz, qz_pos, slope_safety, M31, M32, M33,
            rc, rs, observer_km, sun_slope_thresh, sun_max_d,
            ldem_s0, ldem_l0, R_km,
            pixel_size_km, pixel_size_m, mipmap_base,
            elev_scale_to_m, atan_lut, atan_scale)

        c_k = SUN_RAY_OFFSET_COS[5]; s_k = SUN_RAY_OFFSET_SIN[5]
        rc = fma(-sun_rs_base, s_k, sun_rc_base * c_k)
        rs = fma( sun_rc_base, s_k, sun_rs_base * c_k)
        d_4 = _gpu_cast_ray(
            max0, max1, max2, max3, max4,
            ldem_H, ldem_W, Float32(ldem_col), Float32(ldem_row),
            qelev_m, qx, qy, qz, qz_pos, slope_safety, M31, M32, M33,
            rc, rs, observer_km, sun_slope_thresh, sun_max_d,
            ldem_s0, ldem_l0, R_km,
            pixel_size_km, pixel_size_m, mipmap_base,
            elev_scale_to_m, atan_lut, atan_scale)

        c_k = SUN_RAY_OFFSET_COS[6]; s_k = SUN_RAY_OFFSET_SIN[6]
        rc = fma(-sun_rs_base, s_k, sun_rc_base * c_k)
        rs = fma( sun_rc_base, s_k, sun_rs_base * c_k)
        d_5 = _gpu_cast_ray(
            max0, max1, max2, max3, max4,
            ldem_H, ldem_W, Float32(ldem_col), Float32(ldem_row),
            qelev_m, qx, qy, qz, qz_pos, slope_safety, M31, M32, M33,
            rc, rs, observer_km, sun_slope_thresh, sun_max_d,
            ldem_s0, ldem_l0, R_km,
            pixel_size_km, pixel_size_m, mipmap_base,
            elev_scale_to_m, atan_lut, atan_scale)

        c_k = SUN_RAY_OFFSET_COS[7]; s_k = SUN_RAY_OFFSET_SIN[7]
        rc = fma(-sun_rs_base, s_k, sun_rc_base * c_k)
        rs = fma( sun_rc_base, s_k, sun_rs_base * c_k)
        d_6 = _gpu_cast_ray(
            max0, max1, max2, max3, max4,
            ldem_H, ldem_W, Float32(ldem_col), Float32(ldem_row),
            qelev_m, qx, qy, qz, qz_pos, slope_safety, M31, M32, M33,
            rc, rs, observer_km, sun_slope_thresh, sun_max_d,
            ldem_s0, ldem_l0, R_km,
            pixel_size_km, pixel_size_m, mipmap_base,
            elev_scale_to_m, atan_lut, atan_scale)

        c_k = SUN_RAY_OFFSET_COS[8]; s_k = SUN_RAY_OFFSET_SIN[8]
        rc = fma(-sun_rs_base, s_k, sun_rc_base * c_k)
        rs = fma( sun_rc_base, s_k, sun_rs_base * c_k)
        d_7 = _gpu_cast_ray(
            max0, max1, max2, max3, max4,
            ldem_H, ldem_W, Float32(ldem_col), Float32(ldem_row),
            qelev_m, qx, qy, qz, qz_pos, slope_safety, M31, M32, M33,
            rc, rs, observer_km, sun_slope_thresh, sun_max_d,
            ldem_s0, ldem_l0, R_km,
            pixel_size_km, pixel_size_m, mipmap_base,
            elev_scale_to_m, atan_lut, atan_scale)
    end

    if !earth_below
        de = _gpu_cast_ray(
            max0, max1, max2, max3, max4,
            ldem_H, ldem_W, Float32(ldem_col), Float32(ldem_row),
            qelev_m, qx, qy, qz, qz_pos, slope_safety, M31, M32, M33,
            earth_rc, earth_rs, observer_km, dsn_slope_thresh, dsn_max_d,
            ldem_s0, ldem_l0, R_km,
            pixel_size_km, pixel_size_m, mipmap_base,
            elev_scale_to_m, atan_lut, atan_scale)
    end

    # ── Sun fraction integration (16 ticks across sun disk, 8 anchors) ──
    # Ticks are centered within their sub-intervals; frac starts at
    # half the step size and advances by SUN_TICK_STEP each tick.
    # The 16 ticks span the 7 anchor-intervals (= full sun disk).
    sun_frac = 0.0f0
    if !sun_below
        sun_frac = _gpu_sun_fraction_from_rays(
            sun_el_deg, d_0, d_1, d_2, d_3, d_4, d_5, d_6, d_7)
    end

    # ── DSN over-horizon — single ray, direct difference ─────────────
    over_hz_deg = earth_below ? Float32(-90.0) : (earth_el_deg - de)

    # ── Emit UInt8 ────────────────────────────────────────────────────
    if psr_mode
        # Classify before UInt8 quantization: even a tiny positive exposure retires it.
        sun_out[idx] = sun_frac
    else
    sun_u8 = _gpu_encode_sun_u8(sun_frac)
    dsn_u8 = _gpu_encode_dsn_u8(over_hz_deg)
    sun_out[local_row + Int32(1), local_col + Int32(1)] = sun_u8
    dsn_out[local_row + Int32(1), local_col + Int32(1)] = dsn_u8
    # Diagnostic: raw `de` (horizon elev in degrees) from the DSN ray cast,
    # before the over_hz subtraction and floor-to-UInt8. Lets cross-platform
    # diff isolate whether remaining DSN drift is in the ray cast output or
    # only in the floor rounding.
    de_debug[local_row + Int32(1), local_col + Int32(1)] = de
    # Diagnostic: all 8 sun-ray horizons (pre-integration). Lets us diff
    # individual sun rays across vendors, to locate exactly which pixels
    # and which rays drift before the sun-disk integration absorbs it.
    @inbounds sun_rays_debug[local_row + Int32(1), local_col + Int32(1), Int32(1)] = d_0
    @inbounds sun_rays_debug[local_row + Int32(1), local_col + Int32(1), Int32(2)] = d_1
    @inbounds sun_rays_debug[local_row + Int32(1), local_col + Int32(1), Int32(3)] = d_2
    @inbounds sun_rays_debug[local_row + Int32(1), local_col + Int32(1), Int32(4)] = d_3
    @inbounds sun_rays_debug[local_row + Int32(1), local_col + Int32(1), Int32(5)] = d_4
    @inbounds sun_rays_debug[local_row + Int32(1), local_col + Int32(1), Int32(6)] = d_5
    @inbounds sun_rays_debug[local_row + Int32(1), local_col + Int32(1), Int32(7)] = d_6
    @inbounds sun_rays_debug[local_row + Int32(1), local_col + Int32(1), Int32(8)] = d_7
    end  # normal frame outputs
    end  # close if local_row < H
end

# ─── High-level dispatch ─────────────────────────────────────────────────

# Single-source render core: phase-1 CPU precompute + kernel launch.
# Called by generate_live_shadow_frame_gpu (via render_terrain_stack_gpu).
function _render_stack_source_gpu(
                                         ldem::Matrix{T},
                                         ldem_origin_row::Int, ldem_origin_col::Int,
                                         H::Int, W::Int,
                                         sun_pos_km::NTuple{3, Float64},
                                         earth_pos_km::NTuple{3, Float64},
                                         observer_height_m::Float64;
                                         max_mipmaps::NTuple{N_MIPMAP_LEVELS, Matrix{T}},
                                         min_mipmaps::NTuple{N_MIPMAP_LEVELS, Matrix{T}},
                                         backend,
                                         DeviceArray,
                                         workgroup_size::Int=256,
                                         s0::Float32 = LDEM_S0_F32,
                                         l0::Float32 = LDEM_L0_F32,
                                         pixel_size_km::Float32 = 0.02f0,
                                         pixel_size_m::Float32 = 20.0f0,
                                         max_terrain_pix_scale::Float32 = 0.075f0,
                                         mipmap_base::Float32 = 100.0f0,
                                         elev_scale_to_m::Float32 = 0.5f0) where {T<:Real}
    observer_km = Float32(observer_height_m / 1000.0)
    ldem_H, ldem_W = size(ldem)

    # Phase 1: per-pixel ray directions + slopes on CPU.
    # 8 channels: (sun_rc, sun_rs, sun_el, earth_rc, earth_rs, earth_el,
    #              sun_tan, dsn_tan).
    sun_rc, sun_rs, sun_el, earth_rc, earth_rs, earth_el, sun_tan, dsn_tan =
        _precompute_azel(ldem, ldem_origin_row, ldem_origin_col, H, W,
                         sun_pos_km, earth_pos_km, observer_km;
                         s0 = s0, l0 = l0, pixel_size_km = pixel_size_km,
                         elev_scale_to_m = elev_scale_to_m)

    azel = Array{Float32, 3}(undef, H, W, 8)
    azel[:, :, 1] .= sun_rc
    azel[:, :, 2] .= sun_rs
    azel[:, :, 3] .= sun_el
    azel[:, :, 4] .= earth_rc
    azel[:, :, 5] .= earth_rs
    azel[:, :, 6] .= earth_el
    azel[:, :, 7] .= sun_tan
    azel[:, :, 8] .= dsn_tan

    d_max = ntuple(i -> DeviceArray(max_mipmaps[i]), N_MIPMAP_LEVELS)
    # Min mipmaps remain part of the public API but are not read by the
    # kernel, so they are not uploaded.
    d_azel = DeviceArray(azel)
    d_atan = DeviceArray(ATAN_LUT)
    d_sun_out     = DeviceArray(zeros(UInt8, H, W))
    d_dsn_out     = DeviceArray(zeros(UInt8, H, W))
    d_de_dbg      = DeviceArray(zeros(Float32, H, W))
    d_sun_rays_dbg = DeviceArray(zeros(Float32, H, W, 8))

    kernel = _gpu_live_pixel_kernel!(backend)
    _launch_chunked(H * W, workgroup_size; backend) do off, n, wg
    kernel(d_sun_out, d_dsn_out, d_de_dbg, d_sun_rays_dbg,
           d_max[1], d_max[2], d_max[3], d_max[4], d_max[5],
           d_azel, d_atan,
           _LiveKernelParams(
               ATAN_LUT_SCALE,
               Int32(ldem_H), Int32(ldem_W), Int32(H), Int32(W),
               Int32(ldem_origin_row), Int32(ldem_origin_col),
               observer_km,
               s0, l0,
               Float32(R_KM_F64),
               pixel_size_km, pixel_size_m,
               max_terrain_pix_scale, mipmap_base,
               elev_scale_to_m,
               SUN_HALF_ANGLE_DEG, MAX_TERRAIN_M_F32),
           off, Val(false);
           ndrange = n, workgroupsize = wg)
    end
    KernelAbstractions.synchronize(backend)

    return Array(d_sun_out), Array(d_dsn_out), Array(d_de_dbg), Array(d_sun_rays_dbg)
end

"""
    generate_live_shadow_frame_gpu(ldem, ldem_origin_row, ldem_origin_col, H, W,
                                   sun_pos, earth_pos, observer_height_m;
                                   max_mipmaps, min_mipmaps,
                                   backend, DeviceArray,
                                   workgroup_size=256)
        -> (sun_data::Matrix{UInt8}, dsn_data::Matrix{UInt8},
            de_debug::Matrix{Float32}, sun_rays_debug::Array{Float32,3})

Backend-agnostic GPU driver for a single polar-stereo source. Caller supplies
a `KernelAbstractions` backend and a device-array constructor. Byte-exact
across Metal / CUDA / ROCm / CPU.

Required kwargs:
  `backend`      — e.g. `Metal.MetalBackend()`, `CUDA.CUDABackend()`, `CPU()`
  `DeviceArray`  — e.g. `Metal.MtlArray`, `CUDA.CuArray`, `Array`

Optional:
  `workgroup_size`  — total threads per workgroup (default 256). If the GPU
                      cannot run this kernel at that size, it falls back
                      to the largest size it supports (with a warning).
"""
function generate_live_shadow_frame_gpu(ldem::Matrix{T},
                                         ldem_origin_row::Int, ldem_origin_col::Int,
                                         H::Int, W::Int,
                                         sun_pos_km::NTuple{3, Float64},
                                         earth_pos_km::NTuple{3, Float64},
                                         observer_height_m::Float64;
                                         max_mipmaps::NTuple{N_MIPMAP_LEVELS, Matrix{T}},
                                         min_mipmaps::NTuple{N_MIPMAP_LEVELS, Matrix{T}},
                                         backend,
                                         DeviceArray,
                                         workgroup_size::Int=256,
                                         s0::Float32 = LDEM_S0_F32,
                                         l0::Float32 = LDEM_L0_F32,
                                         pixel_size_km::Float32 = 0.02f0,
                                         pixel_size_m::Float32 = 20.0f0,
                                         max_terrain_pix_scale::Float32 = 0.075f0,
                                         mipmap_base::Float32 = 100.0f0,
                                         elev_scale_to_m::Float32 = 0.5f0) where {T<:Real}
    stack = TerrainStack(PolarStereoTerrain(
        ldem;
        window = (ldem_origin_row, ldem_origin_col, H, W),
        max_mipmaps = max_mipmaps,
        min_mipmaps = min_mipmaps,
        s0 = s0,
        l0 = l0,
        pixel_size_km = pixel_size_km,
        pixel_size_m = pixel_size_m,
        max_terrain_pix_scale = max_terrain_pix_scale,
        mipmap_base = mipmap_base,
        elev_scale_to_m = elev_scale_to_m))
    return render_terrain_stack_gpu(
        stack, sun_pos_km, earth_pos_km, observer_height_m;
        backend = backend,
        DeviceArray = DeviceArray,
        workgroup_size = workgroup_size)
end
