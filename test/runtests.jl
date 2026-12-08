using Test
using Hyperion
const Hyp = Hyperion
import SHA
using Dates

# ─── Test-data selection (no downloads from test suite) ───────────────────

const PROJECT_ROOT = dirname(@__DIR__)

# The bit-exact pins are computed against the legacy Shirley LDEM SHA.
# The file is found in data/inputs/ by SHA-256, under any name. Other LDEMs
# (WUSTL, Barker) do not match the pins. If no file matches, LDEM-dependent
# tests are skipped.
const LDEM_PATH = if Hyp._ldem_ok()
    Hyp._ldem_path()
else
    @warn "No file in $(Hyp._data_dir()) matches the Shirley LDEM SHA-256; " *
          "skipping LDEM-dependent tests." sha256=Hyp._LDEM_SHA
    ""
end
const HAS_LDEM = !isempty(LDEM_PATH) && isfile(LDEM_PATH)

include("test_backend.jl")

function sha256_bytes(v::AbstractArray)
    bytes2hex(SHA.sha256(collect(reinterpret(UInt8, vec(v)))))
end

# ─── Deterministic math (no data, no GPU needed) ──────────────────────────

@testset "Deterministic math" begin
    @testset "LUT SHA integrity" begin
        @test Hyp.verify_lut_integrity()
    end

    @testset "atan2_lut" begin
        @test Hyp.atan2_lut(0f0, 0f0) === 0f0
        @test Hyp.atan2_lut(0f0, 1f0) ≈ 0f0 atol=1f-5
        @test Hyp.atan2_lut(1f0, 0f0) ≈ Float32(π/2) atol=1f-4
        @test Hyp.atan2_lut(0f0, -1f0) ≈ Float32(π) atol=1f-4
        @test Hyp.atan2_lut(-1f0, 0f0) ≈ Float32(-π/2) atol=1f-4
        @test Hyp.atan2_lut(1f0, 1f0) ≈ Float32(π/4) atol=1f-4
    end

    @testset "cos_sin_lut" begin
        c, s = Hyp.cos_sin_lut(0f0)
        @test c ≈ 1f0 atol=1f-5
        @test s ≈ 0f0 atol=1f-5

        c, s = Hyp.cos_sin_lut(Hyp.PI_HALF_F32)
        @test c ≈ 0f0 atol=1f-4
        @test s ≈ 1f0 atol=1f-4

        c, s = Hyp.cos_sin_lut(Hyp.PI_F32)
        @test c ≈ -1f0 atol=1f-4
        @test s ≈ 0f0 atol=1f-4
    end
end

# ─── Chunked dispatch and workgroup fallback (no GPU needed) ──────────────

@testset "Chunked dispatch workgroup fallback" begin
    # Fake launch that rejects groups above 4 threads the way Metal.jl does
    # when a kernel's register use lowers its limit (e.g. on M1).
    calls = Tuple{Int32,Int,Any}[]
    launch(off, n, wg) = begin
        wg !== nothing && wg > 4 && throw(ArgumentError(
            "Number of threads in group ($wg) should not exceed 4"))
        push!(calls, (off, n, wg))
    end
    @test_logs (:warn, r"workgroup size 8") Hyp._launch_chunked(launch, 25, 8; chunk = 10)
    @test calls == [(Int32(0), 10, nothing), (Int32(10), 10, nothing), (Int32(20), 5, nothing)]

    empty!(calls)
    Hyp._launch_chunked(launch, 25, 4; chunk = 10)
    @test calls == [(Int32(0), 10, 4), (Int32(10), 10, 4), (Int32(20), 5, 4)]

    # Unrelated launch errors are not swallowed.
    @test_throws ErrorException Hyp._launch_chunked((o, n, w) -> error("boom"), 5, 4)

    # Without a GPU backend the whole range is one launch.
    empty!(calls)
    Hyp._launch_chunked(launch, 25, 4)
    @test calls == [(Int32(0), 25, 4)]

    # Time-based sizing: shrink in one step, grow at most 2x, stay in bounds.
    @test Hyp._next_chunk_size(32768, 80_000_000, 40e6, 32768; lo = 1024) == 16384  # 2x too slow
    @test Hyp._next_chunk_size(8192, 1_000_000, 40e6, 8192; lo = 1024) == 16384     # capped at 2x
    @test Hyp._next_chunk_size(8192, 10^12, 40e6, 8192; lo = 1024) == 1024          # floor
    @test Hyp._next_chunk_size(65536, 1, 40e6, 65536; lo = 1024) == Hyp.GPU_CHUNK_MAX
    @test Hyp._next_chunk_size(8192, 10^12, 40e6, 8192) == Hyp.GPU_CHUNK_MIN

    # Metal.jl binds each kernel argument to its own buffer slot, plus one
    # for its own state, and M1/M2 GPUs allow 31. `nargs - 1` counts the
    # launch context and the empty `Val` argument; the Val takes no slot,
    # and Metal's state argument takes one, so the two cancel. An M4 accepts
    # more, so this check stands in for the M1 failure on any machine.
    for f in (Hyp.gpu__gpu_live_pixel_kernel!, Hyp.gpu__gpu_site_polar_stack_kernel!)
        @test first(methods(f)).nargs - 1 <= 31
    end

    # On a real GPU, a size above every device's limit must fall back and
    # still give identical bytes (2 chunks, the second partial).
    if TEST_BACKEND_NAME in ("metal", "cuda")
        data = fill(Int16(12000), 128, 512); data[:, 200:210] .= 14000
        maxmm, minmm = Hyp.build_ldem_mipmaps_minmax(data)
        source = Hyp.PolarStereoTerrain(data; window = (0, 0, 128, 300),
            max_mipmaps = maxmm, min_mipmaps = minmm,
            s0 = -3200f0, l0 = 6200f0, elev_scale_to_m = 0.5f0)
        sun = (3.479334001627721e7, 1.431908921341526e8, -2.2270483380578533e6)
        render(wg) = Base.invokelatest(Hyp.render_terrain_stack_gpu,
            Hyp.TerrainStack(source), sun, sun, 0.0;
            backend = TEST_BACKEND, DeviceArray = TEST_DEVICE_ARRAY, workgroup_size = wg)
        @test render(4096)[1:2] == render(256)[1:2]
    end
end

# ─── Projection + query-setup (CPU-side helpers) ──────────────────────────

@testset "Float32 stereographic projection" begin
    # Identity check: round-trip through projection at a typical Nobile pixel
    cx, cy = 19000f0, 9300f0
    elev_m = 500f0
    x, y, z = Hyp._stereo_to_moonme_f32(cx, cy, elev_m)
    # Should lie on sphere of radius R + elev/1000 km
    R_total = Hyp.R_KM_F32 + elev_m * 0.001f0
    r = sqrt(x*x + y*y + z*z)
    @test abs(r - R_total) < 0.001f0

    # Query setup orthonormality: M should be a rotation matrix.
    (_qx, _qy, _qz, M11, M12, M13, M21, M22, M23, M31, M32, M33, _, _, _) =
        Hyp._live_query_setup_f32(cx, cy, elev_m)
    # Row norms ≈ 1
    @test abs(M11*M11 + M12*M12 + M13*M13 - 1f0) < 1f-4
    @test abs(M21*M21 + M22*M22 + M23*M23 - 1f0) < 1f-4
    @test abs(M31*M31 + M32*M32 + M33*M33 - 1f0) < 1f-4
    # Rows pairwise orthogonal
    @test abs(M11*M21 + M12*M22 + M13*M23) < 1f-4
    @test abs(M11*M31 + M12*M32 + M13*M33) < 1f-4
    @test abs(M21*M31 + M22*M32 + M23*M33) < 1f-4
end

# ─── Mipmap pyramid ───────────────────────────────────────────────────────

if HAS_LDEM
    @testset "Mipmap pyramid" begin
        ldem = Hyp.load_ldem(LDEM_PATH)
        max_mm, min_mm = Hyp.build_ldem_mipmaps_minmax(ldem.data)
        @test length(max_mm) == Hyp.N_MIPMAP_LEVELS
        @test length(min_mm) == Hyp.N_MIPMAP_LEVELS
        # Each level halves size
        for lvl in 2:Hyp.N_MIPMAP_LEVELS
            prev = max_mm[lvl - 1]; cur = max_mm[lvl]
            @test size(cur, 1) == size(prev, 1) ÷ 2
            @test size(cur, 2) == size(prev, 2) ÷ 2
        end
        # Max-pool values never decrease going up the pyramid (any cell's
        # max bounds the max of its children).
        @test maximum(max_mm[1]) == maximum(max_mm[end])
    end
else
    @warn "LDEM not available — skipping mipmap + projection tests that need it"
end

# ─── Cross-platform bit-exactness regression ──────────────────────────────
# The canonical verification that the full live-shadow pipeline produces
# byte-identical output across Apple CPU / Metal / NVIDIA CUDA. See the
# included file for the 20-timestamp SHA table + PNG fixture details.

if HAS_LDEM
    include("bitexact.jl")
else
    @warn "Bit-exact inputs not available — skipping cross-platform bit-exactness test"
end

# ─── Terrain-stack site/farfield path ────────────────────────────────────
include("terrain_stack.jl")
include("png_output.jl")
include("light_curve.jl")
include("mapset_workers.jl")
include("psr.jl")
include("psr_filter.jl")

# ─── Tier 0 correctness regression (default; skip via HYP_SKIP_CORRECTNESS=1)
# Requires a GPU backend (Metal or CUDA) in the active environment;
# CPU is far too slow (~85 min for 25 renders). When invoked via
# `Pkg.test()`, the test sub-environment doesn't include Metal/CUDA
# unless they're declared in Project.toml's [targets] section, so
# the test backend loader also checks the user's default Julia environment.
# This file runs as part of `Pkg.test()`; skip it with
# HYP_SKIP_CORRECTNESS=1, or select the backend with HYP_BACKEND.
if get(ENV, "HYP_SKIP_CORRECTNESS", "0") == "1"
    @info "Tier 0 correctness test skipped (HYP_SKIP_CORRECTNESS=1)"
else
    include("correctness.jl")
end
