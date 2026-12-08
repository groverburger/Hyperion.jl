# Fast GPU check for a new or slower Mac (e.g. M1/M2), before running the
# full suite. It stops at the first failure and takes a few minutes, most of
# it spent loading and compiling.
#
#     julia --project test/quick_gpu_check.jl
#
# Checks, cheapest first:
#   1. Each kernel needs at most 31 Metal buffer slots (M1/M2 limit).
#   2. Small synthetic renders compile and run on the GPU and match the CPU:
#      live kernel, stacked (site + farfield) kernel, PSR sparse path.
#   3. A workgroup size above every GPU's limit falls back and matches.
#   4. Two real Shirley frames match their bit-exact pins: 2027-01-05 (failed
#      with the macOS GPU watchdog on an M1) and 2027-07-16T08 (the slowest
#      frame). Needs the Shirley LDEM in data/inputs/; skipped otherwise.
#
# It prints the slowest GPU chunk of each real frame; please report it even if
# every check passes. Chunks aim for 40 ms (HYP_GPU_CHUNK_MS) but never go
# below 8192 pixels (HYP_GPU_CHUNK_MIN), so expect a few hundred ms on an M1.
# HYP_DEBUG_CHUNKS=1 prints every chunk's size and time to stderr.

using Test, Dates, Printf
using Hyperion
const Hyp = Hyperion
import SHA
using KernelAbstractions: CPU

include(joinpath(@__DIR__, "test_backend.jl"))
TEST_BACKEND_NAME in ("metal", "cuda") ||
    error("No GPU backend loaded (got \"$TEST_BACKEND_NAME\"). Install Metal.jl in this " *
          "or the default Julia environment, or set HYP_BACKEND=metal.")
const GPU, GPU_ARR = TEST_BACKEND, TEST_DEVICE_ARRAY
step(msg) = (println(">> ", msg); flush(stdout))

if TEST_BACKEND_NAME == "metal"
    dev = Base.invokelatest(() -> getfield(Main, :Metal).device())
    step("GPU: " * Base.invokelatest(() -> String(dev.name)))
end
step("Chunk target: $(Hyp._gpu_chunk_target_ms()) ms, min $(Hyp._gpu_chunk_min()) pixels")

sha(v) = bytes2hex(SHA.sha256(collect(reinterpret(UInt8, vec(v)))))
const SUN = (3.479334001627721e7, 1.431908921341526e8, -2.2270483380578533e6)

@testset failfast=true "Quick GPU check ($TEST_BACKEND_NAME)" begin
    @testset "Metal buffer slots ≤ 31" begin
        step("Metal buffer slots")
        for f in (Hyp.gpu__gpu_live_pixel_kernel!, Hyp.gpu__gpu_site_polar_stack_kernel!)
            @test first(methods(f)).nargs - 1 <= 31
        end
    end

    @testset "Live kernel, synthetic, GPU == CPU" begin
        step("Live kernel")
        data = fill(Int16(12000), 128, 512); data[:, 200:210] .= 14000
        maxmm, minmm = Hyp.build_ldem_mipmaps_minmax(data)
        src = Hyp.PolarStereoTerrain(data; window = (0, 0, 128, 300),
            max_mipmaps = maxmm, min_mipmaps = minmm,
            s0 = -3200f0, l0 = 6200f0, elev_scale_to_m = 0.5f0)
        render(b, A, wg) = Base.invokelatest(Hyp.render_terrain_stack_gpu,
            Hyp.TerrainStack(src), SUN, SUN, 0.0; backend = b, DeviceArray = A, workgroup_size = wg)
        gpu = render(GPU, GPU_ARR, 256); step("  GPU done")
        @test gpu[1:2] == render(CPU(), Array, 64)[1:2]
        @test render(GPU, GPU_ARR, 4096)[1:2] == gpu[1:2]   # workgroup fallback
    end

    @testset "Stacked kernel (site + farfield), synthetic, GPU == CPU" begin
        step("Stacked kernel (site")
        data = zeros(Float32, 64, 64); data[:, 42:44] .= 50
        maxmm, minmm = Hyp.build_ldem_mipmaps_minmax(data)
        outer = Hyp.PolarStereoTerrain(data; max_mipmaps = maxmm, min_mipmaps = minmm,
            s0 = 31.5f0, l0 = 31.5f0, elev_scale_to_m = 1f0)
        site = Hyp.SiteDEM{Float32}(zeros(Float32, 16, 16), 16, 16, 7.5, 7.5, 1.0, -pi/2, 0.0, 1f0)
        stack = Hyp.TerrainStack(Hyp.SiteTerrain(site), outer)
        sun = (0.0, 10000.0, -Float64(Hyp.R_KM_F32) - 10000 * sind(1.0))
        render(b, A) = Base.invokelatest(Hyp.render_terrain_stack_gpu,
            stack, sun, sun, 0.0; backend = b, DeviceArray = A, workgroup_size = 64)
        @test render(GPU, GPU_ARR)[1:2] == render(CPU(), Array)[1:2]
    end

    @testset "PSR sparse path, synthetic, GPU == CPU" begin
        step("PSR sparse path")
        data = fill(Int16(12000), 128, 1024); data[:, 500:510] .= 14000
        maxmm, minmm = Hyp.build_ldem_mipmaps_minmax(data)
        src = Hyp.PolarStereoTerrain(data; window = (0, 0, 128, 1024),
            max_mipmaps = maxmm, min_mipmaps = minmm,
            s0 = -3200f0, l0 = 6200f0, elev_scale_to_m = 0.5f0)
        ids = Int32[1, 1000, 10000, 100000, 120000]
        eval_on(b, A) = Base.invokelatest(Hyp._psr_evaluate!,
            Base.invokelatest(Hyp._prepare_psr_renderer, Hyp.TerrainStack(src);
                backend = b, DeviceArray = A, capacity = 16), ids, SUN)
        @test eval_on(GPU, GPU_ARR) == eval_on(CPU(), Array)
    end

    if Hyp._ldem_ok()
        @testset "Real frames match bit-exact pins" begin
        step("Real frames match")
            # The pins live in bitexact.jl; read only that table from it.
            src = read(joinpath(@__DIR__, "bitexact.jl"), String)
            ex, _ = Meta.parse(src, first(findfirst("const KNOWN_GOOD", src)))
            known_good = Core.eval(Module(), ex)
            Hyp.init_spice(joinpath(dirname(@__DIR__), "kernels"))
            ldem = Hyp.load_ldem(Hyp._ldem_path())
            mx, mn = Hyp.build_ldem_mipmaps_minmax(ldem.data)
            for tag in ("2027-01-05T00-00-00", "2027-07-16T08-00-00")
                et = Hyp.datetime_to_et(DateTime(tag, dateformat"yyyy-mm-ddTHH-MM-SS"))
                s = Tuple(Hyp.get_body_position(Hyp.NAIF_SUN, et))
                e = Tuple(Hyp.get_body_position(Hyp.NAIF_EARTH, et))
                Hyp._reset_gpu_chunk_stats!()
                t = @elapsed sun, dsn, _, _ = Base.invokelatest(Hyp.generate_live_shadow_frame_gpu,
                    ldem.data, 8960, 18432, 512, 896, s, e, 0.0;
                    max_mipmaps = mx, min_mipmaps = mn, backend = GPU, DeviceArray = GPU_ARR)
                st = Hyp._GPU_CHUNK_STATS[]
                @printf("  %s: %.2f s, %d chunks, slowest chunk %.0f ms\n", tag, t, st.chunks, st.max_ms)
                @test sha(sun) == known_good[tag].sun
                @test sha(dsn) == known_good[tag].dsn
            end
        end
    else
        @warn "Shirley LDEM not found in data/inputs/; skipping the real-frame checks"
    end
end
println("Quick GPU check passed.")
