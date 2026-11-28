# Frame capture, replay and performance tools

A frame capture records a few frames of a running game: every committed guest memory range, then
each GPU call of the captured frames with the memory the CPU changed before it. A replay runs
those frames again without the game, as often as needed. That makes a GPU change measurable in
seconds on a fixed workload, and checkable against the picture the game itself showed.

The format and the replay follow AnyPS5's frame capture (simnJS/AnyPS5, GPL-2.0), re-implemented
for Kyty's kernel and GPU front end (`src/graphics/frameCapture.cpp`).

## Capture

Run the game with `KYTY_FRAME_CAPTURE=<dir>`.

| Variable | Default | Meaning |
| --- | --- | --- |
| `KYTY_FRAME_CAPTURE` | | Folder to write the capture to. |
| `KYTY_FRAME_CAPTURE_AT_FLIP` | 1 | Flips to let pass before the capture starts. |
| `KYTY_FRAME_CAPTURE_AFTER_SECONDS` | 0 | Seconds to wait before the capture starts. |
| `KYTY_FRAME_CAPTURE_FRAMES` | 3 | Flips to record. |
| `KYTY_FRAME_CAPTURE_REFERENCE` | 1 | `0` skips the reference image. |
| `KYTY_FRAME_CAPTURE_SOFT_DIRTY` | 1 | Linux: find changed pages with soft-dirty bits instead of hashing every page. |
| `KYTY_FRAME_CAPTURE_FLUSH`, `KYTY_FRAME_CAPTURE_BOUNDARY_CALLS` | | See `frameCapture.cpp`. |

The folder gets `ranges.bin`, `snapshot.bin`, `calls.bin`, `header.json`, a copy of
`param.json`, and `reference.png` / `reference.rgba`: the display image the game showed when the
capture ended.

## Golden data for another backend (PSVI)

`KYTY_PSVI_GOLD=1` with a capture adds, inside the capture folder: the full GPU buffer
write-back before the snapshot (`KYTY_FRAME_CAPTURE_FLUSH` defaults to 2: every cached buffer is
compared with guest memory, so stores through device addresses are in the snapshot; `flushed.txt`),
`gpu-state/` (every host image with GPU-produced contents at the capture start: the cache's key,
the Vulkan format and raw texels of all mips/layers), and `golden/` (the render targets at every
pass boundary of the captured frames and the display buffer at every flip, indexed by the op
ordinals of the oracle dump `KYTY_PSVI_ORACLE`, which is limited to the captured frames).
`KYTY_PSVI_GOLD_PASSES=all|every:N|3,5,10-20` and `KYTY_PSVI_GOLD_MAX_MB` (default 12000) bound
the size; `KYTY_PSVI_GOLD_STATE=all|0` widens or skips `gpu-state/`. In a replay the switch writes
`<replay-out>/gold`. `tools/replay/gold_dump.py DIR summary|passes|state|export|verify` reads it
(standard library only). Format: workers/PSVIGOLD/NOTES.md.

## Replay

```
kyty_emulator --replay <capture> [--replay-out <dir>] [--replay-repeat <n>]
```

The replay writes `replay.json`, `frame.png` / `frame.rgba` and, when the capture has a reference
image, `diff.png` (differing pixels in red) to `--replay-out` (default: the capture folder).

`replay.json` has, among others:

- `passes[]`: each pass with its flip times and `frames` (median, mean, p95, min, max, stdev of
  the flip-to-flip intervals).
- `steady`: the same statistics over passes 2..n, so shader compilation and first uploads in
  pass 1 are left out. Use `--replay-repeat 4` or more when comparing builds. With one pass,
  `steady` uses that pass.
- `memory_ms` (per pass and in `steady`): the time the replay spent writing the guest memory the
  game changed between GPU calls, one synchronous step per record. It is replay overhead the game
  did not have, and it is inside the frame times. On a 3-frame GTA VI loading-screen capture, 16
  records per pass took about 58 ms of a 322 ms pass. A change that speeds up GPU work shows up in
  the frame times, diluted by this part; compare it with `memory_ms`.
  The GPU command thread CPU time is measured in 15.6 ms steps on Windows.
- `image`: the replay's frame against the game's reference (`identical` share of pixels,
  `max_diff`, `mean_diff`, `psnr_db`, which is `null` when the images are identical).

`KYTY_REPLAY_DEBUG`, `KYTY_REPLAY_WATCH=<addr>`, `KYTY_REPLAY_MEM_LOG`, `KYTY_REPLAY_WAIT_MS` and
`KYTY_REPLAY_SHMEM_GUARD_MB` help when a replay goes wrong; see `frameCapture.cpp`.

## CPU-only replay

`KYTY_REPLAY_CPU_ONLY=1 kyty_emulator --replay <capture> --replay-repeat <n>` replays the capture
through the whole GPU command thread (PM4, register state, resource walks, cache lookups,
descriptors, barriers, command recording) without running anything on the GPU: queue submissions
keep their semaphores and fences but carry no command buffers, nothing is presented and the window
is never shown. It measures the command thread's CPU work on fixed frames and cannot hang the GPU.

- GPU results do not exist: readbacks leave guest memory as the capture recorded it, occlusion
  queries read zero, and a queue that polls bytes only GPU work would write is let go when the
  command thread stalls (the recorded run had passed that packet). A watchdog lifts all packet
  limits if nothing moves for 2 s and logs it.
- Per pass and per frame (flip to flip), out.txt has `[cpu-replay]` lines and replay.json a `cpu`
  object: command-thread CPU time, the same without the replay's own memory writes (`work`),
  user-mode instructions (Linux perf counters), draws and dispatches, cache and pipeline counters,
  and exclusive time per phase (`KYTY_CPU_PHASES=0` turns the phase timers off). `cpu_steady` has
  median, stdev and coefficient of variation over passes 2..n.
- `KYTY_REPLAY_ARMS="a=1|a=0"` (with `KYTY_TOGGLE_FILE`) compares runtime-toggle sets in one
  replay: one warm-up pass per arm, then ABBA; `cpu_arms` holds each arm against A with a 95%
  interval.
- `KYTY_REPLAY_RESTORE_DIRTY=1` (Linux) also restores, between passes, the chunks the pass wrote
  outside the recorded memory, found by soft-dirty bits.

## Shaders of a capture

```
kyty_emulator --replay <capture> --replay-shaders <dir>
```

writes every guest shader of the capture as `<stage>-<hash>.bin` (`cs`, `ps`, `gs`, ...; once per
hash) and a `shaders.jsonl` line per shader (address, type, stage, size, hash), then exits without
replaying. These are all the shaders the game had created by the end of the capture (a GTA VI
capture lists about 19,000), not only the few the captured frames draw with: the
`KYTY_TRACE_SHADERS` log of a replay names those. The hash
is the one Kyty uses everywhere else (shader store, `KYTY_TRACE_SHADERS`, pipeline names), so a
dumped file can be looked up in a trace or in pipeline statistics, and fed to
`tools/shader` or the recompiler on its own.

## Pipeline statistics from the driver

`KYTY_PIPELINE_STATS=1` (or `=<file.csv>`) asks the Vulkan driver, through
`VK_KHR_pipeline_executable_properties`, for its statistics of every pipeline Kyty creates:
registers, spills, instruction counts, whatever the driver reports. They are written to
`kyty_pipeline_stats.csv` (`pipeline,executable,stages,subgroup_size,statistic,value`). The
pipeline name holds the guest shader hashes (`VS_<hash> PS_<hash>`).

AMD, NVIDIA, Intel and Mesa drivers report them, each with their own names. When the device does
not, the log says so and nothing else changes. Pipeline binaries are turned off while statistics
are recorded, because a pipeline loaded from a stored binary has no compile statistics.

Rank them with

```
python3 tools/replay/pipeline_stats.py kyty_pipeline_stats.csv [--trace kyty.log] [--sort spills]
```

With `--trace` (the log of a replay run with `KYTY_TRACE_SHADERS=1 --printf-direction Console`;
without the second option the TRACE lines do not reach the log) pipelines are weighted by how many
draws and dispatches used them, so the list starts with the shaders where a fix pays off most.

Drivers name their statistics differently, and the columns are headed with the driver's own
names. NVIDIA reports `Register Count`, `Local Memory Size` (where spilled registers go, in bytes),
`Stack Size` and `Binary Size` (bytes, not an instruction count); AMD and Mesa report VGPRs,
spills and instruction counts directly. A statistic with the same huge value for every pipeline
is left out: an RTX 2080 Super driver gave `Local Memory Size` 2^36 for all of them, so on that
driver there is no spill column.

## Comparing two builds or settings

```
python3 tools/replay/replay_ab.py run --capture <capture> --a old/kyty_emulator --b new/kyty_emulator
python3 tools/replay/replay_ab.py run --capture <capture> --a kyty_emulator --b kyty_emulator --b-env KYTY_X=1
python3 tools/replay/replay_ab.py compare <dir-a> <dir-b>
```

`run` replays the capture with A and B in turns (ABAB, then BABA), each run with
`--replay-repeat`, and reports the median steady frame time of each side, the difference with a
95% bootstrap interval and a rank-sum test, and a verdict. A verdict needs at least 5 runs of
each side (the default `--rounds 5`), since runs of the same build alone differ by a few percent.
A build that is faster but changes the picture is flagged.
`--json` writes the summary for a PR.

Wall times follow GPU clocks and whatever else the machine runs. Close other programs, and when
the difference is small, lock the GPU clocks if the driver allows it.

## Smoke test without a game

```
python3 tools/replay/make_test_capture.py out/capture
kyty_emulator --replay out/capture --replay-repeat 3
```

writes a tiny synthetic capture (one solid-colour display buffer and its reference), so the
replay should report 100% identical pixels. `--shader` adds one shader for `--replay-shaders`.
Needs the `zstd` command line tool or the `zstandard` Python module.
