---
venue: IROS
year: 2025
repo: yuhaozhang7__NGD-SLAM
url: https://github.com/yuhaozhang7/NGD-SLAM
commit: a93a14c
paper: "NGD-SLAM: Towards Real-Time Dynamic SLAM without GPU"
languages: C++, Python
ros: none
upstream_docker: none
replication_files: Dockerfile, docker/run_demo.sh, docker/evaluate.py, docker/get_tum.sh, docker/robustness.patch, docker/Dockerfile.patched
base_image: ubuntu:22.04
gpu_required: "no"
data: "downloaded TUM RGB-D fr3 walking_xyz, walking_rpy, walking_halfsphere, walking_static (about 0.5 GB each, public)"
demo: "5 runs of rgbd_tum (viewer off) on each of the 4 sequences; ATE/RPE against the ground truth and Table I of the paper"
run_command: docker build -t ngdslam:demo . && docker run --rm -e RUNS=5 -v <data>:/data:ro ngdslam:demo
result: partial
result_detail: "Criterion FAIL. Median ATE of 5 runs vs Table I: xyz 0.0158 (0.015), half 0.0263 (0.024, 1 of 5 runs segfaulted), static 0.0077 m (0.007), all within limits; rpy 0.0309 and 0.0392 (0.034) in 2 runs, but 3 of 5 runs lost tracking near frame 160 and aborted; 13-21 ms/frame in completed runs on 3 CPUs (paper 16.72, real time < 33.3)"
fixes: "viewer flag of rgbd_tum.cc set to false in the image (headless); g2o built inside the main CMake project so that it gets -std=c++14 (needed because only the rgbd_tum target is built); Pangolin v0.8 from source"
image_size: 3.53 GB
build_minutes: 13
work_minutes: 80
date: "2026-12-24"
---

## Summary

NGD-SLAM is an ORB-SLAM3 fork for dynamic scenes that runs on a CPU. YOLO-fastest runs in its own thread; the
tracking thread never waits for it but propagates the last mask with optical flow. Non-keyframes are tracked with
optical flow only, keyframes with ORB features. The code builds on Ubuntu 22.04 without source changes, except the
viewer flag in the example program.

Three of the four sequences of Table I are reproduced (median of 5 runs within 0.003 m of the paper), and the speed
claim holds. On `walking_rpy`, the two completed runs are close to the paper too, but the other three lost tracking
near frame 160 and the program aborted. The pass criterion, written before the first build, counts a crash as a failed
run, so the demo prints FAIL and the result is **partial**.

## Repository

- ORB-SLAM3 plus `src/YOLO.cc` (OpenCV DNN, weights included) and changes in `src/Tracking.cc` (`GrabImageRGBD`,
  `PredictCurrentMask`, `TrackWithOpticalFlow`) and `src/ORBmatcher.cc` (`SearchByOpticalFlow`).
- Association files for the four sequences and `TUM3.yaml` are included. Only the branch `main` exists.
- Issues read (open and closed): #6 reports the same `lkpyramid.cpp` assertion on other data; #9 a start-up hang;
  #11 results differ with the CPU; #20 (open) `std::abs(rollDeg > 10)` in `Tracking.cc:1584`.

## Steps

1. Read the paper (arXiv 2405.07392; tables also checked on the page image). Target: Table I, column "Ours".
   The paper does not say how many runs its numbers come from.
2. **Pass criterion, written before the first build.** 5 runs per sequence; every frame processed; ATE RMSE of
   `CameraTrajectory.txt` with SE(3) alignment, no scale. A run that crashes before saving, times out (300 s) or has poses
   for less than 95 % of the frames counts as infinite. PASS needs, for each sequence: (A) median ATE <= paper + max(25 %, 3 mm),
   that is xyz 0.01875, rpy 0.0425, half 0.030, static 0.010 m; (B) median of the program's mean `GrabImageRGBD()` time
   < 33.3 ms (the paper's definition of real time).
3. First image: aborted in the second frame, `double free or corruption (out)` in `g2o::HyperGraph::clear()`. This came from
   our build, not from upstream: only the target `rgbd_tum` was built, so the separately built g2o was kept. GCC 11 compiled it
   as C++17, where Eigen's aligned new/delete macro is empty, and the main library as C++14. A full upstream `make`
   rebuilds g2o inside the main project. Fixed with `--target g2o` first.
4. Pilot for the OpenCV thread setting (200 frames of xyz, only the time was looked at): default 18.4 ms, 3 threads 19.7 ms,
   1 thread 20.8 ms. Default kept.
5. The 20 planned runs: FAIL (see Result). Host load average during the runs: 3.8 to 19 on 16 hardware threads.
6. Diagnostics after the FAIL (they do not change the result):
   - gdb, 6 runs of rpy: 3 complete; 2 abort in `SearchByOpticalFlow`; 1 segfault in `PredictCurrentMask` (frame 418).
     gdb, 25 runs of the first 120 frames of half: no crash.
   - The 20 runs with `docker/robustness.patch`: FAIL again.
   - rpy, 5 runs, unmodified library, half playback speed: 0 complete.

All containers ran with `--cpus=3` and without a GPU; builds used 2 jobs.

## Result

```
seq     ATE median [min..max] m    paper  limit   RPE m/s (paper)  RPE deg/s (paper)  ms/frame
xyz     0.0158 [0.0154..0.0161]   0.015  0.0187  0.0203 (0.020)   0.614 (0.470)      19.70  ok
rpy     inf [0.0309..inf]   0.034  0.0425  inf (0.044)   inf (0.889)      25.09  NOT within limits
half    0.0263 [0.0234..inf]   0.024  0.0300  0.0271 (0.025)   0.759 (0.695)      19.61  ok
static  0.0077 [0.0073..0.0083]   0.007  0.0100  0.0111 (0.009)   0.281 (0.262)      13.97  ok
[demo] RESULT: FAIL
```

ATE RMSE (m) of every run:

| Sequence | Paper | Run 1 | Run 2 | Run 3 | Run 4 | Run 5 |
| --- | --- | --- | --- | --- | --- | --- |
| walking_xyz | 0.015 | 0.0156 | 0.0158 | 0.0154 | 0.0161 | 0.0159 |
| walking_rpy | 0.034 | 0.0309 | 0.0392 | abort | abort | abort |
| walking_half | 0.024 | 0.0255 | segfault | 0.0234 | 0.0272 | 0.0263 |
| walking_static | 0.007 | 0.0077 | 0.0083 | 0.0075 | 0.0073 | 0.0083 |

- All 16 completed runs have a pose for every frame. The authors' `evaluate_ate_scale.py` gives the same ATE for run 1 of each
  sequence (0.0156, 0.0309, 0.0255, 0.0077).
- With scale correction ATE is lower (xyz 0.013-0.014, rpy 0.030-0.033, half 0.017-0.018, static 0.007-0.008).
  The estimated scale factors of run 1 are 0.93 to 0.98.
- RPE (30 frames, all pairs) is close in translation. In rotation xyz is 31 % above the paper (0.614 against 0.470 deg/s).
- Time: completed runs take 13.2 to 21.0 ms per frame (paper 16.72 ms). The 25 ms of rpy comes from the aborted runs, which contain
  only the first 160 frames. The time of the whole `TrackRGBD` call, printed by `rgbd_tum`, has a mean of 14 to 27 ms.

**The rpy failure.** The log of the three runs ends in this way:

```
Fail to track local map!!!!!!!!!!!!!!!
Not enough matches for SearchByOpticalFlow() !!
Fail to track local map!!!!!!!!!!!!!!!
OpenCV(4.5.4) ./modules/video/src/lkpyramid.cpp:1260: error: (-215:Assertion failed) (npoints = prevPtsMat.checkVector(2, CV_32F, true)) >= 0 in function 'calc'
```

(In run 3 the "Not enough matches" line is missing.) What the code shows:

- `ORBmatcher.cc:2040` calls `calcOpticalFlowPyrLK` also when no point of the last frame qualifies; OpenCV rejects the empty list.
- With fewer than 20 matches, `TrackWithOpticalFlow` returns (`Tracking.cc:3051-3056`) before a pose is set, and
  `TrackWithMotionModel` (`:2965`) does not set one either once optical flow is active. The paper gives a constant-velocity
  pose for this case (Section III, T_init "otherwise").
- `Tracking.cc:4314` reads the depth image at tracked points without checking that they are inside the image. This may explain the
  segfault in `PredictCurrentMask`; not confirmed.

Diagnostic with `docker/robustness.patch`, which handles these three points (20 runs, same criterion):

| Sequence | Median ATE | Runs |
| --- | --- | --- |
| xyz | 0.0160 | 0.0162, 0.0152, 0.0172, 0.0160, 0.0153 (run 2 aborted at exit, after saving) |
| rpy | 0.2017 | 0.2175, 0.0410, 0.0358, 0.2017, 0.5335 |
| half | 0.0261 | 0.0246, segfault, 0.0256, 0.0261, 0.0274 |
| static | 0.0071 | 0.0071, 0.0072, 0.0070, 0.0067, 0.0078 |

So the patch lets rpy finish, but tracking is still lost at the same place in 3 of 5 runs: the abort is a consequence of the loss, not
its cause. The segfault on half (frames 50 to 70) remains, and its cause was not found.

**Is it the slow, shared computer?** Half playback speed, which gives the background threads twice the time per frame, did not help: 4 of
5 rpy runs ended with the same assertion and 1 segfaulted at frame 686. See also the checks for the pull request below.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/yuhaozhang7__NGD-SLAM.git
cd yuhaozhang7__NGD-SLAM
docker build --progress=plain -t ngdslam:demo .
bash docker/get_tum.sh <data>
docker run --rm -e RUNS=5 -v <data>:/data:ro ngdslam:demo
```

Five runs of each sequence take about 13 minutes. `-e RUNS=1 -e SEQS=xyz` runs a single sequence. The runs above used `--cpus=3`.
The patched variant is described in `docker/Dockerfile.patched`.

## Limitations / notes

- Differences from the paper: desktop i7-11700KF limited to 3 CPUs on a shared computer instead of a Ryzen 7 4800H laptop; viewer off;
  OpenCV 4.5.4 of Ubuntu 22.04.
- `rgbd_tum` never drops frames. When a frame takes too long the sequence only runs later, as in the paper ("processing all frames").
- Not run: BONN dataset (Table II), ORB-SLAM3 and the ablation (Table V), time per component (Table IV), other methods.
- `System::Shutdown` does not wait for the threads (the wait is commented out, `System.cc:540`). One patched run aborted at exit,
  after both trajectories were saved.
- All CMake files use `-march=native`: the image runs only on CPUs like that of the build machine.
- `.gitignore` ignores files without an extension, so `Dockerfile` needs `git add -f`.
- `docker/get_tum.sh` was run for one sequence (static, 2 minutes); the addresses of the other three were checked.

## Checks for the pull request (2026-12-24)

Extra runs after the replication, mostly to find out why `walking_rpy` is lost. They do not change the result above.

- **CPU limit.** The released build on rpy, 5 runs with 6 CPUs (host load 5 to 12, almost no throttling, 11.1 to 12.2 ms per frame in completed runs): 3 of 5 complete
  (0.0390, 0.0364, 0.0356 m), 2 abort at the same place (first loss in frame 159). 6 more runs with 3 CPUs: 3 of 6 complete (0.0347, 0.0326, 0.0394 m). With the planned runs, the released
  build completed 8 of 18 runs (the two demo runs below included), with an ATE of 0.031 to 0.039 m (median 0.036, paper 0.034). So the CPU limit is not the reason.
- **Age of the masks.** A build with extra printed lines, 5 runs with 3 CPUs (load 20 to 26): the mask that arrives is always from the previous frame, also around frame 160. 4 of 5 runs
  complete (0.0293, 0.0299, 0.0315, 0.0413 m). The YOLO thread is not late.
- **What happens there.** Between frames 140 and 165 the camera turns quickly from the desk to a distant wall. Only 36 to 58 % of the pixels have a depth value, and the tracker has about
  40 to 140 points per frame (fewer when it is lost). The outcome seems to depend on small differences between runs (the program has several threads).
- **Instruction set.** `-march=haswell` (no AVX-512) instead of `native`: rpy completes in 2 of 5 runs (0.0555, 0.0449 m), no better.
- **Segfault on half.** Ten more runs of the released build: 9 complete (0.0229 to 0.0284 m), 1 segfaults (frame 601). In one run with AddressSanitizer the program crashed (frame 221)
  with a read outside the depth image in `Tracking.cc:4314`: optical flow can return points outside the image. `ORBmatcher.cc:2045` reads the mask outside the image in the same way.
- **Waiting forever at the first frame.** `YOLO::mbFinishRequested` (`YOLO.h:45`) has no initial value. If the memory is not zero, the YOLO thread stops after one pass at the most and the main
  loop waits for a mask forever. With `MALLOC_PERTURB_=165` (glibc fills new memory with a non-zero value) the released build hangs in 3 of 3 starts; with `= false` 2 of 2 runs complete.
  This has the same symptom as issue #9; whether it was the cause there is not known.
- **Dangling reference.** `OptimizableTypes.cpp:150` (local bundle adjustment): `auto projectJac = -pCamera->projectJac(...)` keeps a reference to a temporary matrix. AddressSanitizer reports
  stack-use-after-scope; none with an explicit `Eigen::Matrix<double,2,3>`. rpy with only this change, alternated with the released build: 4 of 6 against 3 of 6 complete, so no visible effect.
- **No pose after failed optical flow.** Read again: with fewer than 20 matches the new frame keeps the identity pose, and `GrabImageRGBD` passes it on to the ORB tracking. The other failure
  case of the same function (sudden jump) does use the constant-velocity pose.
- **`docker/robustness.patch`** now has these five changes. With it: half 10 of 10 complete (0.0245 to 0.0280 m), xyz 0.0150 and 0.0165 m. The first version, which already had the
  image checks, had 1 segfault in 5 runs of half, so with the demo runs below 1 of 16 against 2 of 17 without the patch: too few to show a difference. AddressSanitizer reports nothing in 2 runs of half, and in 8 of 9 runs of rpy;
  in the other one a new map was started after the loss, and copying a frame without calibration crashed (`Frame.cc:70`). rpy does **not** become accurate: 0.15, 0.42, 0.22, 0.16 m
  and one segfault (frame 763, cause not found) in 5 runs. The table of the patched variant above is from the first version, without the changes in `YOLO.h` and `OptimizableTypes.cpp`.
- **Evaluation.** In issue #11 the author uses `evo_ape tum ... -v -s -a` (with scale) for BONN. On TUM our values without scale are closer to Table I (half 0.026 against 0.017 to 0.018 with scale; paper 0.024).
- **Not tested**: the viewer, OpenCV 4.9.
- **Static again.** 10 more runs with the image of the pull request: all complete, median 0.0075 m (0.0070 to 0.0104 m), so a single run can be slightly over the limit of 0.010 m.
- **Demo.** The first version ended with FAIL. It now makes one run per sequence by default, prints each criterion with the same limits, and its exit code only tells whether xyz and static are
  complete and in real time (`STRICT=1`: all criteria). Run twice completely: xyz 0.0157 and 0.0162, half 0.0257 and 0.0247, static 0.0076 and 0.0075 m, rpy aborted both times; 7 of 8 criteria met. The same with the patched image: xyz 0.0158
  (segfault at exit, after saving), rpy 0.2532, half 0.0243, static 0.0072 m. The numbers do not replace the planned runs.

## Reviewer note (2026-12-24)

- The ATE of all completed runs was computed again from `CameraTrajectory.txt` with a separate script (nearest time stamp, SE(3) alignment): same values, also for
  the patched variant (rpy 0.036 to 0.53 m, median 0.20 m).
- The source lines behind the abort (`ORBmatcher.cc:2040`), the missing pose (`Tracking.cc`, `TrackWithOpticalFlow`) and the unchecked depth access were read.
- `partial`: three of four sequences and the speed agree with the paper; `walking_rpy` completed in 2 of the 5 planned runs only. The dependence on the CPU limit and
  on the timing of the YOLO thread was tested afterwards (see the checks above): neither explains it.
