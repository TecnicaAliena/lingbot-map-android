# LingBot map for Android

An unofficial Android port of [Robbyant’s LingBot-Map](https://github.com/Robbyant/lingbot-map). Record or import a video, reconstruct an environment or an object, and inspect and export the result on your phone.

## Why Android?

The phone can handle the entire workflow, from recording to viewing the 3D result. Once the model is installed, **Built-in local** can reconstruct offline without Termux. When you have an internet connection and want more compute, **Kaggle Direct** can request a cloud GPU from your own account. The Kaggle integration is **completely untested**.

## What the port adds

- **On-device inference.** Android samples the video at 2 fps and processes 224 px frames. ExecuTorch uses the Vulkan GPU for DINO, spatial and temporal blocks, and parts of depth estimation. Android holds the temporal cache between calls. The CPU also estimates camera poses and writes the PLY files.
- **Longer clips.** A rolling cache replaces the original roughly three-second limit. It keeps two scale frames and four full recent keyframes, along with the special tokens from 64 older keyframes. The camera head keeps 64 keyframes, including the scale frames. The software accepts up to 4,096 sampled frames. Phone testing still needs to establish the practical duration, speed, and reconstruction quality.
- **Scene and Object modes.** Scene processes the full view. In Object mode, draw a box around the subject in the first frame and keep it still while you move the camera. The engine estimates camera poses across the video and filters points using the selected 3D volume.
- **Capture and output.** Record a video or select one from the gallery, follow progress and estimated time remaining, and switch between the mesh and point cloud in the viewer. Drag to rotate and pinch to zoom. **Save PLY file** exports the selected representation. **Remove result** clears the active result and preserves exported files.

```mermaid
flowchart TD
    Video["Record a video or import it from the gallery"] --> App["Android app · Scene or Object"]
    App --> Native["Built-in local · Android and Vulkan"]
    App --> Termux["Local (Termux) · experimental runner"]
    App --> Kaggle["Kaggle Direct · private notebook"]
    App --> Cloud["Cloud HTTPS · relay and GPU worker"]
    Native --> Result["PLY mesh and point cloud"]
    Termux --> Result
    Kaggle --> Result
    Cloud --> Result
    Result --> Viewer["3D viewer and PLY export"]
```

The local engine triangulates a depth grid with a two-pixel stride. It skips triangles across depth changes greater than 5%. The remote runner can fuse depth maps into a TSDF volume with `--mesh tsdf`. The renderer samples point clouds above 200,000 points and meshes above 300,000 triangles for display. Exports retain the full generated files.

## Source build and model assets

This project is distributed as source. Build the Android app locally and download the [official `lingbot-map.pt` checkpoint from Hugging Face](https://huggingface.co/robbyant/lingbot-map/blob/main/lingbot-map.pt). Expected SHA-256 `ee665103348e07e6b826d529b8e61de8f413d5432a4f2e84970d6c8fd2e1cd72`.

Run `python tools/prepare_upstream.py` to fetch the model source into `upstream/`. The command checks out the pinned upstream commit and applies the port changes for initialization on the PyTorch `meta` device, optional Hugging Face imports in the runner, and overlap between pose and depth inference. [Pinned Robbyant commit](https://github.com/Robbyant/lingbot-map/tree/d35a78c3c90c80fee3bbbdb2935911d48a9fe480) · [Upstream Apache 2.0 license](licenses/lingbot-map-APACHE-2.0.txt).

### Android build

Run `./android/build.ps1 -Output lingbot-map-stream-debug.apk` in PowerShell. The current development build expects a JDK, Android SDK Platform 35, build-tools 36.0.0, local ExecuTorch Vulkan and fbjni AARs, `nativeloader.jar`, Kotlin stdlib 2.2.0 in the Gradle cache, and the ARM64 C++ runtime in `vulkan/runtime-arm64`. The script embeds the GPU notebook in the app. [Android build script](android/build.ps1).

### Generate the built-in model bundle

These commands use ExecuTorch 1.6 and the adapted checkout in `upstream/`. The export environment also needs PyTorch 2.15, TorchAO, SciPy, einops, Pillow, and NumPy. On Windows, set `FLATC_EXECUTABLE` to the `executorch/data/bin/flatc.exe` file in the ExecuTorch wheel. Put a few frames from your own video in `frames/` for the DINO export check.

```powershell
$checkpoint = 'lingbot-map.pt'
python tools/export_native_stem.py --weights $checkpoint --output .tooling/native-stem-with-rope224
python tools/export_vulkan_dino.py --weights $checkpoint --image-size 224 --blocks 24 --images frames --output vulkan/dino-224
python tools/export_vulkan_frames.py --weights $checkpoint --image-size 224 --blocks 24 --part frame --output vulkan/frames-224
python tools/export_vulkan_temporal.py --weights $checkpoint --image-size 224 --explicit --blocks 24 --query-frames 2 --capacity-frames 6 --special-history-frames 64 --output .tooling/native-temporal-stream224
python tools/export_native_camera.py --weights $checkpoint --capacity 64 --output .tooling/native-camera-stream224
python tools/export_vulkan_depth.py --weights $checkpoint --image-size 224 --output vulkan/depth-224
python tools/pack_native_models.py --stem .tooling/native-stem-with-rope224 --camera .tooling/native-camera-stream224 --temporal .tooling/native-temporal-stream224 --output lingbot-map-integrated-models-stream.zip
```

Transfer the ZIP to the phone. Select **Built-in local** from the app menu, then use **Configure engine** to import it. The generated bundle is about 2.76 GB. The older bundle supports six sampled frames.

## Kaggle Direct

The project includes the [GPU notebook template](notebooks/lingbot-gpu.ipynb). The app build embeds it. In **Kaggle Direct**, enter your Kaggle username and personal API token. The app encrypts the token with Android Keystore.

The first submission is designed to create a private notebook named **LingBot Map Mobile** in your account. Each job creates a private dataset for the video and saves a notebook version linked to that dataset. The app requests a T4, subject to Kaggle availability and account quota. The notebook downloads the official checkpoint and verifies its checksum. The app reads the job status and retrieves the resulting PLY files. The app leaves the dataset, notebook, and outputs in your Kaggle account.

```mermaid
sequenceDiagram
    participant App as Android app
    participant Kaggle as Your Kaggle account
    participant HF as Hugging Face · Robbyant
    Note over App: Notebook template included at build time
    App->>Kaggle: Upload the video to a private dataset
    App->>Kaggle: Save and run a private notebook version
    Kaggle->>HF: Request the official checkpoint
    HF-->>Kaggle: lingbot-map.pt
    Note over Kaggle: Run reconstruction on the requested GPU
    App->>Kaggle: Check status and retrieve the PLY files
    Kaggle-->>App: Mesh and point cloud
```

To try the notebook manually, import the `.ipynb` into a private Kaggle notebook and enable GPU and Internet access. Attach a private dataset containing `video.mp4` and set `DATASET = "username/dataset-name"` in the parameters cell. Dataset mode writes `scene.ply`, `mesh.ply` when available, and `benchmark.json` under `lingbot-map/result`. An optional `request.json` supplies the Object mode box. The command-line tool can submit, monitor, and fetch jobs with the Kaggle client. [Kaggle command-line tool](tools/kaggle_mesh_job.py) · [Kaggle CLI documentation](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md).

The notebook generator bundles the Android port’s runner and patch. During setup, the notebook fetches the pinned model source from Robbyant and downloads the official checkpoint from Hugging Face. [Notebook generator](notebooks/build_notebook.py).

### Optional HTTPS relay

Run `python tools/serve_cloud.py --jobs DIRECTORY` behind an HTTPS reverse proxy. The relay binds to `127.0.0.1:8766` and waits for one job at a time. Set distinct `LINGBOT_APP_TOKEN` and `LINGBOT_WORKER_TOKEN` environment variables. In **Cloud HTTPS**, enter the relay URL and app token. In the notebook, set `MODE = "job"` and `RELAY`, and add `LINGBOT_WORKER_TOKEN` as a private secret. Start the execution cell after submitting the video.

| Request | Response |
|---|---|
| `POST /v1/jobs` with the video as `application/octet-stream` | HTTP 202 and a job `id`. Object mode uses the `X-LingBot-Object-Region` header with normalized coordinates. |
| `GET /v1/jobs/{id}` | Job `state` and, when available, `phase`, `frames_processed`, `frames_total`, `progress_percent`, and `eta_seconds`. |
| `GET /v1/jobs/{id}/scene.ply` | Exportable point cloud. |
| `GET /v1/jobs/{id}/mesh.ply` | Triangulated surface, when available. |
| `GET /v1/jobs/{id}/benchmark.json` | Camera poses, calibration, and timing. |

## Experimental Termux runner

The ARM64 runner uses PyTorch and optionally routes selected stages through Vulkan. It maps the checkpoint into memory and checks the full state dictionary. It produces a binary little-endian `scene.ply` plus `benchmark.json` with poses, calibration, timings, and peak RSS. The hybrid runner measures peak RSS for the Python process.

```bash
cd ~/storage/downloads/LingBotAndroid
bash termux.sh setup
bash termux.sh --weights lingbot-map.pt --video input.mp4 \
    --max-frames 4 --image-size 112 --output video-test-112
```

Use `termux-setup-storage` if Termux needs access to Downloads. After setup, the runner can work offline. `--images DIRECTORY` processes image files in alphabetical order. To use the runner from the app, start `bash termux.sh serve`, select **Local (Termux)**, and enter the pairing code under **Configure engine**. The app connects over the phone’s loopback interface. The service processes one job at a time and stores its files in `~/.local/share/lingbot-map-android/jobs`.

At 224 px, the hybrid runner can delegate four stages to ExecuTorch Vulkan FP16. The initial image projection, temporal attention and cache management, camera head, and PLY export use the CPU on this path.

| Option | Stage | Export directory |
|---|---|---|
| `--vulkan-dino` | 24 DINO blocks | `vulkan/dino-224` |
| `--vulkan-frames` | 24 per-frame attention blocks | `vulkan/frames-224` |
| `--vulkan-global-mlp` | MLPs from 24 temporal blocks | `vulkan/global-mlp-224` |
| `--vulkan-depth` | DPT depth head | `vulkan/depth-224` |

The frame exporter supports `--part frame` and `--part global-mlp`. Copy the exports and the `vulkan/runtime-arm64` files onto the phone. Keep the runner JAR read-only. Point `--vulkan-runtime` at the runtime directory. Use `--cache-frames` and `--keyframe-interval` to configure the temporal window, `--threads` to set CPU parallelism, and `tools/profile_android.py --profile-output` to record per-stage timings.

```bash
bash termux.sh --weights lingbot-map.pt --video input.mp4 --max-frames 4 \
    --image-size 224 --threads 4 --cache-frames 1 \
    --vulkan-dino vulkan/dino-224 --vulkan-frames vulkan/frames-224 \
    --vulkan-global-mlp vulkan/global-mlp-224 --vulkan-depth vulkan/depth-224 \
    --vulkan-runtime vulkan/runtime-arm64 --output video-test-vulkan-224
```

### Performance on the Xiaomi 13T Pro

These measurements describe the experimental hybrid runner. With four 224 px frames and Vulkan on all four stages, inference took 36.61 s. The full run took 48.03 s including Python startup, model loading, and PLY output.

| Six frames at 224 px | Processing time |
|---|---:|
| Sequential hybrid execution, four CPU threads | 51.10 s |
| DINO prefetch, four CPU threads | 47.82 s |
| DINO prefetch, eight CPU threads | 48.94 s |
| DINO prefetch and pose/depth overlap, four CPU threads | 44.88 s |

All four overlap runs produced byte-identical PLY files. Timing starts after model loading and includes PLY output. `--overlap-dino` runs DINO for the next frame ahead of time. `--overlap-heads` overlaps CPU pose estimation and GPU depth estimation. The temporal aggregator still processes frames in order.

The experimental temporal export kept the KV cache in the Android runtime and ran projections, RoPE, attention, and the MLP on Vulkan. A single block took 87 ms and 83 ms on its two warm calls, with 0.029% relative L2 error against the FP32 reference. Across all 24 blocks the tested clip took 47.43 s versus 44.88 s for the hybrid path. The last frame took 4.92 s versus 6.12 s. The two outputs contained 6,787 and 6,790 points respectively.

## Desktop NVIDIA GPU vs. the sample phone

The two systems processed the same three-second video at 2 fps and 224 px. Both wrote a PLY point cloud. Timing starts after model loading and includes writing the result.

| System and compute path | Time for six frames | Average per frame | Output points |
|---|---:|---:|---:|
| NVIDIA GeForce RTX 3060, PyTorch CUDA SDPA | 1.40 s | 0.23 s | 6,768 |
| Xiaomi 13T Pro, Dimensity 9200+ with Mali Vulkan and CPU, Termux hybrid runner with overlap | 44.88 s | 7.48 s | 6,790 |

The RTX 3060 result is the median of three local runs (1.38–1.44 s). The phone result is one measured run of the experimental hybrid runner. This compares two complete inference paths, with different precision and CPU/GPU assignments. The phone measurement applies to the Termux path. The built-in Android engine and Kaggle still need separate performance measurements.

### What a faster phone might achieve

The estimates below apply to the same six-frame workload and hybrid runner. Suppose 60% of the Xiaomi processing time scales with GPU speed. The other 40% covers CPU work, data transfers, and runtime overhead for this illustrative model. These shares are assumptions. Mobile GPU drivers, sustained thermals, memory bandwidth, and CPU speed can all change the result.

| Hypothetical improvement | Estimated clip time | Estimated time per frame |
|---|---:|---:|
| 1.5× faster GPU portion | 35.9 s | 6.0 s |
| 2× faster GPU portion | 31.4 s | 5.2 s |
| 2× faster GPU portion and 1.5× faster remaining work | 25.4 s | 4.2 s |

### Dimensity 9200+ NPU probe

The Android NDK probe detected four NNAPI devices. `mtk-neuron_shim` 6.0.6 compiled and ran a single fully connected FP32 layer with the expected result when explicitly selected. `mtk-dsp_shim` and `mtk-mdla_shim` rejected that layer. Streaming attention and the model heads still need NPU validation. [NNAPI probe](tools/probe_nnapi.c).
