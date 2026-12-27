# GPU power during a benchmark

**Reuse Giraffe's NVIDIA DCGM exporter scrapes for optional board draw in watts.**
This is the first metric worth adding for [#284](https://github.com/0dust/giraffe/issues/284).
Show readings alongside performance, with requested and enforced limits as
context when published. Defer run energy until the source can establish both
time boundaries. Defer other vendors until their distinct interfaces have been
checked on hardware. Giraffe does not collect these metrics today.

The [two-GPU fixture](../tests/fixtures/dcgm_exporter_4.10.0_default.prom)
illustrates the gap. [Giraffe's parser](../src/giraffe/telemetry.py) retained
eight samples (memory, utilization, temperature and XID per GPU) with or without
the board power and energy lines. With only those lines it returned
`absent_families`. This tests metric selection with illustrative values.

## Device coverage

**Documented** means the source defines the reading. **Tested** means a local
check was run. **Unavailable** applies only to the specified access or source.
**Unverified** means the device result is unknown. The Linux and Windows rows
are untested examples pinned to specific releases. Driver support alone cannot
establish sensor availability.

| Device | OS and driver | Source and read access | Documented readings to check | Hardware result |
| --- | --- | --- | --- | --- |
| NVIDIA GeForce RTX 4090 | Ubuntu 24.04, [Linux display driver 580.95.05](https://download.nvidia.com/XFree86/Linux-x86_64/580.95.05/README/supportedchips.html) | Bundled nvidia-smi / NVML 580.95.05, local NVIDIA device access | Board W, requested and enforced W, GPU energy via NVML if supported | Unverified, [limited GeForce coverage](https://docs.nvidia.com/deploy/nvml-api/latest/nvml-api-reference.html) |
| NVIDIA GeForce RTX 4090 | Windows 11 x64, [GeForce driver 581.42](https://us.download.nvidia.com/Windows/581.42/581.42-win11-win10-release-notes.pdf#page=31) | Driver 581.42's nvidia-smi / NVML, local NVIDIA device access | Board W, requested and enforced W, GPU energy via NVML if supported | Unverified, limited GeForce coverage |
| NVIDIA H100 SXM 80 GB | Ubuntu 24.04, [data center driver 580.95.05](https://docs.nvidia.com/datacenter/tesla/tesla-release-notes-580-95-05/index.html) | [dcgm-exporter 4.10.0 with DCGM 4.8.0](https://github.com/NVIDIA/dcgm-exporter/releases/tag/4.10.0), read access to the metrics endpoint | Board W and cumulative GPU J by default, optional limits | Unverified |
| AMD Radeon RX 7900 XTX | [Ubuntu 24.04.3](https://rocm.docs.amd.com/projects/install-on-linux/en/docs-7.2.0/reference/system-requirements.html), amdgpu 30.30.0 | AMD SMI 26.2.1, bare-metal GPU access | Average socket W, configured cap, energy counter if exposed | Unverified |
| AMD Instinct MI300X | Ubuntu 24.04.3, [amdgpu 30.30.0](https://rocm.docs.amd.com/en/docs-7.2.0/compatibility/compatibility-matrix.html) | AMD SMI 26.2.1, bare-metal GPU access | Current socket W, configured cap, energy counter if exposed | Unverified |
| Intel Arc Pro B60 | Ubuntu 24.04, [Compute Runtime 26.22.38646.4](https://github.com/intel/compute-runtime/blob/26.22.38646.4/README.md) | [XPU-SMI 2.0.0](https://github.com/intel/xpumanager/releases/tag/v2.0.0), Level Zero device access | Card and GPU W, limit, [version-dependent energy counter](#intel), separate stats window | Unverified |
| Intel Data Center GPU Max 1550 | Ubuntu 24.04, [Max driver LTS 2523.106](https://dgpu-docs.intel.com/legacy/release-notes/2523.106.html) | [XPU-SMI 1.2.44](https://github.com/intel/xpumanager/releases/tag/v1.2.44), Level Zero device access | Device or tile W and J, GPU limit | Unverified, this release lists Max but reports validation on Flex |
| Apple M5 Pro | macOS 26.7.3 (25G342), AGXG17X 353.16 | OS-bundled `powermetrics` (25G342), superuser required | Estimated GPU subsystem average | Tested access only, unavailable unprivileged, readings unverified |

## What each source measures

### NVIDIA

The [4.10.0 default counters](https://github.com/NVIDIA/dcgm-exporter/blob/4.10.0/etc/default-counters.csv#L24-L29)
distinguish four quantities.

| Exporter series | Meaning |
| --- | --- |
| `DCGM_FI_DEV_BOARD_POWER_WATTS` | Board draw. [DCGM 4.8.0](https://github.com/NVIDIA/DCGM/blob/1af5aebcfd6ba86c99088ef3d3cb3c8041b36c54/dcgmlib/src/DcgmCacheManager.cpp#L13482-L13489) calls NVML's `nvmlDeviceGetPowerUsage`. For these architectures the expected value is a one-second average. |
| `DCGM_FI_DEV_BOARD_POWER_LIMIT_REQUESTED_WATTS` | Configured board limit in W, disabled in the default CSV. |
| `DCGM_FI_DEV_BOARD_POWER_LIMIT_ENFORCED_WATTS` | Effective board limit in W after other constraints, also disabled by default. |
| `DCGM_FI_DEV_GPU_ENERGY_JOULES_TOTAL` | The [exporter maps this counter](https://github.com/NVIDIA/go-dcgm/blob/v1.4801.1/pkg/dcgm/const_fields.go#L2993) to [DCGM field 1611](https://github.com/NVIDIA/DCGM/blob/1af5aebcfd6ba86c99088ef3d3cb3c8041b36c54/dcgmlib/dcgm_fields.h#L3724-L3727), cumulative GPU joules since driver reload. Use the value directly. |

[Local nvidia-smi](https://docs.nvidia.com/deploy/nvidia-smi/index.html) distinguishes
last measured board W from the last second's average. [NVML](https://docs.nvidia.com/deploy/nvml-api/620/api/group__nvmlDeviceQueries.html)
reports power in mW (one-second average on Ampere except GA100 and on newer
architectures, instantaneous on GA100 and older) and, on supported devices,
`nvmlDeviceGetTotalEnergyConsumption` in mJ. Polling faster cannot change the
averaging period. Check for unsupported fields even if device discovery works.
On Linux, [DCGM provides limited functionality on Maxwell and newer GeForce GPUs](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/getting-started.html).
NVIDIA tests DCGM with data center drivers. Verify which fields an existing
GeForce exporter actually serves before relying on it.
The [exporter](https://docs.nvidia.com/datacenter/dcgm/latest/installation/install-dcgm-exporter.html)
needs GPU access on the serving host. Giraffe would only read its endpoint.

### AMD

The examples use [ROCm 7.2.0 with AMD SMI 26.2.1](https://rocm.docs.amd.com/en/docs-7.2.0/compatibility/compatibility-matrix.html).
The newer [AMD SMI 27.2.0 reference](https://rocm.docs.amd.com/projects/amdsmi/en/docs-10.2.0/reference/amdsmi-py-api.html)
also distinguishes current from average socket power. Linux normally grants
[GPU access](https://rocm.docs.amd.com/projects/install-on-linux/en/docs-7.2.0/install/prerequisites.html)
through the video and render groups. The [AMD SMI getters](https://rocm.docs.amd.com/projects/amdsmi/en/docs-7.2.0/reference/amdsmi-py-api.html)
below are unavailable in VM guests according to the 26.2.1 reference.

- `amdsmi_get_power_info` distinguishes `average_socket_power` on Navi from
  `current_socket_power` on MI300 and later, both in W. The averaging window and
  sensor update period are unspecified. [CLI watch](https://rocm.docs.amd.com/projects/amdsmi/en/docs-7.2.0/how-to/amdsmi-cli-tool.html)
  sets the polling interval in seconds.
- `amdsmi_get_power_cap_info` returns the configured `power_cap` for the selected
  package power tracking sensor. [The units](https://github.com/ROCm/amdsmi/blob/rocm-7.2.0/include/amd_smi/amdsmi.h#L830-L841)
  are µW on bare-metal Linux and W on a virtualization host. A separate enforced
  limit is unverified.
- `amdsmi_get_energy_count` reports a device counter since restart or reset.
  Multiply `energy_accumulator` by `counter_resolution` for µJ and retain the
  timestamp. Socket power and device energy need separate scope labels.

### Intel

Both paths require access to the GPU render node and readable driver telemetry.
[Privileges vary by driver and container](https://intel.github.io/xpumanager/2.0/xpu-smi/overview.html).
Check each field under the actual service account.

- **Arc Pro.** [XPU-SMI 2.0.0 queries](https://github.com/intel/xpumanager/blob/v2.0.0/ial/cmn/metrics/power.cpp#L160-L220)
  derive `power.draw` (card W) and `power.draw.gpu` (GPU W) from energy changes
  over the sampling interval. `power.limit` prefers the sustained limit but can
  fall back to burst or peak. In this version, `energy.consumed` requests
  cumulative GPU joules until reset or wrap. Separately, [stats](https://intel.github.io/xpumanager/2.0/xpu-smi/stats.html)
  defaults to two samples 100 ms apart. It reports device and tile W and device J
  **over that window**. Never subtract successive window totals.

  Check the query version and power domain before comparing runs.
  [2.2.0](https://github.com/intel/xpumanager/blob/v2.2.0/ial/cmn/metrics/power.cpp#L10-L20)
  switched `energy.consumed` to the card and added `energy.consumed.gpu` for
  the GPU. In [2.4.1](https://github.com/intel/xpumanager/blob/v2.4.1/ial/cmn/metrics/power.cpp#L10-L20),
  both `energy.consumed.gpu` and `power.draw.gpu` request the package instead.
  If the package is the only power domain, even [2.0.0](https://github.com/intel/xpumanager/blob/v2.0.0/hal/core/power.cpp#L373-L397)
  can return that same reading for both card and GPU queries. Never sum them.
- **Max.** The [1.2.44 guide](https://github.com/intel/xpumanager/blob/v1.2.44/doc/smi_user_guide.md)
  lists device or tile W and J in `dump` (one-second default display interval)
  and GPU power limit in W in the configuration readout. The [driver interface](https://github.com/intel/xpumanager/blob/v1.2.44/core/src/device/gpu/gpu_device_stub.cpp#L1506-L1600)
  reads cumulative energy counters and timestamps for [interval averages](https://github.com/intel/xpumanager/blob/v1.2.44/core/src/data_logic/time_weighted_average_data_handler.cpp).
  Verify the actual counter cadence and domain before using the displayed J.

### Apple Silicon

Apple's bundled `powermetrics -h` and `man 1 powermetrics` describe estimated
average power for SoC subsystems, with a default 5 s sampling interval. Apple
cautions against comparing devices. On the M5 Pro, running
`powermetrics -s gpu_power -i 1000 -n 1` requested one second of data and
exited 1 because it required the superuser. No elevation was attempted.
The output unit, GPU limit and cumulative
GPU energy remain unverified. A shared SoC or battery reading cannot substitute
for GPU draw.

## Which readings belong to the run?

1. **Reuse the bounded [GPU scrapes](workloads.md#serving-statistics).** Read only the configured
   endpoint at start, periodically and at end. Never change limits, exporter
   configuration or server settings. Give existing series priority. Power must
   stay separate from GPU presence, freshness and verdict decisions.
2. **Distinguish sample time from scrape time.** Giraffe polls every second by
   default. The [exporter's collection interval](https://docs.nvidia.com/datacenter/dcgm/latest/reference/command-line-reference/dcgm-exporter.html)
   defaults to 30 s but can be shorter. Check the deployed `--collect-interval`
   or `DCGM_EXPORTER_INTERVAL` (milliseconds). Faster scrapes alone cannot
   shorten that interval.
   The [4.10.0 Prometheus renderer](https://github.com/NVIDIA/dcgm-exporter/blob/4.10.0/internal/pkg/rendermetrics/render_metrics.go#L272-L290)
   omits source timestamps. The default endpoint alone cannot establish sample
   age or distinguish a cached reading from a fresh one with the same value.
   Ten identical scrapes in a ten-second run could all describe one pre-run
   reading. Record scrape counts separately from known sample counts. When a
   source supplies timestamps, keep them and count each timestamp once per
   series. Preserve known averaging intervals and flag unknown timing.
   Treat absent, denied, stale, conflicting, truncated or invalid values
   (including blank sentinels) as missing, never zero.
3. **Match the interval.** The default 30 s minimum GPU observation can extend
   past traffic while Giraffe waits for a refresh. For a comparison use the same sending
   and drain window as the performance samples. Only compare draw when the
   sampling windows and coverage are known and comparable. For cumulative energy,
   require aligned source clocks, fresh readings at both boundaries, the same
   device and domain, and no resets, wraps or gaps in identity. Otherwise withhold
   run J. A counter difference divided by elapsed seconds gives mean W for that
   counter's domain only.
4. **Check attribution.** Match physical device IDs to the serving target. Never
   add tiles to device totals or count one board again for each partition or pod.
   Shared or unmapped devices can describe host activity only. Withhold per-run
   attribution and energy per token without exclusive, complete device coverage.
