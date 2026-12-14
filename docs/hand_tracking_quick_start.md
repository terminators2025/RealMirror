## 1. Install the RealMirror Hand Tracking APK

Download `realmirror_hand_tracking.apk` or build the open Unity project from the client repository:

👉 **[RealMirror Hand Tracking App — APK, source, installation, and build guide](https://github.com/terminators2025/RealMirror-hand-tracking-application)**

From that repository's root, the prebuilt client can be installed with:

```bash
adb install -r realmirror_hand_tracking.apk
```

The client repository's README includes signature-conflict handling and
debug-build verification. The sections below cover the RealMirror receiver.

## 2. Configure the Server IP

On the headset, create or edit `server_config.txt` at:

```
/Android/data/com.PICOcompany.hand_tracking/files/server_config.txt
```

On Android, the full path is normally
`/sdcard/Android/data/com.PICOcompany.hand_tracking/files/server_config.txt`.

Write your machine's IP address into this file. The UDP port is fixed at `8090`.
The file contains only the IP address, for example `192.168.1.105`. If the file
is absent, the app creates it with this default address on first launch. After
changing the address, restart the app so it reloads the configuration.

## 3. Launch the APK

Open the **hand_tracking** app on the headset. On successful start, raise both hands to confirm the skeletal overlay is visible.
Sideload and install it onto your PICO headset. Once installed, you can find the app on the PICO desktop as shown below:

<p align="center">
  <img src="image/handtrack.png" alt="Hand Tracking App on PICO Desktop" style="width: 60%;">
</p>

After launching the app, raise both hands — you should see a virtual skeletal overlay in the VR view, as shown below:

<p align="center">
  <img src="image/desktop.jpeg" alt="Hand Tracking APK Screenshot" style="width: 60%;">
</p>

## 4. (Optional) Verify the Data Pipeline

Before starting teleoperation, confirm the data is arriving correctly:

```bash
python tools/hand_tracking_visualizer/visualize_hand_tracking.py --port 8090
```
<p align="center">
  <img src="image/HandTrackShow.gif" alt="Hand Tracking Demo" style="width: 75%;">
</p>

A live 3D skeleton should appear in the Matplotlib window. See [`tools/hand_tracking_visualizer/README.md`](../tools/hand_tracking_visualizer/README.md) for details and troubleshooting.

## 5. Launch Simulation

```bash
$isaac_sim_dir/python.sh script/teleop.py --task Task1_Kitchen_Cleanup --output-dir /data/record \
    --controller-type hand_track --udp-port 8090 --wrist-method rotvec
```

## Keyboard Controls

| Key | Action |
|-----|--------|
| `T` | Toggle right arm teleoperation |
| `G` | Toggle left arm teleoperation |
| `C` | Reset wrist base rotation (recalibrate) |
| `O` / `P` | Arm toggle shortcuts |
| `S` / `R` / `N` | Recording control |

## All Teleoperation Parameters

| ⚙️ Parameter | 📜 Description |
|:------------:|:--------------:|
| `--task` | Name of the task configuration file in the `tasks/` directory (e.g., `Task1_Kitchen_Cleanup`). |
| `--output-dir` | Set data recording output directory. |
| `--disable_recorder` | Disable data recording. |
| `--hide_ik_targets` | Hide the visual target cubes for IK teleoperation. |
| `--controller-type` | Input device: `vr_controller` (default) or `hand_track`. |
| `--udp-port` | UDP port for hand tracking data (default: `8090`, `hand_track` mode only). |
| `--wrist-method` | Wrist orientation method: `rotvec` (default, no gimbal lock) or `euler` (`hand_track` mode only). |
