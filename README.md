# Official run

- **Package:** `faisal_ghost_stage3`
- **Version:** `8.4.0`
- **Entry point (no arguments):**

  ```bash
  ros2 run faisal_ghost_stage3 controller
  ```

- **Time to start moving:** measurement pending. The controller requests motion after receiving LiDAR and odometry and initializing its planner. Exploration includes first-use Numba compilation. The required start within 30 seconds must be verified before submission.
- **Default settings:** race settings are built into the controller. No parameter files, extra arguments, keyboard input, or service calls are required.
- **Lifecycle:** the controller runs until the platform stops it. It includes contact handling and stall recovery; successful physical recovery remains to be verified on the practice tracks.

## Build

Use ROS 2 Jazzy with the official simulator workspace sourced. From the repository root:

```bash
colcon build --symlink-install
source install/setup.bash
```

The package uses `ament_python`. `setup.py` registers the controller executable, and `setup.cfg` installs it into the ROS package executable directory. The build requires no manual source edits or downloads.

Runtime dependencies are declared in `package.xml`: `rclpy`, `sensor_msgs`, `nav_msgs`, `std_msgs`, `ackermann_msgs`, `python3-numpy`, `python3-scipy`, and `python3-numba`. These are listed as available on the competition machine. NumPy, SciPy, and Numba must be available to the Python interpreter used by the executable.

## Practice and official modes

The same entry point handles both modes through the platform environment:

| Variable | Purpose |
|---|---|
| `F1TENTH_MODE` | `practice` learns the track; `race` loads practice learning and drives the official run. |
| `F1TENTH_DATA_DIR` | Platform-created folder for the current track: writable in practice, read-only in race. |
| `F1TENTH_TMP_DIR` | Writable scratch folder for the current run. |

In practice, the controller explores using its own LiDAR and odometry, builds a wall map in memory, and records its driven path. After detecting loop closure, it attempts to compute a racing line and speed profiles in a background thread. It saves a usable line while driving and can refine its profiles on subsequent laps.

In race mode, it loads and validates `v8_raceline.npz` from DATA. A missing, unreadable, or rejected file selects exploration. Race learning and updates are saved to TMP when provided; race mode does not write to DATA.

**Known issue before submission:** when MODE is unset, the current node defaults to race but still uses DATA if set. The rules require race behavior with an empty data folder in this case. Until corrected, unset both variables for a local default-mode test.

## Runtime files

The controller uses the directories supplied by the platform and does not create those directories.

| Mode | Destination | Contents |
|---|---|---|
| Practice | `F1TENTH_DATA_DIR/v8_raceline.npz` | Sensor-derived racing line, speed profiles, selected profile, and learned speed scales. |
| Race | `F1TENTH_TMP_DIR/v8_raceline.npz` | Learning or updates produced during the current run. |

Saves use a temporary filename in the destination directory followed by an atomic rename. Saving occurs while driving rather than relying on shutdown. Interrupted saves can leave a `.tmp` file beside the last complete file. Optional tracing, enabled only by `V8_TRACE`, writes `F1TENTH_TMP_DIR/v8_trace.csv`.

The entire practice data folder, including temporary files, must remain at or below **50 MB**. A focused persistence check with generated test inputs produced a 59,728-byte file; actual practice-run sizes remain to be measured.

## ROS topics

| Direction | Topic | Type |
|---|---|---|
| Subscribe | `/scan` | `sensor_msgs/msg/LaserScan` |
| Subscribe | `/ego_racecar/odom` | `nav_msgs/msg/Odometry` |
| Subscribe | `/ego_racecar/collision` | `std_msgs/msg/Bool` |
| Subscribe | `/competition/race_status` | `std_msgs/msg/String` |
| Subscribe | `/competition/lap_count` | `std_msgs/msg/Int32` |
| Publish | `/drive` | `ackermann_msgs/msg/AckermannDriveStamped` |

One controller node publishes drive commands. The controller does not subscribe to the simulator map or publish simulator-control topics. The entry point starts no simulator, visualization, timing, or recording tools and does not set ROS networking or a namespace.

## Driving approach

- Exploration uses LiDAR local planning, predictive rollouts, sharp-corner assistance, and guarded recovery.
- Racing lines are generated from the path and wall observations collected during the run. No track coordinates or trajectories are bundled.
- Racing uses a minimum-curvature line, vehicle-based speed profiles, and delay-aware lateral control.
- LiDAR supervision limits speed near obstacles. Tracking errors select rejoining behavior; contact or a near miss can select the safe profile.

The runtime code performs no downloads, external network requests, or GUI operations. Track learning comes from the controller's own sensors.

## Validation status

| Check | Status |
|---|---|
| Local ROS 2 Jazzy build | Passed with `colcon build --symlink-install`. |
| Static source scan | No bundled track assets, hard-coded home paths, `COLCON_IGNORE`, or build/install/log folders found in the supplied source tree. |
| Persistence checks | Valid-line loading, empty/corrupt-file selection of exploration, practice saving, and race writes routed to TMP passed focused checks. |
| Saved-line commands | Commands produced before and after a collision callback; physical recovery not demonstrated. |
| Exploration execution | Not verified locally: Numba missing from the audit environment. |
| Fresh-clone final-tag build | Pending. |
| Start within 30 seconds | Pending in practice, race, and race-empty modes. |
| Full read-only sandbox runs | Pending. |
| Simulator speed at least 0.97 times real time | Pending. |
| Hockenheim, Zandvoort, and Monza | Full required test sequence pending on all three. |

## Required track tests

Use the organizers' practice pack and `run_like_platform.sh` from the Stage 3 technical rules, kept outside the submission repository. On **each** of Hockenheim, Zandvoort, and Monza:

1. Start a fresh official simulator for the track and run:

   ```bash
   ./run_like_platform.sh practice "ros2 run faisal_ghost_stage3 controller"
   ```

2. Stop after three laps or five minutes, whichever comes first. Inspect the platform data folder and confirm its total size is at most 50 MB.
3. Restart the simulator from the original start position and run:

   ```bash
   ./run_like_platform.sh race "ros2 run faisal_ghost_stage3 controller"
   ```

4. Restart the simulator again and run:

   ```bash
   ./run_like_platform.sh race-empty "ros2 run faisal_ghost_stage3 controller"
   ```

Record time to first motion, laps, collisions, controller errors, data size, and simulator real-time factor. Confirm movement within 30 seconds, continued operation after contact, no 30-second standstill, no unauthorized writes, and simulator speed of at least 0.97 times real time. Target three laps within five minutes. Replace the pending startup time above with the measured result before submission.

## Submission checklist

- [ ] Correct unset-mode behavior to ignore DATA when MODE is absent.
- [ ] Complete the required tests on all three practice tracks and record the results.
- [ ] Replace the pending startup time with a measured value below 30 seconds.
- [ ] Register the repository HTTPS URL and the package/entry point shown above.
- [ ] Register a team tag of 2–4 capital letters or digits and a hex team colour.
- [ ] For a private repository, grant organizer account `KayiiX` access and obtain clone confirmation.
- [ ] Commit the intended submission and push `stage3-final` before the freeze.
- [ ] Build that exact remote tag in an empty workspace using the organizers' procedure.
- [ ] Keep code frozen after submission; use `stage3-final-fix` only after failed inspection within the permitted fix window.

After committing the intended submission:

```bash
git tag stage3-final
git push origin stage3-final
git ls-remote --tags origin
```
