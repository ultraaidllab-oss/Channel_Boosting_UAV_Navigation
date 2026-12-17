# Dual-Axis Channel-Boosted MARL for 3D Urban UAV Swarm Navigation

Autonomous 16-UAV multi-target tracking and obstacle avoidance in a 3D urban Unity + ML-Agents environment using **Dual-Axis Channel-Boosted IPPO (DA-CB-IPPO)**:
- **Observation / Sensor-Axis Channel Boosting (`encoders.py`):** 4 dedicated 2-layer modality encoders (`LiDAR`, `IMU`, `GPS/Bearing`, `DWV/Target`), 16-dim frozen orthogonal sensor anchor, bounded competitive softmax gate (`0.60 + 1.60 * softmax`), and zero-initialized cross-sensor residual boost projection.
- **Reward / Critic-Axis Channel Boosting (`networks.py`, `trainer.py`, `optimizer_torch.py`):** 3 decoupled Critic value heads (`V_target`, `V_collision`, `V_dwv`), 32-dim frozen orthogonal anchor, non-linear SiLU residual fusion MLP, and sign-preserving RMS-balanced hybrid advantage synthesis.
- **SafeBrake (`PIEAS_UAV.cs`):** Post-Lerp `8m` closing-speed safety cap (`7.0 -> 2.5 m/s`) eliminating high-speed target ramming (`0.000` fatal rams).

---

## Setup Instructions (New PC / Laptop)

### 1. Prerequisites
- **Unity Editor:** `6000.0.33f1` (Unity 6)
- **Python:** `3.9` (64-bit)

### 2. Clone & Open in Unity
```powershell
git clone https://github.com/ultraaidllab-oss/Channel_Boosting_UAV_Navigation.git
cd Channel_Boosting_UAV_Navigation
```
Open this folder in **Unity Hub** using Unity **`6000.0.33f1`** (Unity will automatically generate `Library/` on first open) and open `Assets/Scenes/curriculum.unity`.

### 3. Create Python 3.9 Environment & Apply Dual-Axis CB Patch
```powershell
py -3.9 -m venv venv
.\venv\Scripts\python.exe -m pip install --upgrade pip
.\venv\Scripts\python.exe -m pip install torch==2.1.1 mlagents==0.30.0 tensorboard==2.19.0 protobuf==3.20.3
.\apply_cb_patch.ps1 -VenvPath ".\venv"
```

### 4. Run Training
```powershell
.\venv\Scripts\python.exe -m mlagents.trainers.learn p18.yaml --run-id=my_run --force
```
Press **Play** in Unity when prompted.

### 5. Toggle Dual-Axis CB On / Off (Ablations)
- `cb_marl_patch/torch_entities/encoders.py` → `VectorInput.ENABLE_SENSOR_CB = True / False`
- `cb_marl_patch/torch_entities/networks.py` → `ValueNetwork.ENABLE_CB_MARL = True / False`

### 6. Pre-Trained 10M-Step Models (Inference / Demo Video)
Ready-to-use `.onnx` policies are included in:
- `trained_models/v5_DualCB/` (`DroneSwarm_Target1.onnx`, `DroneSwarm_Target2.onnx`)
- `trained_models/v5_0CB/` (`DroneSwarm_Target1.onnx`, `DroneSwarm_Target2.onnx`)
