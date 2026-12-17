# Obstacle Detection & Avoidance Flow Debug Guide

## Overview
When an agent faces an obstacle, two systems work together:
1. **Sensor-based detection** (for reward shaping) - `SensorRange = 6f`
2. **Raycast-based detection** (for movement avoidance) - `ObstacleDetectionRange = 6f`

---

## System 1: SENSOR RANGE (Reward Shaping)
### Location: `GetSensorData()` in PIEAS_UAV.cs line 1177

**What it does:**
- Uses **SphereCast rays** in ALL directions defined by `SensorDirections[]` 
- Range: **6 meters** from agent position
- Frequency: Every ~0.016 seconds (60Hz)
- Result: `sensorData[]` array where each element is 0 (clear) to 1 (blocked)

**How it works:**
```
For each of 8 sensor directions (up, down, forward, back, left, right, diag1, diag2):
  1. Cast sphere ray at 6m range
  2. If hit obstacle: sensorData[i] = 1 - (distance / 6)
  3. If no hit: sensorData[i] = 0
```

**Used for:**
- **CalculateObstacleAvoidance()** in PIEAS_UAV_LEARNER.cs line 1536
  - Calculates reward penalty if obstacles detected
  - Penalizes agents for being near obstacles
  - Penalty scaled by: `-0.1 * proximity` (danger zone) to `+0.15` (clear)

**Critical Issue in Current Code:**
```csharp
// Line 1573: CalculateObstacleAvoidance()
float obstacleDistance = SensorRange * (1f - sensorData[i]);
// If obstacle at 3m: obstacleDistance = 6 * (1 - 0.5) = 3m ✓
// This is REWARD SHAPING - helps agent learn to avoid
```

---

## System 2: RAYCAST DETECTION (Movement Modification)
### Location: `IsObstacleDetectedEnhanced()` in PIEAS_UAV.cs line 984

**What it does:**
- Single **Raycast** in the DIRECTION THE AGENT IS MOVING
- Range: **6 meters** (computed as `max(ObstacleDetectionRange, SensorRange * 0.5f)`)
- Only checks **ONE direction** (where agent wants to go)
- Result: `hitInfo` with obstacle details

**How it works:**
```
1. Get agent's desired movement direction (from PPO action)
2. Cast ray 6m ahead in that direction
3. If obstacle hit:
   - Get hit position and surface normal
   - Call CalculateAdvancedAvoidanceDirection()
4. If no obstacle:
   - Keep original direction
```

**Used for:**
- **HandleMovement()** in PIEAS_UAV.cs line 1556
  - Modifies agent's movement direction BEFORE applying to physics
  - **This is the only place obstacle avoidance directly affects movement**

**How avoidance is chosen:**
```csharp
// Lines 946-979: CalculateAdvancedAvoidanceDirection()
1. Try RIGHT: Raycast at +30° for 70% of detection range
   if (canGoRight) → go right
   
2. Try LEFT: Raycast at -30° for 70% of detection range
   if (canGoLeft) → go left
   
3. If both clear: Pick direction closer to reflection angle
   
4. Fallback: Reflect off obstacle surface normal
```

---

## Complete Flow Diagram: Agent Facing Obstacle

```
┌─────────────────────────────────────────────────────────┐
│ OnActionReceived() - Agent receives PPO action         │
│ rawAction = [0.8, 0.2, -0.1] (continuous)              │
└─────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────┐
│ HandleMovement(rawAction)                              │
│ Desired direction = [0.8, 0.2, -0.1]                   │
└─────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────┐
│ IsObstacleDetectedEnhanced(desiredDir)                  │
│                                                         │
│ Raycast 6m ahead in desired direction                  │
│ - If OBSTACLE DETECTED:                                │
│   └─→ hitInfo contains obstacle position/normal        │
│ - If CLEAR:                                            │
│   └─→ Use original direction                           │
└─────────────────────────────────────────────────────────┘
                    ↙         ↘
        OBSTACLE!            CLEAR
            ↓                  ↓
     ┌──────────────┐    ┌──────────────┐
     │ Try RIGHT    │    │ Use rawAction│
     │ +30° arc     │    │ direction    │
     │ (4.2m range) │    └──────────────┘
     └──────────────┘              ↓
            ↓            ┌──────────────────┐
     ┌──────────────┐    │ ApplyMovement()  │
     │ Can go right?│    │ with rawAction   │
     │ Raycast ok?  │    │ speedMultiplier  │
     └──────────────┘    └──────────────────┘
       ↙      ↘
      YES      NO
       ↓       ↓
      ┌──────────────┐
      │ Try LEFT     │
      │ -30° arc     │
      │ (4.2m range) │
      └──────────────┘
              ↓
      ┌──────────────┐
      │ Can go left? │
      │ Raycast ok?  │
      └──────────────┘
        ↙      ↘
       YES      NO
        ↓       ↓
   ┌─────────┐ ┌─────────────────┐
   │ Go LEFT │ │ Reflect off     │
   │ -30°    │ │ obstacle normal │
   └─────────┘ └─────────────────┘
        ↓             ↓
      ┌──────────────────────────────┐
      │ ApplyMovement()              │
      │ with avoidanceDirection      │
      │ at FULL speedMultiplier      │
      └──────────────────────────────┘
```

---

## Detailed Code Flow

### Step 1: Sensor Data Collection (Every 60 Hz)
```csharp
// PIEAS_UAV.cs line 1177
float[] sensorData = GetSensorData(SensorRange);
// Result: sensorData[0..7] = proximity values (0=clear, 1=blocked)
```

### Step 2: Reward Penalty Calculation (Every Step)
```csharp
// PIEAS_UAV_LEARNER.cs line 1536
float obstaclePenalty = CalculateObstacleAvoidance();

// Inside CalculateObstacleAvoidance():
for each sensor in sensorData:
  if (sensorData[i] > 0.01):  // Obstacle detected
    minObstacleDistance = SensorRange * (1 - sensorData[i])  // 0 to 6m
    if (minObstacleDistance < UAVSize * 3f):  // < 3m
      safeDistanceReward = -0.1 * proximity  // Penalty!
    
// Result: Agents LEARN to avoid via negative reward
```

### Step 3: Movement Direction Decision (Every Step)
```csharp
// PIEAS_UAV.cs line 1556 (HandleMovement)
RaycastHit hitInfo;
if (IsObstacleDetectedEnhanced(finalDirection, out hitInfo)):
  // Obstacle found 6m ahead
  finalDirection = CalculateAdvancedAvoidanceDirection(finalDirection, hitInfo);
  // Result: Modified direction to go around obstacle
else:
  // Keep original direction
  // Result: Use PPO-learned movement

// Apply movement with final direction
ApplyMovementWithBearing(finalDirection, actionStrength);
```

---

## Key Metrics to Debug

### 1. Sensor Data (8 directions)
- **Check**: Are sensors detecting obstacles at 6m range?
- **Expected**: sensorData[i] = 0 (clear) or high value (blocked)
- **Issue**: If always 0 → obstacles on wrong layer
- **Issue**: If always 1 → UAV size too large or range too small

### 2. Obstacle Detection Range
- **Current**: 6m forward raycast
- **Problem**: If agent walks into obstacle, raycast misses it (origin is at agent, range is 6m ahead)
- **Solution**: Could start from agent + offset in direction

### 3. Side Check Success Rate
- **Current**: Right and left checks at 4.2m (70% of 6m)
- **Purpose**: Find escape routes when obstacle detected
- **Debug**: Does agent find right/left paths or always reflects?

### 4. Speed Multiplier During Avoidance
- **Current**: Uses speedMultiplier from movement phase
- **Issue**: If speedMultiplier = 0.5, avoidance is also slow
- **Better**: Use FULL SPEED when avoiding (keep momentum)

---

## Recommended Debug Additions

Add this to `HandleMovement()` to log obstacle encounters:

```csharp
// After IsObstacleDetectedEnhanced check
if (IsObstacleDetectedEnhanced(finalDirection, out hitInfo))
{
    Debug.Log($"{name}: OBSTACLE at {hitInfo.distance:F2}m, " +
              $"normal={hitInfo.normal.ToString(\"F2\")}, " +
              $"avoidDirection={CalculateAdvancedAvoidanceDirection(finalDirection, hitInfo).ToString(\"F2\")}");
}
```

---

## Summary Table

| Aspect | Sensor System | Raycast System |
|--------|---------------|----------------|
| **Range** | 6m in 8 directions | 6m in 1 direction |
| **Type** | SphereCast (fat ray) | Raycast (thin ray) |
| **Update Rate** | 60 Hz | Every step |
| **Purpose** | Reward shaping | Movement avoidance |
| **Frequency** | 8 rays × 60 Hz = 480 casts/agent/sec | 1 ray × 50 steps/sec = 50 casts/agent/sec |
| **Output** | sensorData[] array | hitInfo + avoidDirection |
| **Effect on Movement** | Indirect (via reward) | Direct (modifies direction) |

---

## Potential Issues in Current Implementation

1. ⚠️ **Sensor range = Raycast range (both 6m)** - May miss nearby obstacles
2. ⚠️ **Raycast origin at agent center** - Can walk into obstacles
3. ⚠️ **Side checks at 70% range** - May miss tight gaps
4. ⚠️ **Avoidance inherits speed multiplier** - May be too slow when avoiding
5. ⚠️ **No vertical obstacle detection** - Ceiling/ground hits may not work
