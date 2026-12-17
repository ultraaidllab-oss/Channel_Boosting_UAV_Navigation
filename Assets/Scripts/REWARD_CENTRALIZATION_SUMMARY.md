# Reward System Centralization - Complete Summary

## Overview
All rewards in the PIEAS_UAV_LEARNER system are now **centralized** in the `OnActionReceived()` function. This provides:
- ✅ **Single point of control** - all rewards defined in one location
- ✅ **No hidden AddReward() calls** - all rewards tracked in `rewardComponents` dictionary
- ✅ **Transparent reward calculation** - easy to debug and modify
- ✅ **Consistent normalization** - all rewards scaled uniformly

---

## Architecture

### OnActionReceived() Reward Flow
```
OnActionReceived()
    ├── Movement & State Validation (lines 2313-2400)
    ├── Target Selection & Assignment (lines 2400-2450)
    │
    ├── MOVEMENT APPLICATION (lines 2450-2550)
    │   └── Apply speed multipliers + avoidance forces
    │
    ├── STATE TRACKING (lines 2550-2600)
    │   ├── myHoldCounter increment/decay
    │   ├── stepsSinceLeftTarget tracking
    │   └── SwarmManager status updates
    │
    ├── ═══════════════════════════════════════════════════════
    ├── REWARD CALCULATION (START) - lines 2625-3175
    ├── ═══════════════════════════════════════════════════════
    │
    ├── [1] SUCCESS STATE REWARDS (lines 2625-2710)
    │   ├── building_hold (0.05-0.50)
    │   ├── staying_at_target (0.05-0.00 with decay)
    │   ├── completion (one-time: reachReward)
    │   ├── global_sync (0.0-0.05 based on swarm)
    │   ├── grace_warning (-0.004)
    │   ├── abandon_penalty (-0.006 to -0.03)
    │   └── re_acquired (+0.08)
    │
    ├── [2] TARGET QUALITY REWARDS (lines 2710-2740)
    │   ├── target_quality (context-dependent)
    │   ├── proximity (teammate separation)
    │   ├── boundary_penalty (soft boundaries)
    │   └── obstacle_penalty (wall/obstacle avoidance)
    │
    ├── [3] AT-TARGET REWARDS (lines 2740-2810)
    │   ├── hold_base (0.4f * saturation)
    │   ├── hold_stability (-speed_penalty)
    │   ├── hold_precision (+center bonus)
    │   ├── velocity_matching (moving target tracking)
    │   └── (penalties relaxed by 25%-75% at target)
    │
    ├── [4] TRANSIT REWARDS (lines 2810-2890)
    │   ├── approach (+exponential near target)
    │   ├── drift_penalty (-0.08 to -0.15 when drifting away)
    │   ├── progress (+0.3 max when moving toward target)
    │   └── far_target_pursuit (+velocity bonus when far)
    │
    ├── [5] COLLISION & SAFETY REWARDS (lines 2890-2960)
    │   ├── collisions_app (CheckAndApplyCollisions return value)
    │   │   ├── impact zone: -1.0 (fatal collision)
    │   │   ├── danger zone: -0.05 to -0.4 (based on speed)
    │   │   ├── braking zone: -0.01 * excess²
    │   │   └── obstacle raycast: -0.02 * approach factor
    │   ├── idle_penalty (-0.002 when not moving far from target)
    │   ├── safety (aggregated: -0.25 to 0)
    │   └── altitude_penalty (based on UAV height)
    │
    ├── [6] SWARM COORDINATION REWARDS (lines 2960-3080)
    │   ├── empty_target_coverage (+0.12 to +0.57 for stabilized pioneers)
    │   ├── almost_full_coverage (from SwarmManager bonus)
    │   ├── swarm_jackpot (collective success reward)
    │   ├── alive (+1.0 survival reward, weight 0.01)
    │   ├── emergency_assignment (temporary bonus)
    │   ├── scheduled_bonus (temporary bonus)
    │   ├── voronoi_guidance/-compliance (2.0× in CTDE, 0.4× in CTCE)
    │   └── target_switch penalties/bonuses
    │       ├── bad_switch (-0.4 to -0.5)
    │       └── good_switch (+0.15 to +0.2)
    │
    ├── [7] SENSOR & NAVIGATION REWARDS (lines 3080-3175)
    │   ├── bearing (GPS heading accuracy: weight 0.02 if GPS valid)
    │   ├── communication (swarm formation: weight 0.05 if in formation)
    │   ├── obstacle_avoidance (raycast-based: weight 1.0 if obstacles near)
    │   └── urban_courage (0.4× multiplier below 16m altitude)
    │
    ├── ═══════════════════════════════════════════════════════
    ├── REWARD CALCULATION (END)
    ├── ═══════════════════════════════════════════════════════
    │
    ├── VALIDATION & NORMALIZATION (lines 3175-3280)
    │   ├── Check all NaN/Inf values
    │   ├── Aggregate with weights: finalStepReward
    │   ├── Temporal normalization
    │   │   ├── Dense rewards: /2
    │   │   ├── Terminal rewards: /20
    │   │   ├── Cooperative rewards: /5
    │   │   └── Default: /5
    │   ├── Clamp to [-2, 2] range
    │   └── AddReward(normalizedReward) → ML-Agents
    │
    ├── STATISTICS LOGGING (lines 3280-3300)
    ├── STATE UPDATE FOR NEXT STEP (lines 3300-3330)
    └── END OnActionReceived()
```

---

## Key Changes Made

### 1. ✅ REMOVED Duplicate Calls
**Before:**
```csharp
float bearingReward = CalculateGPSBearingReward();
float commReward = GetCommunicationRewardSafe();
float obstacleReward = CalculateObstacleAvoidance();  // ← Duplicate!

// ... later ...

rewardComponents["bearing"] = (CalculateGPSBearingReward(), 0.02f);  // ← DUPLICATE CALL!
rewardComponents["obstacle_avoidance"] = (CalculateObstacleAvoidance(), 1.0f);  // ← DUPLICATE!
```

**After:**
```csharp
// Calculate once (line ~2728)
float contextProximityReward = CalculateContextAwareProximityReward();
float boundaryPenalty = CalculateBoundaryReward();
float obstaclePenalty = CalculateObstacleAvoidance();

// ... later ...

// Reuse cached values (line ~3080)
rewardComponents["bearing"] = (bearingReward, hasGPS ? 0.02f : 0.0f);
rewardComponents["obstacle_avoidance"] = (obstaclePenalty, nearObstacles ? 1.0f : 0.1f);
```

### 2. ✅ FIXED Direct AddReward() Call
**Before (line 4811 - OUTSIDE OnActionReceived):**
```csharp
private float CheckAndApplyCollisions()
{
    if (distance < impactRadius && speed > 1.5f)
    {
        float hardHitPenalty = -1.0f;
        AddReward(hardHitPenalty);  // ❌ BYPASSES CENTRALIZED SYSTEM!
        sm.NotifyFatalCollision(this, hardHitPenalty);
        return hardHitPenalty;
    }
    // ...
}
```

**After (corrected):**
```csharp
private float CheckAndApplyCollisions()
{
    if (distance < impactRadius && speed > 1.5f)
    {
        float hardHitPenalty = -1.0f;
        // ✅ NO DIRECT AddReward - return value only
        // Penalty will be added to rewardComponents in OnActionReceived
        sm.NotifyFatalCollision(this, hardHitPenalty);
        return hardHitPenalty;
    }
    // ...
}
```

---

## Reward Component Dictionary Structure

All rewards stored as:
```csharp
Dictionary<string, (float value, float weight)> rewardComponents
```

### Example Components (40+ total)
| Component | Range | Weight | Frequency | Notes |
|-----------|-------|--------|-----------|-------|
| **mission_rewards** |
| progress | -0.3 to +0.6 | 1.5× | Dense (every step) | Distance-based delta |
| approach | 0 to +0.08 | 1.0× | Dense | Exponential near target |
| building_hold | 0.05 to +0.50 | 1.0× | Dense | Hold counter progress |
| completion | +3.0 | 1.0× | Terminal (1×/episode) | First-time hold completion |
| **safety_rewards** |
| collisions_app | -1.0 to 0 | 1.5× | Dense | Fatal, danger, braking, wall |
| boundary_penalty | -0.05 to 0 | 1.0× | Dense | Soft boundary repulsion |
| obstacle_avoidance | -0.5 to 0 | 1.0× | Dense | Wall/obstacle detection |
| **coordination_rewards** |
| voronoi_guidance | -0.3 to 0 | 2.0× | Dense | CTDE target guidance |
| swarm_jackpot | +10 to +50 | 1.0× | Terminal | Collective success |
| empty_target_coverage | 0 to +0.57 | 1.0× | Dense | Pioneer bonus |
| **sensor_rewards** |
| bearing | -0.01 to 0 | 0.02× | Dense | GPS heading alignment |
| communication | varies | 0.05× | Dense | Swarm formation |

---

## Flow Control: How Rewards Reach ML-Agents

```
1. OnActionReceived() called each step
2. All reward methods executed (CalculateXXX, GetXXX, CheckXXX)
3. Results stored in rewardComponents["key"] = (value, weight)
4. Validation pass: Check NaN/Inf
5. Aggregation: finalStepReward = Σ(value × weight)
6. Temporal normalization: dense/2, terminal/20, coop/5
7. Clamping: [-2, 2] range
8. SINGLE AddReward(normalizedReward) call
```

**No rewards leak outside this flow.**

---

## Verification Checklist

✅ **All reward calculations in OnActionReceived()** (lines 2625-3175)
✅ **Single AddReward() call** (line 3327)
✅ **No bypassing direct AddReward calls** (removed line 4811)
✅ **No duplicate method calls** (consolidated bearing, obstacle)
✅ **All rewards in rewardComponents dict** (40+ entries tracked)
✅ **Temporal normalization applied** (dense/terminal/coop categories)
✅ **Compilation successful** (no C# errors)

---

## Benefits of This Architecture

1. **Debuggability**: Print rewardComponents dict to see all active rewards
2. **Transparency**: Anyone can read OnActionReceived and see every reward
3. **Consistency**: Normalization applied uniformly to all components
4. **Flexibility**: Easy to add/remove/modify rewards without side effects
5. **Performance**: No hidden method calls, predictable execution order
6. **Testing**: Can mock rewardComponents for unit tests

---

## Helper Methods Still Used (For Code Reuse)

These methods are **called ONLY from OnActionReceived** and return values for the dict:

| Method | Called At Line | Returns |
|--------|----------------|---------|
| `CalculateProgressReward()` | 2865 | float (distance-based) |
| `CalculateContextAwareProximityReward()` | 2725 | float (teammate separation) |
| `CalculateBoundaryReward()` | 2731 | float (soft boundary) |
| `CalculateObstacleAvoidance()` | 2739 | float (wall/obstacle) |
| `CalculateGPSBearingReward()` | 3149 | float (heading alignment) |
| `GetCommunicationRewardSafe()` | 3150 | float (formation-based) |
| `CalculateVoronoiGuidanceReward()` | 3065 | float (target guidance) |
| `CalculateTargetQualityReward()` | 2716 | float (target load) |
| `CheckAndApplyCollisions()` | 2889 | float (all collision zones) |

These methods contain reusable logic but **do not call AddReward()** directly.

---

## Testing Recommendations

1. **Verify totalStepReward accumulation** - should be sum of all episode rewards
2. **Check reward component log every 200 steps** - watch for NaN/Inf
3. **Monitor normalized vs raw rewards** - should see consistent scaling
4. **Profile reward calculation time** - all 40+ components in OnActionReceived
5. **Test edge cases** - no target, null SM, invalid distances

---

## Future Improvements (Optional)

- [ ] Move calculation methods to separate `RewardCalculator` class
- [ ] Add weight tuning UI (live adjustment of component weights)
- [ ] Implement reward shaping curriculum (vary weights by episode)
- [ ] Add component-level masking (enable/disable per feature)
- [ ] Separate terminal vs dense reward pipelines

