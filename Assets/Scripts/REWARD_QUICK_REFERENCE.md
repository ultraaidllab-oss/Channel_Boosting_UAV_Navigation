# Quick Reference: Reward System Structure

## Single Source of Truth: OnActionReceived() (Line 2313-3330)

### The Reward Flow (Simplified)

```
START OnActionReceived()
  │
  ├─ Validate state & apply movement
  │
  ├─ Calculate ALL rewards & store in dictionary:
  │   rewardComponents["component_name"] = (value, weight)
  │
  ├─ Aggregate final reward:
  │   finalStepReward = Σ(value × weight)
  │
  ├─ Normalize temporally:
  │   normalizedReward = finalStepReward / temporal_scale
  │
  └─ Send to ML-Agents:
     AddReward(normalizedReward)  ← ONLY PLACE REWARDS GIVEN
```

---

## Where Rewards Are Added (Line References)

| Section | Lines | Components |
|---------|-------|-----------|
| Success State | 2625-2710 | building_hold, staying_at_target, completion, global_sync, grace_warning, abandon_penalty, re_acquired |
| Target Quality | 2710-2740 | target_quality, proximity, boundary_penalty, obstacle_penalty |
| At-Target Bonuses | 2740-2810 | hold_base, hold_stability, hold_precision, velocity_matching |
| Transit Rewards | 2810-2890 | approach, drift_penalty, progress, far_target_pursuit |
| Collision & Safety | 2890-2960 | collisions_app, idle_penalty, safety, altitude_penalty |
| Swarm Coordination | 2960-3080 | empty_target_coverage, almost_full_coverage, swarm_jackpot, alive, emergency_assignment, scheduled_bonus, voronoi_guidance, target_switch (good/bad) |
| Sensor Navigation | 3080-3175 | bearing, communication, obstacle_avoidance |
| **Aggregation & Dispatch** | **3175-3330** | **All rewards normalized & sent to ML-Agents** |

---

## Key Variables & Where They're Used

### Input Dictionary (Read-Only):
```csharp
Dictionary<string, (float value, float weight)> rewardComponents
  // Key examples:
  rewardComponents["progress"] = (0.1f, 1.5f)
  rewardComponents["collision"] = (-0.5f, 1.0f)
  // Access: component.Value.value = reward value
  //         component.Value.weight = scaling weight
```

### Output to ML-Agents (Line 3327):
```csharp
AddReward(normalizedReward);  // Only place rewards given!
```

---

## How to Add a New Reward Component

1. **Choose a section** (Success, Safety, Coordination, etc.)
2. **Calculate the value**:
   ```csharp
   float myNewReward = SomeCalculation();
   ```
3. **Add to dictionary** (anywhere before line 3175):
   ```csharp
   rewardComponents["my_new_reward"] = (myNewReward, weight);
   ```
4. **Choose weight appropriately**:
   - Dense rewards (every step): 1.0× to 2.0×
   - Terminal rewards (rare): 0.01× to 0.1× (will be /20'd)
   - Cooperative rewards: 0.5× to 1.5× (will be /5'd)

---

## How to Modify an Existing Reward

1. **Search for component name** in OnActionReceived (Ctrl+F)
2. **Find the line**: `rewardComponents["component_name"] = ...`
3. **Change value or weight** directly
4. **No other changes needed** - normalization handles it

Example: Increase progress reward weight from 1.5× to 2.0×
```csharp
// OLD:
rewardComponents["progress"] = (progressReward, 1.5f);

// NEW:
rewardComponents["progress"] = (progressReward, 2.0f);
```

---

## Debugging Tips

### Print All Rewards (Add to OnActionReceived ~line 3170):
```csharp
if (StepCount % 100 == 0)
{
    Debug.Log($"=== Step {StepCount} Reward Components ===");
    foreach (var kv in rewardComponents)
    {
        float weighted = kv.Value.value * kv.Value.weight;
        Debug.Log($"{kv.Key}: {kv.Value.value:F3} × {kv.Value.weight:F2} = {weighted:F3}");
    }
    Debug.Log($"Final: {finalStepReward:F3} → Normalized: {normalizedReward:F3}");
}
```

### Check Specific Component:
```csharp
if (rewardComponents.ContainsKey("progress"))
{
    var (value, weight) = rewardComponents["progress"];
    Debug.Log($"Progress: {value:F3} (weight {weight:F2})");
}
```

### Validate No NaN/Inf:
```csharp
// Already done at line 3175-3182, but can verify:
foreach (var kv in rewardComponents)
{
    if (float.IsNaN(kv.Value.value) || float.IsInfinity(kv.Value.value))
    {
        Debug.LogError($"INVALID REWARD: {kv.Key} = {kv.Value.value}");
    }
}
```

---

## Common Issues & Fixes

### Issue: Reward seems too high/low
→ **Check temporal normalization** (line 3200-3225): Is it in dense/terminal/coop category?

### Issue: Component doesn't appear in logs
→ **Check weight is >0.01**: Weights < 0.001 might be ignored in logging

### Issue: Reward calculation feels wrong
→ **Check rewardComponents dict** before aggregation (line 3175): Print dictionary before final sum

### Issue: Agent learning unstable
→ **Check normalization range** (line 3227): Should be [-2, 2], if wider check weights

---

## Summary

✅ **All rewards** stored in `rewardComponents` dictionary (lines 2625-3175)
✅ **Single aggregation** of all components (line 3227)
✅ **Single normalization** temporal scaling (lines 3200-3225)
✅ **Single dispatch** to ML-Agents (line 3327)
✅ **No hidden AddReward() calls** - everything transparent

**Result:** Complete control, complete visibility, complete auditability.

