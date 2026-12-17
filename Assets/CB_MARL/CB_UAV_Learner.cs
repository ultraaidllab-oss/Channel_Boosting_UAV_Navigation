using System.Collections.Generic;
using UnityEngine;
using Unity.MLAgents;
using Unity.MLAgents.Sensors;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Policies;

/// <summary>
/// CB_UAV_Learner: Drone agent for Channel-Boosted Multi-Agent RL (CB-MARL).
/// Step 1 & Step 2 Implementation:
///   1. Swarm-level synchronized episode resets (eliminates single-drone mid-episode teleportation).
///   2. 360-degree 72-ray LiDAR + velocity-aligned potential field in ComputeCollisionChannel().
///   3. Voronoi / load-balanced target acquisition via SwarmManager.
///   4. Deterministic 3-channel reward bridge in CollectObservations() (packs R_target, R_collision,
///      and R_formation into the final 3 slots [322, 323, 324] of each 325-dim observation frame).
/// </summary>
public class CB_UAV_Learner : PIEAS_UAV_LEARNER
{
    public const int CB_CHANNEL_SLOTS = 3;
    public const int CB_GLOBAL_STATE_SLOTS = 16;
    public const int DEFAULT_FRAME_OBS_SIZE = 325;

    // Static swarm registry for synchronized episode termination
    private static readonly List<CB_UAV_Learner> ActiveSwarmAgents = new List<CB_UAV_Learner>();
    private static int swarmCollisionCounter = 0;
    private static int lastSwarmResetFrame = -1;

    [Header("CB-MARL Reward Channels (Read-Only)")]
    [SerializeField] private float channelTargetReward = 0f;
    [SerializeField] private float channelCollisionReward = 0f;
    [SerializeField] private float channelFormationReward = 0f;

    // Latched per-step channel values transmitted to Python in CollectObservations()
    private float latchedTargetReward = 0f;
    private float latchedCollisionReward = 0f;
    private float latchedFormationReward = 0f;
    private float pendingCollisionEventPenalty = 0f;

    // Step 4 CTDE & Curriculum state
    private float currentVoronoiWeight = 0.0f;
    private float curriculumObstacleScale = 1.0f;
    private float curriculumSeparationScale = 1.0f;
    private float curriculumHoldRadius = 6.0f;
    private int curriculumHoldSteps = 10;
    private float lastPolicyTargetSwitchTime = -999f;
    private const float POLICY_SWITCH_COOLDOWN = 2.5f;

    // Public accessors for diagnostics & Python multi-head critic bridge
    public float RewardTarget => latchedTargetReward;
    public float RewardCollision => latchedCollisionReward;
    public float RewardFormation => latchedFormationReward;
    public float CurrentVoronoiGuidanceWeight => currentVoronoiWeight;
    public bool HasCompletedHoldThisEpisode => hasCompletedHoldThisEpisode;

    [Header("CB-MARL Configuration")]
    [Tooltip("If enabled, logs each channel separately to TensorBoard")]
    [SerializeField] private bool logChannelsToStats = true;
    [Tooltip("Embeds [R_target, R_collision, R_formation] into the last 3 slots of the observation vector for Python CB-Critic")]
    [SerializeField] private bool bridgeChannelsInObservation = true;
    [Tooltip("Maximum decision steps per synchronized swarm episode")]
    [SerializeField] private int maxEpisodeDecisionSteps = 200;
    [Tooltip("Swarm fraction required to complete target hold for early synchronized episode success")]
    [SerializeField] private float swarmSuccessFraction = 0.50f;
    [Tooltip("Maximum cumulative hard collisions across the swarm before synchronized reset")]
    [SerializeField] private int maxSwarmFatalCollisions = 8;

    private float cbPreviousDistance = float.MaxValue;
    private int cbHoldCounter = 0;
    private int cbEpisodeSteps = 0;
    private bool hasCompletedHoldThisEpisode = false;
    private float lastCollisionPenaltyTime = -999f;
    private const float COLLISION_PENALTY_COOLDOWN = 0.25f;

    private Vector3 initialSpawnPosition = Vector3.zero;
    private Quaternion initialSpawnRotation = Quaternion.identity;
    private bool hasSavedSpawn = false;
    private LidarSensor cbLidarSensor;
    private BehaviorParameters cachedBehaviorParams;

    private Vector3 currentLearnedAction = Vector3.zero;
    private bool hasLearnedAction = false;

    protected override void OnEnable()
    {
        base.OnEnable();
        if (!ActiveSwarmAgents.Contains(this))
        {
            ActiveSwarmAgents.Add(this);
        }
    }

    protected override void OnDisable()
    {
        ActiveSwarmAgents.Remove(this);
        base.OnDisable();
    }

    /// <summary>
    /// Ensure core UAV transform, Rigidbody, BehaviorParameters, and LIDAR references are never null.
    /// </summary>
    private void EnsureUAVReference()
    {
        if (UAV == null)
        {
            UAV = transform;
        }
        if (ObstacleLayer.value == 0)
        {
            ObstacleLayer = 256;
        }
        if (cbLidarSensor == null)
        {
            cbLidarSensor = GetComponent<LidarSensor>();
        }
        if (cachedBehaviorParams == null)
        {
            cachedBehaviorParams = GetComponent<BehaviorParameters>();
        }
    }

    /// <summary>
    /// Reads ML-Agents curriculum environment parameters (including Voronoi guidance fade 0.6 -> 0.0).
    /// When running standalone inference (communicator off), defaults voronoi_guidance_weight to 0.0
    /// so test-time target division is 100% decentralized and policy-driven.
    /// </summary>
    private void SyncCurriculumAndCTDEParameters()
    {
        if (Academy.IsInitialized && Academy.Instance.IsCommunicatorOn)
        {
            var envParams = Academy.Instance.EnvironmentParameters;
            float vg = envParams.GetWithDefault("voronoi_guidance_weight", -1f);
            if (vg < 0f)
            {
                vg = envParams.GetWithDefault("voronoi_guidance_weight_t1", 0.0f);
            }
            currentVoronoiWeight = Mathf.Clamp(vg, 0f, 1.0f);
            curriculumObstacleScale = Mathf.Clamp(envParams.GetWithDefault("obstacle_penalty_scale", 1.0f), 0.1f, 2.0f);
            curriculumSeparationScale = Mathf.Clamp(envParams.GetWithDefault("separation_penalty_scale", 1.0f), 0.1f, 2.0f);
            curriculumHoldRadius = Mathf.Clamp(
                envParams.GetWithDefault("hold_tolerance_radius", sm != null ? sm.agentSuccessRadius : 6.0f),
                2.0f,
                12.0f
            );
            curriculumHoldSteps = Mathf.Clamp(
                Mathf.RoundToInt(envParams.GetWithDefault("hold_duration_t1", 10.0f)),
                3,
                30
            );
        }
        else
        {
            // Pure decentralized execution at test/inference time: Voronoi crutch = 0.0
            currentVoronoiWeight = 0.0f;
            curriculumObstacleScale = 1.0f;
            curriculumSeparationScale = 1.0f;
            curriculumHoldRadius = sm != null ? sm.agentSuccessRadius : 6.0f;
            curriculumHoldSteps = 10;
        }

        // Sync with base class field so TestMetricsLoggerStandalone logs exact GuidanceWeightInUse()
        SetVoronoiGuidanceWeight(currentVoronoiWeight);
        SetIndividualHoldSteps(curriculumHoldSteps);
        SetAgentSeparationPenaltyScale(curriculumSeparationScale);
    }

    /// <summary>
    /// Acquires an initial target at episode start or follows Voronoi guidance only when
    /// currentVoronoiWeight > 0 during early curriculum training.
    /// When currentVoronoiWeight == 0 (final lesson & test inference), never overrides the policy's target choice.
    /// </summary>
    private void EnsureTargetAssigned()
    {
        if (sm == null)
        {
            sm = FindObjectOfType<SwarmManager>();
        }

        // In pure decentralized execution (voronoiWeight == 0), preserve the policy's chosen target
        if (CurrentTarget != null && currentVoronoiWeight <= 0.001f)
        {
            return;
        }

        if (sm != null && sm.allTargets != null && sm.allTargets.Count > 0)
        {
            // Only enforce SwarmManager/Voronoi continuous reassignment when scaffold weight > 0
            if (currentVoronoiWeight > 0.001f)
            {
                int assignedIdx = sm.GetUAVTarget(this);
                if (assignedIdx >= 0 && assignedIdx < sm.allTargets.Count && sm.allTargets[assignedIdx] != null)
                {
                    if (CurrentTarget != sm.allTargets[assignedIdx])
                    {
                        SetCurrentTarget(sm.allTargets[assignedIdx]);
                    }
                    return;
                }
            }

            if (CurrentTarget != null) return;

            // Initial episode spawn target initialization (distributed across targets)
            int targetCount = sm.allTargets.Count;
            int myOrder = Mathf.Max(0, ActiveSwarmAgents.IndexOf(this));
            int initIdx = myOrder % targetCount;
            if (sm.allTargets[initIdx] != null)
            {
                sm.AssignUAVToTarget(this, initIdx);
                SetCurrentTarget(sm.allTargets[initIdx]);
                return;
            }
        }

        if (CurrentTarget != null) return;

        // Direct scene fallback for GameObjects with Target tag
        GameObject[] sceneTargets = GameObject.FindGameObjectsWithTag("Target");
        if (sceneTargets != null && sceneTargets.Length > 0)
        {
            int myOrder = Mathf.Max(0, ActiveSwarmAgents.IndexOf(this));
            Transform chosen = sceneTargets[myOrder % sceneTargets.Length].transform;
            SetCurrentTarget(chosen);
        }
    }

    /// <summary>
    /// Step 4 Decentralized Target Selection:
    /// Uses the neural policy's discrete action branch (actionBuffers.DiscreteActions[0]) to select
    /// targets, blended with Voronoi scaffold only when currentVoronoiWeight > 0.
    /// At test time (currentVoronoiWeight == 0), target division is 100% policy-driven.
    /// </summary>
    private void ApplyDecentralizedOrGuidedTargetSelection(int policyDiscreteTargetIdx)
    {
        if (sm == null || sm.allTargets == null || sm.allTargets.Count == 0 || UAV == null) return;

        // Lock target if drone is actively inside capture zone building or maintaining hold
        if (CurrentTarget != null)
        {
            float distToCurr = Vector3.Distance(UAV.position, CurrentTarget.position);
            if (distToCurr < curriculumHoldRadius * 1.15f || cbHoldCounter > 0 || hasCompletedHoldThisEpisode)
            {
                return;
            }
        }

        if (Time.time - lastPolicyTargetSwitchTime < POLICY_SWITCH_COOLDOWN) return;

        int targetCount = sm.allTargets.Count;
        int chosenIdx = Mathf.Clamp(policyDiscreteTargetIdx, 0, targetCount - 1);

        // During early curriculum lessons (currentVoronoiWeight > 0), probabilistically assist with Voronoi
        if (currentVoronoiWeight > 0.001f)
        {
            float assistProb = Mathf.Clamp01(currentVoronoiWeight / 0.6f);
            int voronoiIdx = sm.GetUAVTarget(this);
            if (voronoiIdx >= 0 && voronoiIdx < targetCount && Random.value < assistProb)
            {
                chosenIdx = voronoiIdx;
            }
        }

        Transform chosenTransform = sm.GetTargetByIndex(chosenIdx);
        if (chosenTransform != null && chosenTransform != CurrentTarget)
        {
            lastPolicyTargetSwitchTime = Time.time;
            sm.AssignUAVToTarget(this, chosenIdx);
            SetCurrentTarget(chosenTransform);
        }
    }

    public override void Initialize()
    {
        EnsureUAVReference();
        if (!hasSavedSpawn && UAV != null)
        {
            initialSpawnPosition = UAV.position;
            initialSpawnRotation = UAV.rotation;
            hasSavedSpawn = true;
        }
        EnsureTargetAssigned();
        base.Initialize();
        Debug.Log($"[CB-MARL] Drone {name} initialized (UAV Transform: {UAV.name}).");
    }

    private void FixedUpdate()
    {
        EnsureUAVReference();
        EnsureTargetAssigned();

        // 1. Keep 72 LIDAR laser rays updated every physics step for 360-degree obstacle awareness
        if (cbLidarSensor != null)
        {
            cbLidarSensor.GetSensorData();
        }

        // 2. Continuous Physics Movement Driver
        Rigidbody agentRb = UAV.GetComponent<Rigidbody>();
        if (agentRb != null)
        {
            Vector3 desiredDir;
            if (hasLearnedAction && currentLearnedAction.sqrMagnitude > 0.001f)
            {
                desiredDir = UAV.TransformDirection(currentLearnedAction.normalized);
            }
            else
            {
                desiredDir = UAV.forward;
            }

            // Modulate speed smoothly when entering target capture zone
            float flightSpeed = 10.0f;
            if (CurrentTarget != null)
            {
                float dist = Vector3.Distance(UAV.position, CurrentTarget.position);
                if (dist < 8.0f)
                {
                    flightSpeed = Mathf.Lerp(2.5f, 10.0f, dist / 8.0f);
                }
            }

            Vector3 targetVelocity = desiredDir * flightSpeed;
            agentRb.linearVelocity = Vector3.Lerp(agentRb.linearVelocity, targetVelocity, Time.fixedDeltaTime * 6.0f);

            // Smooth heading rotation toward horizontal velocity
            Vector3 horizontalVel = new Vector3(agentRb.linearVelocity.x, 0f, agentRb.linearVelocity.z);
            if (horizontalVel.sqrMagnitude > 0.1f)
            {
                Quaternion targetRot = Quaternion.LookRotation(horizontalVel.normalized, Vector3.up);
                UAV.rotation = Quaternion.Slerp(UAV.rotation, targetRot, Time.fixedDeltaTime * 6.0f);
            }

            // Altitude & arena boundary soft containment (prevents single-drone despawn)
            Vector3 pos = UAV.position;
            float clampedY = Mathf.Clamp(pos.y, minAltitude, maxAltitude);
            if (Mathf.Abs(pos.y - clampedY) > 0.1f)
            {
                pos.y = clampedY;
            }

            Vector2 horizPos = new Vector2(pos.x, pos.z);
            float maxArenaRadius = EnvironmentRadius * 0.98f;
            if (horizPos.magnitude > maxArenaRadius && maxArenaRadius > 1f)
            {
                Vector2 clampedHoriz = horizPos.normalized * maxArenaRadius;
                pos.x = clampedHoriz.x;
                pos.z = clampedHoriz.y;
                // Damp outward radial velocity
                Vector3 radialDir = new Vector3(horizPos.x, 0f, horizPos.y).normalized;
                float outwardSpeed = Vector3.Dot(agentRb.linearVelocity, radialDir);
                if (outwardSpeed > 0f)
                {
                    agentRb.linearVelocity -= radialDir * outwardSpeed;
                }
            }

            UAV.position = pos;
        }
    }

    public override void OnEpisodeBegin()
    {
        EnsureUAVReference();
        base.OnEpisodeBegin();

        if (Time.frameCount != lastSwarmResetFrame)
        {
            swarmCollisionCounter = 0;
        }

        // Reposition drone to starting spawn location cleanly
        if (hasSavedSpawn && UAV != null)
        {
            UAV.position = initialSpawnPosition;
            UAV.rotation = initialSpawnRotation;

            Rigidbody rb = UAV.GetComponent<Rigidbody>();
            if (rb != null)
            {
                rb.linearVelocity = Vector3.zero;
                rb.angularVelocity = Vector3.zero;
            }
        }

        SyncCurriculumAndCTDEParameters();
        SetCurrentTarget(null);
        EnsureTargetAssigned();
        channelTargetReward = 0f;
        channelCollisionReward = 0f;
        channelFormationReward = 0f;
        latchedTargetReward = 0f;
        latchedCollisionReward = 0f;
        latchedFormationReward = 0f;
        pendingCollisionEventPenalty = 0f;

        cbPreviousDistance = float.MaxValue;
        cbHoldCounter = 0;
        cbEpisodeSteps = 0;
        hasCompletedHoldThisEpisode = false;
        hasLearnedAction = false;
        currentLearnedAction = Vector3.zero;
    }

    private int GetExpectedObservationSize()
    {
        if (cachedBehaviorParams != null && cachedBehaviorParams.BrainParameters != null)
        {
            int sz = cachedBehaviorParams.BrainParameters.VectorObservationSize;
            if (sz > CB_CHANNEL_SLOTS + CB_GLOBAL_STATE_SLOTS) return sz;
        }
        return DEFAULT_FRAME_OBS_SIZE;
    }

    /// <summary>
    /// Step 4 Asymmetric CTDE:
    /// Packs 16 Centralized Global Swarm State features into slots [306..321] for the Python
    /// Centralized Critic (which are masked to 0.0 inside the Decentralized Actor), followed
    /// by the 3 decoupled reward channels [R_target, R_collision, R_formation] in slots [322..324].
    /// </summary>
    public override void CollectObservations(VectorSensor sensor)
    {
        EnsureUAVReference();
        EnsureTargetAssigned();
        base.CollectObservations(sensor);

        if (sensor == null || !bridgeChannelsInObservation) return;

        int expectedSize = GetExpectedObservationSize();
        int targetPreChannelCount = expectedSize - CB_CHANNEL_SLOTS;
        int globalStateStartIdx = targetPreChannelCount - CB_GLOBAL_STATE_SLOTS;
        int currentCount = GetObservations().Count;

        // 1. Pad local observation region up to index 306 (globalStateStartIdx)
        for (int i = currentCount; i < globalStateStartIdx; i++)
        {
            sensor.AddObservation(0f);
        }

        // 2. Pack 16 Centralized Global Swarm State features into slots [306..321]
        if (GetObservations().Count <= globalStateStartIdx)
        {
            AddCentralizedCriticGlobalState(sensor);
        }
        else
        {
            for (int i = GetObservations().Count; i < targetPreChannelCount; i++)
            {
                sensor.AddObservation(0f);
            }
        }

        // 3. Pack the 3 decoupled step channel rewards into the final 3 slots [322..324]
        if (GetObservations().Count <= targetPreChannelCount)
        {
            sensor.AddObservation(latchedTargetReward);
            sensor.AddObservation(latchedCollisionReward);
            sensor.AddObservation(latchedFormationReward);
        }

        // Clear latched step values after transmission to Python
        latchedTargetReward = 0f;
        latchedCollisionReward = 0f;
        latchedFormationReward = 0f;
    }

    /// <summary>
    /// Adds exactly 16 global swarm state features (slots [306..321]) used exclusively by
    /// the Centralized Channel-Boosted Critic during training (masked out of the Actor).
    /// </summary>
    private void AddCentralizedCriticGlobalState(VectorSensor sensor)
    {
        int totalAgents = Mathf.Max(1, ActiveSwarmAgents.Count);
        int targetCount = (sm != null && sm.allTargets != null) ? sm.allTargets.Count : 0;
        int idealLoad = Mathf.Max(1, Mathf.CeilToInt(totalAgents / (float)Mathf.Max(1, targetCount)));

        // Slots 0..3 (306..309): Global target load ratio for up to 4 targets
        // Slots 4..7 (310..313): Global target capture/proximity ratio for up to 4 targets
        for (int t = 0; t < 4; t++)
        {
            if (sm != null && t < targetCount && sm.allTargets[t] != null)
            {
                int load = sm.GetUAVCountForTarget(t);
                sensor.AddObservation(Mathf.Clamp01(load / (float)(idealLoad * 2)));
            }
            else
            {
                sensor.AddObservation(0f);
            }
        }

        for (int t = 0; t < 4; t++)
        {
            if (sm != null && t < targetCount && sm.allTargets[t] != null)
            {
                Transform tgt = sm.allTargets[t];
                int holdingOnTarget = 0;
                for (int i = 0; i < ActiveSwarmAgents.Count; i++)
                {
                    var ag = ActiveSwarmAgents[i];
                    if (ag != null && ag.UAV != null && Vector3.Distance(ag.UAV.position, tgt.position) <= curriculumHoldRadius)
                    {
                        holdingOnTarget++;
                    }
                }
                sensor.AddObservation(Mathf.Clamp01(holdingOnTarget / (float)idealLoad));
            }
            else
            {
                sensor.AddObservation(0f);
            }
        }

        // Slots 8..10 (314..316): Global swarm centroid normalized (x, y, z)
        // Slots 11..13 (317..319): Global swarm mean velocity normalized (vx, vy, vz)
        Vector3 centroid = Vector3.zero;
        Vector3 meanVel = Vector3.zero;
        int validCount = 0;
        int heldCount = 0;
        float minInterDist = SafeDistance * 2.0f;

        for (int i = 0; i < ActiveSwarmAgents.Count; i++)
        {
            var ag = ActiveSwarmAgents[i];
            if (ag == null || ag.UAV == null) continue;
            validCount++;
            centroid += ag.UAV.position;
            if (ag.hasCompletedHoldThisEpisode) heldCount++;

            Rigidbody agRb = ag.UAV.GetComponent<Rigidbody>();
            if (agRb != null) meanVel += agRb.linearVelocity;

            if (ag != this && UAV != null)
            {
                float d = Vector3.Distance(UAV.position, ag.UAV.position);
                if (d < minInterDist) minInterDist = d;
            }
        }

        if (validCount > 0)
        {
            centroid /= validCount;
            meanVel /= validCount;
        }

        float envRad = Mathf.Max(1.0f, EnvironmentRadius);
        sensor.AddObservation(Mathf.Clamp(centroid.x / envRad, -1f, 1f));
        sensor.AddObservation(Mathf.Clamp(centroid.y / Mathf.Max(1f, maxAltitude), 0f, 1f));
        sensor.AddObservation(Mathf.Clamp(centroid.z / envRad, -1f, 1f));

        sensor.AddObservation(Mathf.Clamp(meanVel.x / 10.0f, -1f, 1f));
        sensor.AddObservation(Mathf.Clamp(meanVel.y / 10.0f, -1f, 1f));
        sensor.AddObservation(Mathf.Clamp(meanVel.z / 10.0f, -1f, 1f));

        // Slot 14 (320): Global swarm hold completion fraction
        sensor.AddObservation(Mathf.Clamp01(heldCount / (float)totalAgents));

        // Slot 15 (321): Normalized minimum inter-UAV distance + current Voronoi guidance weight
        sensor.AddObservation(Mathf.Clamp01(minInterDist / Mathf.Max(1.0f, SafeDistance * 2.0f)));
    }

    /// <summary>
    /// Autonomous heuristic navigation fallback for local testing in Unity without Python.
    /// </summary>
    public override void Heuristic(in ActionBuffers actionsOut)
    {
        EnsureTargetAssigned();
        var continuous = actionsOut.ContinuousActions;
        if (CurrentTarget != null && UAV != null)
        {
            Vector3 worldDir = (CurrentTarget.position - UAV.position).normalized;
            Vector3 localDir = UAV.InverseTransformDirection(worldDir);
            continuous[0] = Mathf.Clamp(localDir.x, -1f, 1f);
            continuous[1] = Mathf.Clamp(localDir.y, -1f, 1f);
            continuous[2] = Mathf.Clamp(localDir.z, -1f, 1f);
        }
        else
        {
            continuous[0] = Random.Range(-0.5f, 0.5f);
            continuous[1] = Random.Range(-0.1f, 0.1f);
            continuous[2] = Random.Range(0.4f, 1.0f);
        }

        var discrete = actionsOut.DiscreteActions;
        if (discrete.Length > 0)
        {
            int myOrder = Mathf.Max(0, ActiveSwarmAgents.IndexOf(this));
            int targetCount = (sm != null && sm.allTargets != null && sm.allTargets.Count > 0) ? sm.allTargets.Count : 3;
            discrete[0] = myOrder % targetCount;
        }
    }

    public override void OnActionReceived(ActionBuffers actionBuffers)
    {
        EnsureUAVReference();
        SyncCurriculumAndCTDEParameters();
        EnsureTargetAssigned();

        cbEpisodeSteps++;

        // Step 4 Decentralized Target Selection via discrete action branch 0
        var discrete = actionBuffers.DiscreteActions;
        if (discrete.Length > 0)
        {
            ApplyDecentralizedOrGuidedTargetSelection(discrete[0]);
        }

        // Register continuous 3D flight velocity actions from neural network or heuristic
        var continuous = actionBuffers.ContinuousActions;
        currentLearnedAction = new Vector3(continuous[0], continuous[1], continuous[2]);
        hasLearnedAction = true;

        // ════════════════════════════════════════════════════════════════════
        // CB-MARL: COMPUTE THE 3 DISTINCT REWARD CHANNELS
        // ════════════════════════════════════════════════════════════════════
        channelTargetReward = ComputeTargetChannel();
        channelCollisionReward = ComputeCollisionChannel() * curriculumObstacleScale;
        channelFormationReward = ComputeFormationChannel() * curriculumSeparationScale;

        // Individual Target Hold Completion Milestone (awarded once per episode per drone;
        // drone continues loitering at target rather than resetting alone mid-episode)
        if (cbHoldCounter >= curriculumHoldSteps && !hasCompletedHoldThisEpisode)
        {
            hasCompletedHoldThisEpisode = true;
            channelTargetReward += 10.0f;
            if (Academy.IsInitialized)
            {
                Academy.Instance.StatsRecorder.Add("cb/mission_success", 1.0f);
                Academy.Instance.StatsRecorder.Add("training/target_reached", 1.0f);
            }
        }

        // Accumulate into latched channel registers for the Python bridge
        latchedTargetReward += channelTargetReward;
        latchedCollisionReward += channelCollisionReward;
        latchedFormationReward += channelFormationReward;

        // Feed composite scalar to ML-Agents extrinsic buffer (kept equal to sum of channels)
        float compositeReward = channelTargetReward + channelCollisionReward + channelFormationReward;
        AddReward(compositeReward);

        // Log each channel to TensorBoard for monitoring
        if (logChannelsToStats && Academy.IsInitialized && StepCount % 20 == 0)
        {
            var stats = Academy.Instance.StatsRecorder;
            stats.Add("cb/reward_target", channelTargetReward);
            stats.Add("cb/reward_collision", channelCollisionReward);
            stats.Add("cb/reward_formation", channelFormationReward);
            stats.Add("cb/reward_composite", compositeReward);
        }

        // ════════════════════════════════════════════════════════════════════
        // SYNCHRONIZED SWARM-LEVEL EPISODE TERMINATION (STEP 1)
        // ════════════════════════════════════════════════════════════════════
        CheckSynchronizedSwarmTermination();
    }

    /// <summary>
    /// Evaluates swarm-wide completion, collision limit, or timeout and terminates all
    /// 16 UAV episodes simultaneously to preserve multi-agent temporal alignment.
    /// </summary>
    private void CheckSynchronizedSwarmTermination()
    {
        if (Time.frameCount == lastSwarmResetFrame) return;

        int totalAgents = ActiveSwarmAgents.Count;
        if (totalAgents == 0) return;

        int heldAgents = 0;
        for (int i = 0; i < totalAgents; i++)
        {
            var agent = ActiveSwarmAgents[i];
            if (agent != null && agent.hasCompletedHoldThisEpisode)
            {
                heldAgents++;
            }
        }

        float heldFraction = heldAgents / (float)totalAgents;

        // 1. Swarm-Wide Coordinated Capture Success
        if (heldFraction >= swarmSuccessFraction)
        {
            if (Academy.IsInitialized)
            {
                Academy.Instance.StatsRecorder.Add("cb/swarm_episode_success", 1.0f);
                Academy.Instance.StatsRecorder.Add("cb/swarm_held_fraction", heldFraction);
            }
            TriggerSwarmEpisodeReset("swarm_success", collectiveBonus: 2.0f);
            return;
        }

        // 2. Swarm-Wide Fatal Collision Threshold Exceeded
        if (swarmCollisionCounter >= maxSwarmFatalCollisions)
        {
            if (Academy.IsInitialized)
            {
                Academy.Instance.StatsRecorder.Add("cb/swarm_episode_success", 0.0f);
                Academy.Instance.StatsRecorder.Add("cb/swarm_collision_reset", 1.0f);
            }
            TriggerSwarmEpisodeReset("swarm_max_collisions", collectiveBonus: 0f);
            return;
        }

        // 3. Synchronized Episode Horizon Timeout
        if (cbEpisodeSteps >= maxEpisodeDecisionSteps)
        {
            if (Academy.IsInitialized)
            {
                Academy.Instance.StatsRecorder.Add("cb/swarm_episode_success", 0.0f);
                Academy.Instance.StatsRecorder.Add("cb/swarm_held_fraction", heldFraction);
            }
            TriggerSwarmEpisodeReset("swarm_timeout", collectiveBonus: 0f);
        }
    }

    private static void TriggerSwarmEpisodeReset(string reason, float collectiveBonus)
    {
        lastSwarmResetFrame = Time.frameCount;
        swarmCollisionCounter = 0;

        for (int i = 0; i < ActiveSwarmAgents.Count; i++)
        {
            var agent = ActiveSwarmAgents[i];
            if (agent == null || !agent.gameObject.activeInHierarchy) continue;

            if (collectiveBonus > 0f && agent.hasCompletedHoldThisEpisode)
            {
                agent.latchedFormationReward += collectiveBonus;
                agent.AddReward(collectiveBonus);
            }

            agent.EndEpisode();
        }
    }

    /// <summary>
    /// Handles physical collision events with obstacles and peer drones without desynchronizing single agents.
    /// </summary>
    private void OnCollisionEnter(Collision collision)
    {
        if (collision == null) return;

        // Grace period: allow 3 decision steps for initial spawn stabilization
        if (cbEpisodeSteps < 3) return;

        // Debounce repeated physics contact callbacks within the same decision window
        if (Time.time - lastCollisionPenaltyTime < COLLISION_PENALTY_COOLDOWN) return;

        // Obstacle collision
        if (((1 << collision.gameObject.layer) & ObstacleLayer) != 0 || collision.gameObject.CompareTag("Obstacle"))
        {
            lastCollisionPenaltyTime = Time.time;
            pendingCollisionEventPenalty -= 3.0f;
            swarmCollisionCounter++;

            if (sm != null)
            {
                sm.NotifyFatalCollision(this, -3.0f);
            }

            if (Academy.IsInitialized)
            {
                Academy.Instance.StatsRecorder.Add("cb/collision_obstacle", 1.0f);
            }
            return;
        }

        // Peer drone collision
        PIEAS_UAV otherUAV = collision.gameObject.GetComponentInParent<PIEAS_UAV>();
        if (otherUAV != null && otherUAV != this)
        {
            lastCollisionPenaltyTime = Time.time;
            pendingCollisionEventPenalty -= 2.0f;
            swarmCollisionCounter++;

            if (Academy.IsInitialized)
            {
                Academy.Instance.StatsRecorder.Add("cb/collision_drone", 1.0f);
            }
        }
    }

    /// <summary>
    /// Channel 1: Target Navigation & Hold Value (V_target)
    /// </summary>
    private float ComputeTargetChannel()
    {
        if (CurrentTarget == null || UAV == null) return 0f;

        float targetScore = 0f;
        float currentDist = Vector3.Distance(UAV.position, CurrentTarget.position);
        float reachRadius = sm != null ? sm.agentSuccessRadius : 6.0f;

        // Progress delta toward target (Lipschitz-clamped potential difference)
        if (cbPreviousDistance < float.MaxValue && cbPreviousDistance > 0.001f)
        {
            float progressDelta = cbPreviousDistance - currentDist;
            targetScore += Mathf.Clamp(progressDelta * 1.5f, -0.5f, 0.5f);
        }
        cbPreviousDistance = currentDist;

        // At-target hold reward
        if (currentDist < reachRadius)
        {
            cbHoldCounter++;
            targetScore += 0.20f;
            if (cbHoldCounter == 10)
            {
                targetScore += 0.50f; // Hold threshold bonus
            }
        }
        else
        {
            cbHoldCounter = Mathf.Max(0, cbHoldCounter - 1);
            // Smooth approach shaping within 2x reach radius
            float approachFactor = Mathf.Clamp01((2f * reachRadius - currentDist) / reachRadius);
            targetScore += approachFactor * 0.08f;
        }

        return targetScore;
    }

    /// <summary>
    /// Channel 2: Collision Risk & Safety Value (V_collision)
    /// Uses full 360-degree 72-ray LidarSensor + velocity-aligned ray hazard + physical collision events.
    /// </summary>
    private float ComputeCollisionChannel()
    {
        if (UAV == null) return 0f;

        float collisionPenalty = pendingCollisionEventPenalty;
        pendingCollisionEventPenalty = 0f;

        const float HAZARD_HORIZON = 6.0f;
        float minObstacleDist = HAZARD_HORIZON;
        float directionalHazard = 0f;

        // 1. Full 360-degree 72-beam LiDAR evaluation
        if (cbLidarSensor != null)
        {
            float[] normDistances = cbLidarSensor.GetSensorData();
            float lidarRange = Mathf.Max(1.0f, cbLidarSensor.range);
            Rigidbody agentRb = UAV.GetComponent<Rigidbody>();
            Vector3 moveDir = (agentRb != null && agentRb.linearVelocity.sqrMagnitude > 0.25f)
                ? agentRb.linearVelocity.normalized
                : UAV.forward;

            if (normDistances != null && normDistances.Length > 0)
            {
                int rayCount = normDistances.Length;
                for (int i = 0; i < rayCount; i++)
                {
                    float worldDist = normDistances[i] * lidarRange;
                    if (worldDist < minObstacleDist)
                    {
                        minObstacleDist = worldDist;
                    }

                    if (worldDist < HAZARD_HORIZON)
                    {
                        float angle = i * (360f / rayCount);
                        Vector3 rayDir = Quaternion.Euler(0f, angle, 0f) * UAV.forward;
                        float velAlignment = Mathf.Max(0f, Vector3.Dot(moveDir, rayDir));
                        float rayProximity = 1.0f - (worldDist / HAZARD_HORIZON);
                        directionalHazard = Mathf.Max(directionalHazard, rayProximity * (0.5f + 0.5f * velAlignment));
                    }
                }
            }
        }

        // 2. Supplemental 3D forward SphereCast for vertical/overhanging building geometry
        RaycastHit hit;
        int maskToUse = ObstacleMask != 0 ? ObstacleMask : ObstacleLayer;
        if (Physics.SphereCast(UAV.position, 0.5f, UAV.forward, out hit, HAZARD_HORIZON, maskToUse))
        {
            if (hit.distance < minObstacleDist)
            {
                minObstacleDist = hit.distance;
            }
            float forwardProximity = 1.0f - (hit.distance / HAZARD_HORIZON);
            directionalHazard = Mathf.Max(directionalHazard, forwardProximity);
        }

        if (minObstacleDist < HAZARD_HORIZON)
        {
            float omniFactor = 1.0f - (minObstacleDist / HAZARD_HORIZON);
            float combinedHazard = 0.5f * omniFactor + 0.5f * directionalHazard;
            collisionPenalty -= combinedHazard * 0.25f;
        }

        // 3. Arena boundary soft potential field & out-of-bounds penalty
        float distFromCenter = new Vector2(UAV.position.x, UAV.position.z).magnitude;
        if (distFromCenter > EnvironmentRadius * 0.85f)
        {
            float excess = (distFromCenter - EnvironmentRadius * 0.85f) / (EnvironmentRadius * 0.15f);
            collisionPenalty -= Mathf.Clamp01(excess) * 0.20f;

            if (distFromCenter > EnvironmentRadius * 0.95f)
            {
                collisionPenalty -= 1.0f;
                if (Academy.IsInitialized)
                {
                    Academy.Instance.StatsRecorder.Add("cb/out_of_bounds", 1.0f);
                }
            }
        }

        return collisionPenalty;
    }

    /// <summary>
    /// Channel 3: Swarm Cohesion, Inter-Agent Separation & Voronoi Load-Balancing Value (V_formation)
    /// </summary>
    private float ComputeFormationChannel()
    {
        if (UAV == null || sm == null || sm.allUAVs == null) return 0f;

        float formationScore = 0f;
        int inCommRangeCount = 0;
        float safeBubble = Mathf.Max(1.0f, SafeDistance);

        foreach (var peer in sm.allUAVs)
        {
            if (peer == null || peer == this || peer.UAV == null) continue;

            float distToPeer = Vector3.Distance(UAV.position, peer.UAV.position);

            // Inter-agent safe separation penalty (repulsive bubble)
            if (distToPeer < safeBubble)
            {
                float proximityPenalty = -0.15f * (1.0f - (distToPeer / safeBubble));
                formationScore += proximityPenalty;
            }

            // Communication graph connectivity maintenance
            if (distToPeer <= CommunicationRadius)
            {
                inCommRangeCount++;
            }
        }

        if (inCommRangeCount > 0)
        {
            formationScore += 0.05f;
        }

        // Voronoi / target load-balancing bonus (rewards balanced distribution across targets)
        if (sm.allTargets != null && sm.allTargets.Count > 0 && CurrentTarget != null)
        {
            int targetIdx = sm.GetTargetIndex(CurrentTarget);
            if (targetIdx >= 0)
            {
                int assignedLoad = sm.GetUAVCountForTarget(targetIdx);
                int idealLoad = Mathf.CeilToInt(sm.allUAVs.Count / (float)sm.allTargets.Count);
                if (assignedLoad <= idealLoad + 1)
                {
                    formationScore += 0.03f;
                }
            }
        }

        return formationScore;
    }
}
