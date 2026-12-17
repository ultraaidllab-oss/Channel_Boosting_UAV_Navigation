using System.Collections.Generic;
using System.Linq;
using UnityEngine;

/// <summary>
/// Advanced Voronoi-based target assignment system for dynamic multi-agent scenarios.
/// FIXED VERSION: Ensures all agents get assignments through enhanced fallback mechanism.
/// </summary>
public class VoronoiTargetAssignment : MonoBehaviour
{
    [Header("Voronoi Configuration")]
    [SerializeField] public bool enableVoronoi = true;
    [SerializeField] private bool enableContinuousUpdate = true;
    [SerializeField] private float updateFrequency = 5.0f;
    [SerializeField] private bool visualizePartitions = true;
    [SerializeField] private float switchCooldown = 10.0f;          // Min 3 sec between switches
    [SerializeField] private float hysteresisThreshold = 0.5f;     // Must be 50% better to switch (was 0.35)

    [Header("Dynamic Hysteresis")]
    [SerializeField] private float baseHysteresisThreshold = 0.35f;        // Increased to prevent flickering (was 0.25f)
    [SerializeField] private float minHysteresisThreshold = 0.10f;         // Aggressive switching
    [SerializeField] private float maxHysteresisThreshold = 0.60f;         // Conservative switching
    [SerializeField] private bool enableContextualHysteresis = true;


    [Header("Load Balancing")]
    [SerializeField] private float capacityWeight = 0.5f;      // Reduced - less penalty for capacity
    [SerializeField] private float distanceWeight = 5.0f;      // Increased - stronger distance preference
    [SerializeField] private float velocityWeight = 0.5f;
    [SerializeField] private float neighborWeight = 0.5f;

    [Header("Dynamic Target Handling")]
    [SerializeField] private bool predictTargetMovement = true;
    [SerializeField] private float predictionHorizon = 3.0f;
    [SerializeField] private bool useInterceptionPoint = true;

    [Header("Fallback Configuration")]
    [SerializeField] private bool enableSmartFallback = true;
    [SerializeField] private bool allowMultipleAgentsPerTarget = true; // Allow multiple agents on same target as fallback
    [SerializeField] private int maxAgentsPerTarget = 3; // Maximum agents per target in fallback mode

    [Header("Unified Weights (Policy-Independent)")]
    [SerializeField] private PolicyWeights unifiedWeights;

    [Header("Obstacle-Aware Distance (city grid)")]
    [SerializeField] private bool obstacleAwareDistance = true;
    [Tooltip("Cost added per building crossed on the straight-line path to a target. " +
             "Represents the street-grid detour required to route around it.")]
    [SerializeField] private float obstructionPenaltyPerBuilding = 8f;
    [SerializeField] private LayerMask ObstacleMask;   // assign the same layer used in PIEAS_UAV_LEARNER

    // Internal state
    private Dictionary<PIEAS_UAV, VoronoiCell> voronoiCells = new Dictionary<PIEAS_UAV, VoronoiCell>();
    private Dictionary<PIEAS_UAV, float> lastAssignmentTime = new Dictionary<PIEAS_UAV, float>();
    private Dictionary<PIEAS_UAV, int> currentAssignments = new Dictionary<PIEAS_UAV, int>();

    // ✅ NEW: Track which assignments came from fallback
    private HashSet<PIEAS_UAV> fallbackAssignedAgents = new HashSet<PIEAS_UAV>();

    private float lastUpdateTime = 0f;

    // Cache for performance
    private Vector3[] predictedTargetPositions;
    private SwarmManager swarmManager;

    // false = partitioning only refreshes the recommendation (currentAssignments),
    // it does NOT change any UAV's actual target.
    private bool applyAssignments = true;

    // Initialization flag
    private bool isInitialized = false;
    // Line 54 - Change to:
    [SerializeField] bool allowForcedAssignment = true;  // ← Enable and expose in Inspector

    [System.Serializable]
    public struct PolicyWeights
    {
        public float distanceWeight;
        public float capacityWeight;
        public float velocityWeight;
        public float explorationBonus;
    }

    public class VoronoiCell
    {
        public PIEAS_UAV agent;
        public List<Transform> responsibleTargets = new List<Transform>();
        public Vector3 cellCenter;
        public float cellRadius;
        public Dictionary<Transform, float> targetScores = new Dictionary<Transform, float>();
    }

    void Awake()
    {
        voronoiCells = new Dictionary<PIEAS_UAV, VoronoiCell>();
        lastAssignmentTime = new Dictionary<PIEAS_UAV, float>();
        currentAssignments = new Dictionary<PIEAS_UAV, int>();
        fallbackAssignedAgents = new HashSet<PIEAS_UAV>();

        // Find SwarmManager immediately in Awake
        swarmManager = GetComponent<SwarmManager>();

        if (swarmManager == null)
        {
            swarmManager = FindObjectOfType<SwarmManager>();
        }

        if (swarmManager != null)
        {
            Debug.Log("[Voronoi] SwarmManager reference acquired in Awake");
        }
        else
        {
            Debug.LogError("[Voronoi] CRITICAL: SwarmManager not found in Awake!");
        }

        InitializePolicyWeights();

        Debug.Log("[Voronoi] Data structures initialized in Awake");
    }

    void Start()
    {
        if (swarmManager == null)
        {
            Debug.LogError("[Voronoi] SwarmManager still null in Start!");
            enabled = false;
            return;
        }

        isInitialized = true;
        Debug.Log("[Voronoi] Initialization complete");
    }


    void InitializePolicyWeights()
    {
        if (unifiedWeights.distanceWeight == 0 && unifiedWeights.capacityWeight == 0)
        {
            unifiedWeights = new PolicyWeights
            {
                distanceWeight = distanceWeight,
                capacityWeight = capacityWeight,
                velocityWeight = velocityWeight,
                explorationBonus = 0.1f
            };
        }
    }

    void FixedUpdate()
    {
        if (!enableVoronoi || !isInitialized) return;
        // Only run Voronoi ONCE at episode start
        if (!enableContinuousUpdate) return; 

        /*if (Time.time - lastUpdateTime >= updateFrequency)
        {
            VoronoiPartitioning();
            lastUpdateTime = Time.time;
        }*/
        if (Time.time - lastUpdateTime >= updateFrequency)
        {
            applyAssignments = false;   // periodic runs only refresh the recommendation
            VoronoiPartitioning();
            applyAssignments = true;
            lastUpdateTime = Time.time;
        }

    }

    /// <summary>
    /// Main Voronoi partitioning update - computes optimal assignments
    /// </summary>
    public void VoronoiPartitioning()
    {
        // Enhanced null checks with early return
        if (swarmManager == null)
        {
            Debug.LogWarning("[Voronoi] VoronoiPartitioning called but SwarmManager is null");
            return;
        }

        if (swarmManager.allUAVs == null || swarmManager.allTargets == null)
        {
            //Debug.LogWarning("[Voronoi] UAVs or Targets list is null");
            return;
        }

        if (swarmManager.allUAVs.Count == 0 || swarmManager.allTargets.Count == 0)
        {
            // Silent return during initialization phase
            return;
        }

        // Clear fallback tracking for new partitioning
        fallbackAssignedAgents.Clear();
        // Now safe to proceed
        if (predictTargetMovement)
        {
            PredictTargetPositions();
        }

        ComputeVoronoiCells();
        AssignTargetsToAgents();

        // ✅ NEW: Ensure all agents have assignments
        EnsureAllAgentsAssigned();
    }

    void PredictTargetPositions()
    {
        int targetCount = swarmManager.allTargets.Count;
        if (predictedTargetPositions == null || predictedTargetPositions.Length != targetCount)
        {
            predictedTargetPositions = new Vector3[targetCount];
        }

        for (int i = 0; i < targetCount; i++)
        {
            Transform target = swarmManager.allTargets[i];
            if (target == null) continue;

            /*var randomizer = target.GetComponent<TargetPositionRandomizer>();  // know exact position of target
            if (randomizer != null)
            {
                Vector3 currentVel = (randomizer.targetDestination - target.position).normalized
                                   * randomizer.moveSpeed;
                predictedTargetPositions[i] = target.position + currentVel * predictionHorizon;
            }
            else
            {   // Static target
                predictedTargetPositions[i] = target.position;
            }*/
            // Constant-velocity prediction from the target's observed velocity (no route knowledge)
            var sensors = target.GetComponent<MovingTargetWithSensors>();
            if (sensors != null)
            {
                Vector3 observedVel = sensors.GetTargetVelocity();
                predictedTargetPositions[i] = target.position + observedVel * predictionHorizon;
            }
            else
            {   // Static target
                predictedTargetPositions[i] = target.position;
            }

        }
    }
    void ComputeVoronoiCells()
    {
        voronoiCells.Clear();

        // ═══════════════════════════════════════════════════════════════
        // PASS 1: Compute all cells and scores FIRST
        // ═══════════════════════════════════════════════════════════════
        foreach (var agent in swarmManager.allUAVs)
        {
            if (agent == null || agent.UAV == null) continue;

            VoronoiCell cell = new VoronoiCell
            {
                agent = agent,
                cellCenter = agent.UAV.position
            };

            for (int i = 0; i < swarmManager.allTargets.Count; i++)
            {
                Transform target = swarmManager.allTargets[i];
                if (target == null) continue;

                Vector3 targetPos = predictTargetMovement ? predictedTargetPositions[i] : target.position;
                float score = ComputeVoronoiScore(agent, target, targetPos, i);
                cell.targetScores[target] = score;
            }

            // ✅ DON'T call DetermineResponsibleTargets yet!
            voronoiCells[agent] = cell;
        }

        // ═══════════════════════════════════════════════════════════════
        // PASS 2: Now determine responsible targets (all cells exist)
        // ═══════════════════════════════════════════════════════════════
        foreach (var kvp in voronoiCells)
        {
            DetermineResponsibleTargets(kvp.Value);
        }
    }

    /*void ComputeVoronoiCells()
    {
        voronoiCells.Clear();

        foreach (var agent in swarmManager.allUAVs)
        {
            if (agent == null || agent.UAV == null) continue;

            VoronoiCell cell = new VoronoiCell
            {
                agent = agent,
                cellCenter = agent.UAV.position
            };

            for (int i = 0; i < swarmManager.allTargets.Count; i++)
            {
                Transform target = swarmManager.allTargets[i];
                if (target == null) continue;

                Vector3 targetPos = predictTargetMovement ? predictedTargetPositions[i] : target.position;
                float score = ComputeVoronoiScore(agent, target, targetPos, i);
                cell.targetScores[target] = score;
            }

            DetermineResponsibleTargets(cell);
            voronoiCells[agent] = cell;
        }
    }*/


    float ComputeVoronoiScore(PIEAS_UAV agent, Transform target, Vector3 targetPos, int targetIndex)
    {
        if (agent == null || agent.UAV == null) return float.MaxValue;

        float distance = Vector3.Distance(agent.UAV.position, targetPos);
        PolicyWeights weights = GetPolicyWeights(agent);
        //float distanceScore = distance * weights.distanceWeight;

        // Obstacle-aware distance correction for the dense city grid.
        // Straight-line distance understates true cost when buildings block
        // the path; count buildings crossed and inflate the distance cost.
        float obstructionPenalty = 0f;
        if (obstacleAwareDistance)
        {
            Vector3 seg = targetPos - agent.UAV.position;
            float segLen = seg.magnitude;
            if (segLen > 0.1f)
            {
                RaycastHit[] hits = Physics.RaycastAll(
                    agent.UAV.position, seg.normalized, segLen, ObstacleMask);
                obstructionPenalty = hits.Length * obstructionPenaltyPerBuilding;
                
            }
        }
        
        float distanceScore = distance * weights.distanceWeight + obstructionPenalty;

        int currentLoad = swarmManager.GetUAVCountForTarget(targetIndex);
        int capacity = swarmManager.GetTargetCapacity(targetIndex);
        float loadRatio = (float)currentLoad / Mathf.Max(1, capacity);
        float capacityPenalty = Mathf.Exp(loadRatio) * weights.capacityWeight * 10f;

        /*float velocityPenalty = 0f;
        if (predictTargetMovement)
        {
            var randomizer = target.GetComponent<TargetPositionRandomizer>();
            if (randomizer != null)
            {
                Vector3 targetVel = (randomizer.targetDestination - target.position).normalized
                                  * randomizer.moveSpeed;
                Vector3 agentVel = agent.UAV.GetComponent<Rigidbody>()?.linearVelocity ?? Vector3.zero;
                float alignment = Vector3.Dot(agentVel.normalized, targetVel.normalized);
                velocityPenalty = (1f - alignment) * weights.velocityWeight * 5f;
            }
        }*/

        float velocityPenalty = 0f;
        if (predictTargetMovement)
        {
            var sensors = target.GetComponent<MovingTargetWithSensors>();
            if (sensors != null)
            {
                Vector3 targetVel = sensors.GetTargetVelocity();          // observed, not planned
                if (targetVel.sqrMagnitude > 0.01f)                        // skip if target is (nearly) still
                {
                    Vector3 agentVel = agent.UAV.GetComponent<Rigidbody>()?.linearVelocity ?? Vector3.zero;
                    float alignment = Vector3.Dot(agentVel.normalized, targetVel.normalized);
                    velocityPenalty = (1f - alignment) * weights.velocityWeight * 5f;
                }
            }
        }

        float neighborPenalty = 0f;
        foreach (var otherAgent in swarmManager.allUAVs)
        {
            if (otherAgent == agent || otherAgent == null) continue;
            if (otherAgent.UAV == null) continue;   // guard against mid-destroy NRE

            int otherTarget = swarmManager.GetUAVTarget(otherAgent);
            if (otherTarget == targetIndex)
            {
                float dist = Vector3.Distance(agent.UAV.position, otherAgent.UAV.position);
                neighborPenalty += Mathf.Exp(-dist / 10f) * neighborWeight;
            }
        }

        float explorationBonus = 0f;
        if (currentLoad == 0)
        {
            explorationBonus = -weights.explorationBonus * 20f;
        }

        float totalScore = distanceScore + capacityPenalty + velocityPenalty + neighborPenalty + explorationBonus;
        return totalScore; // KEEP THIS - lower = better
    }

    void DetermineResponsibleTargets(VoronoiCell cell)
    {
        cell.responsibleTargets.Clear();

        foreach (var kvp in cell.targetScores)
        {
            Transform target = kvp.Key;
            float myScore = kvp.Value;

            bool isBestAgent = true;
            foreach (var otherAgent in swarmManager.allUAVs)
            {
                if (otherAgent == cell.agent || otherAgent == null) continue;

                if (voronoiCells.TryGetValue(otherAgent, out VoronoiCell otherCell))
                {
                    if (otherCell.targetScores.TryGetValue(target, out float otherScore))
                    {
                        if (otherScore < myScore)
                        {
                            isBestAgent = false;
                            break;
                        }
                    }
                }
            }

            if (isBestAgent)
            {
                cell.responsibleTargets.Add(target);
            }
        }
    }
    private float GetContextualHysteresisThreshold(PIEAS_UAV agent, float currentScore, float bestScore)
    {
        if (!enableContextualHysteresis)
            return hysteresisThreshold;

        float dynamicThreshold = baseHysteresisThreshold;

        // Factor 1: Agent's hold progress (prevent disruption)
        var learner = agent.GetComponent<PIEAS_UAV_LEARNER>();
        if (learner != null)
        {
            int holdCounter = learner.GetHoldCounter();
            int holdSteps = learner.individualHoldSteps; // Access via public property
            bool isAtTarget = learner.IsCurrentlyAtTarget();

            if (isAtTarget && holdCounter > 0)
            {
                // Higher hysteresis when building hold progress
                float holdProgress = Mathf.Clamp01(holdCounter / (float)holdSteps);
                dynamicThreshold += holdProgress * 0.3f; // Up to +30% for hold protection
            }
        }

        // Factor 2: Load balancing urgency
        int currentTargetIdx = swarmManager.GetUAVTarget(agent);
        if (currentTargetIdx >= 0)
        {
            int currentLoad = swarmManager.GetUAVCountForTarget(currentTargetIdx);
            int capacity = swarmManager.GetTargetCapacity(currentTargetIdx);
            float loadRatio = (float)currentLoad / capacity;

            if (loadRatio > 1.5f) // Overcrowded
            {
                dynamicThreshold -= 0.2f; // Reduce hysteresis to encourage leaving
            }
            else if (loadRatio < 0.5f) // Underutilized  
            {
                dynamicThreshold += 0.15f; // Increase hysteresis to encourage staying
            }
        }

        // Factor 3: Score improvement magnitude
        float improvementRatio = (currentScore - bestScore) / currentScore;
        if (improvementRatio > 0.4f) // Major improvement available
        {
            dynamicThreshold -= 0.15f; // Make switching easier
        }

        // Factor 4: Recent switching history (prevent oscillation)
        if (lastAssignmentTime.TryGetValue(agent, out float lastSwitchTime))
        {
            float timeSinceSwitch = Time.time - lastSwitchTime;
            if (timeSinceSwitch < 20f) // Recently switched
            {
                dynamicThreshold += 0.2f; // Increase hysteresis
            }
        }

        return Mathf.Clamp(dynamicThreshold, minHysteresisThreshold, maxHysteresisThreshold);
    }




    void AssignTargetsToAgents()
    {
        // Track loads as we assign
        Dictionary<int, int> targetLoads = new Dictionary<int, int>();
        for (int i = 0; i < swarmManager.allTargets.Count; i++)
        {
            targetLoads[i] = 0;  // Start fresh for this assignment round
        }

        // Each agent picks their personal best (with load awareness)
        foreach (var kvp in voronoiCells)
        {
            PIEAS_UAV agent = kvp.Key;
            VoronoiCell cell = kvp.Value;

            if (agent == null || cell.targetScores.Count == 0) continue;

            // Find best target FOR THIS AGENT considering current loads
            int bestTargetIdx = -1;
            float bestScore = float.MaxValue;

            foreach (var scoreKvp in cell.targetScores)
            {
                int targetIdx = swarmManager.GetTargetIndex(scoreKvp.Key);
                if (targetIdx < 0) continue;

                float baseScore = scoreKvp.Value;
                int currentLoad = targetLoads[targetIdx];

                // Strong load penalty
                float loadPenalty = (currentLoad == 0) ? -500f : currentLoad * 100f;
                float adjustedScore = baseScore + loadPenalty;

                if (adjustedScore < bestScore)
                {
                    bestScore = adjustedScore;
                    bestTargetIdx = targetIdx;
                }
            }

            if (bestTargetIdx >= 0)
            {
                // Assign and update load tracking
                //swarmManager.AssignUAVToTarget(agent, bestTargetIdx);
                //swarmManager.UpdateUAVTargetTracking(agent, bestTargetIdx);
                CommitAssignment(agent, bestTargetIdx);
                CommitTracking(agent, bestTargetIdx);
                currentAssignments[agent] = bestTargetIdx;
                targetLoads[bestTargetIdx]++;  // Increment for next agent's calculation
            }
        }
    }



    /*void AssignTargetsToAgents()
    {
        foreach (var kvp in voronoiCells)
        {
            PIEAS_UAV agent = kvp.Key;
            VoronoiCell cell = kvp.Value;

            if (agent == null) continue;

            // ✅ MODIFIED: Don't skip agents with no responsible targets yet - handle in fallback
            if (cell.responsibleTargets.Count == 0)
            {
                continue; // Will be handled by EnsureAllAgentsAssigned()
            }

            int currentTargetIndex = swarmManager.GetUAVTarget(agent);
            Transform currentTarget = currentTargetIndex >= 0
                ? swarmManager.GetTargetByIndex(currentTargetIndex)
                : null;

            Transform bestTarget = cell.responsibleTargets
                .OrderBy(t => cell.targetScores[t])
                .FirstOrDefault();

            if (bestTarget == null) continue;

            int bestTargetIndex = swarmManager.GetTargetIndex(bestTarget);
            if (bestTargetIndex < 0) continue;

            bool shouldSwitch = false;

            if (currentTarget == null)
            {
                shouldSwitch = true;
            }
            else if (currentTarget != bestTarget)
            {
                // Check cooldown
                if (!lastAssignmentTime.TryGetValue(agent, out float lastTime) ||
                    Time.time - lastTime >= switchCooldown)
                {
                    float currentScore = cell.targetScores.ContainsKey(currentTarget)
                        ? cell.targetScores[currentTarget]
                        : float.MaxValue;
                    float bestScore = cell.targetScores[bestTarget];

                    // ✅ HYSTERESIS: New target must be significantly better
                    if (bestScore < currentScore * (1f - hysteresisThreshold))
                    {
                        shouldSwitch = true;

                        // ✅ LOG SWITCH for analysis
                        //Debug.Log($"[Voronoi] {agent.name} switching: Target {currentTargetIndex}→{bestTargetIndex} " +
                        // $"(score improved {currentScore:F2}→{bestScore:F2})");
                    }
                }
            }

            if (shouldSwitch)
            {
                swarmManager.AssignUAVToTarget(agent, bestTargetIndex);

                // ✅ ADD THIS: Update tracking
                swarmManager.UpdateUAVTargetTracking(agent, bestTargetIndex);

                lastAssignmentTime[agent] = Time.time;
                currentAssignments[agent] = bestTargetIndex;

                if (visualizePartitions)
                {
                    Debug.DrawLine(agent.UAV.position, bestTarget.position,
                                    GetColorForTarget(bestTargetIndex), updateFrequency);
                }
            }
        }
    }*/

    /// <summary>
    /// ✅ NEW METHOD: Ensures all agents have target assignments through intelligent fallback
    /// This is called after the primary Voronoi assignment to handle edge cases
    /// </summary>
    private void EnsureAllAgentsAssigned()
    {
        List<PIEAS_UAV> unassignedAgents = new List<PIEAS_UAV>();

        // Identify agents without assignments
        foreach (var kvp in voronoiCells)
        {
            PIEAS_UAV agent = kvp.Key;
            int currentAssignment = swarmManager.GetUAVTarget(agent);

            if (currentAssignment < 0)
            {
                unassignedAgents.Add(agent);
            }
        }

        if (unassignedAgents.Count == 0)
        {
            // All agents have assignments - success!
            return;
        }

        Debug.LogWarning($"[Voronoi] {unassignedAgents.Count} agents without assignment, applying fallback...");

        if (enableSmartFallback)
        {
            // Smart fallback: Assign based on best available score
            AssignUnassignedAgentsSmartly(unassignedAgents);
        }
        else
        {
            // Simple fallback: Assign to nearest target
            AssignUnassignedAgentsToNearest(unassignedAgents);
        }

        // Verify all agents are now assigned
        int stillUnassigned = 0;
        foreach (var agent in unassignedAgents)
        {
            if (swarmManager.GetUAVTarget(agent) < 0)
            {
                stillUnassigned++;
                Debug.LogError($"[Voronoi] {agent.name} STILL unassigned after fallback!");
            }
        }

        if (stillUnassigned == 0)
        {
            //Debug.Log($"[Voronoi] ✅ All {unassignedAgents.Count} previously unassigned agents now have targets");
        }
    }



 /// <summary>
/// Find the best target considering load balance
/// </summary>





    /// <summary>
    /// Find the best target considering load balance
    /// </summary>
    private int FindBestTargetByLoad(PIEAS_UAV agent, Dictionary<int, int> targetLoads, int idealLoad)
    {
        if (swarmManager == null || swarmManager.allTargets.Count == 0 || agent.UAV == null)
            return -1;

        int bestIdx = -1;
        float bestScore = float.MaxValue;

        for (int i = 0; i < swarmManager.allTargets.Count; i++)
        {
            Transform target = swarmManager.allTargets[i];
            if (target == null) continue;

            float dist = Vector3.Distance(agent.UAV.position, target.position);
            int load = targetLoads[i];

            // Score = distance + load penalty
            float loadPenalty = 0f;
            if (load == 0)
                loadPenalty = -500f;  // Strong bonus for empty
            else
                loadPenalty = load * 100f;  // Penalty for each agent

            float score = dist + loadPenalty;

            if (score < bestScore)
            {
                bestScore = score;
                bestIdx = i;
            }
        }

        return bestIdx;
    }

    /// <summary>
    /// Find the target with the lowest load
    /// </summary>
    private int FindEmptiestTarget(Dictionary<int, int> targetLoads)
    {
        int emptiestIdx = -1;
        int minLoad = int.MaxValue;

        foreach (var kvp in targetLoads)
        {
            if (kvp.Value < minLoad)
            {
                minLoad = kvp.Value;
                emptiestIdx = kvp.Key;
            }
        }

        return emptiestIdx;
    }

    /// <summary>
    /// ✅ NEW: Redistribute agents if any targets are empty
    /// </summary>
    private void EnsureFullCoverage(Dictionary<int, int> targetLoads)
    {
        // Find empty targets
        List<int> emptyTargets = targetLoads.Where(kvp => kvp.Value == 0).Select(kvp => kvp.Key).ToList();

        if (emptyTargets.Count == 0) return;  // All covered

        // Find overcrowded targets (more than ideal)
        int totalAgents = swarmManager.allUAVs.Count;
        int totalTargets = swarmManager.allTargets.Count;
        int idealLoad = Mathf.CeilToInt((float)totalAgents / totalTargets);

        List<int> overcrowdedTargets = targetLoads
            .Where(kvp => kvp.Value > idealLoad)
            .OrderByDescending(kvp => kvp.Value)
            .Select(kvp => kvp.Key)
            .ToList();

        if (overcrowdedTargets.Count == 0) return;  // Can't redistribute

        Debug.Log($"[Voronoi] Redistributing: {emptyTargets.Count} empty, {overcrowdedTargets.Count} overcrowded");

        foreach (int emptyTargetIdx in emptyTargets)
        {
            if (overcrowdedTargets.Count == 0) break;

            int sourceTargetIdx = overcrowdedTargets[0];

            // Find an agent from the overcrowded target that is closest to the empty target
            PIEAS_UAV agentToMove = null;
            float minDist = float.MaxValue;

            foreach (var agent in swarmManager.allUAVs)
            {
                int agentTarget = swarmManager.GetUAVTarget(agent);
                if (agentTarget != sourceTargetIdx) continue;

                float dist = Vector3.Distance(agent.UAV.position, swarmManager.allTargets[emptyTargetIdx].position);
                if (dist < minDist)
                {
                    minDist = dist;
                    agentToMove = agent;
                }
            }

            if (agentToMove != null)
            {
                // Reassign this agent to the empty target
                //swarmManager.AssignUAVToTarget(agentToMove, emptyTargetIdx);
                //swarmManager.UpdateUAVTargetTracking(agentToMove, emptyTargetIdx);
                CommitAssignment(agentToMove, emptyTargetIdx);
                CommitTracking(agentToMove, emptyTargetIdx);
                currentAssignments[agentToMove] = emptyTargetIdx;
                lastAssignmentTime[agentToMove] = Time.time;

                targetLoads[sourceTargetIdx]--;
                targetLoads[emptyTargetIdx]++;

                Debug.Log($"[Voronoi] REDISTRIBUTED {agentToMove.name}: T{sourceTargetIdx} → T{emptyTargetIdx}");

                // Update overcrowded list
                if (targetLoads[sourceTargetIdx] <= idealLoad)
                {
                    overcrowdedTargets.RemoveAt(0);
                }
            }
        }
    }

    /// <summary>
    /// ✅ IMPROVED: Smart fallback with LOAD-AWARE assignment
    /// Prioritizes empty targets to ensure full coverage
    /// </summary>
    private void AssignUnassignedAgentsSmartly(List<PIEAS_UAV> unassignedAgents)
    {
        // Count current assignments per target
        Dictionary<int, int> targetLoads = new Dictionary<int, int>();
        for (int i = 0; i < swarmManager.allTargets.Count; i++)
        {
            targetLoads[i] = swarmManager.GetUAVCountForTarget(i);
        }

        // Calculate ideal load per target
        int totalAgents = swarmManager.allUAVs.Count;
        int totalTargets = swarmManager.allTargets.Count;
        int idealLoad = Mathf.CeilToInt((float)totalAgents / totalTargets);

        // Sort unassigned agents by their best score (prioritize those closer to targets)
        var sortedAgents = unassignedAgents
            .Select(agent => new {
                agent = agent,
                bestScore = voronoiCells.ContainsKey(agent) && voronoiCells[agent].targetScores.Count > 0
                    ? voronoiCells[agent].targetScores.Min(kvp => kvp.Value)
                    : float.MaxValue
            })
            .OrderBy(x => x.bestScore)
            .ToList();

        foreach (var agentInfo in sortedAgents)
        {
            PIEAS_UAV agent = agentInfo.agent;

            if (!voronoiCells.ContainsKey(agent) || voronoiCells[agent].targetScores.Count == 0)
            {
                // No scores available - assign to emptiest target first, then nearest
                int bestIdx = FindBestTargetByLoad(agent, targetLoads, idealLoad);
                if (bestIdx >= 0)
                {
                    //swarmManager.AssignUAVToTarget(agent, bestIdx);
                    //swarmManager.UpdateUAVTargetTracking(agent, bestIdx);
                    CommitAssignment(agent, bestIdx);
                    CommitTracking(agent, bestIdx);
                    targetLoads[bestIdx]++;
                    lastAssignmentTime[agent] = Time.time;
                    currentAssignments[agent] = bestIdx;
                    fallbackAssignedAgents.Add(agent);
                    Debug.Log($"[Voronoi Fallback] {agent.name} → Target {bestIdx} (load-aware nearest)");
                }
                continue;
            }

            VoronoiCell cell = voronoiCells[agent];

            // ═══════════════════════════════════════════════════════════════
            // LOAD-AWARE TARGET SELECTION
            // ═══════════════════════════════════════════════════════════════
            Transform bestTarget = null;
            int bestTargetIndex = -1;
            float bestAdjustedScore = float.MaxValue;

            foreach (var kvp in cell.targetScores)
            {
                Transform target = kvp.Key;
                float baseScore = kvp.Value;
                int targetIdx = swarmManager.GetTargetIndex(target);
                if (targetIdx < 0) continue;

                int currentLoad = targetLoads[targetIdx];
                int capacity = swarmManager.GetTargetCapacity(targetIdx);

                // ═══════════════════════════════════════════════════════════
                // KEY: Calculate load-adjusted score
                // ═══════════════════════════════════════════════════════════
                float loadPenalty = 0f;

                if (currentLoad == 0)
                {
                    // EMPTY TARGET: Very strong bonus (negative penalty)
                    loadPenalty = -500f;
                }
                else if (currentLoad < idealLoad)
                {
                    // Under-loaded: Small bonus
                    loadPenalty = -50f * (idealLoad - currentLoad);
                }
                else if (currentLoad >= idealLoad)
                {
                    // At or over ideal: Increasing penalty
                    loadPenalty = 100f * (currentLoad - idealLoad + 1);
                }

                // Extra penalty if over capacity
                if (currentLoad >= capacity)
                {
                    loadPenalty += 200f;
                }

                // Extra penalty if over max agents per target
                if (allowMultipleAgentsPerTarget && currentLoad >= maxAgentsPerTarget)
                {
                    loadPenalty += 500f;
                }

                float adjustedScore = baseScore + loadPenalty;

                if (adjustedScore < bestAdjustedScore)
                {
                    bestAdjustedScore = adjustedScore;
                    bestTarget = target;
                    bestTargetIndex = targetIdx;
                }
            }

            // If still no target found, allow forced assignment
            if (allowForcedAssignment && bestTargetIndex < 0 && cell.targetScores.Count > 0)
            {
                // Find emptiest target as last resort
                int emptiestIdx = FindEmptiestTarget(targetLoads);
                if (emptiestIdx >= 0)
                {
                    bestTargetIndex = emptiestIdx;
                    bestTarget = swarmManager.allTargets[emptiestIdx];
                    Debug.LogWarning($"[Voronoi Fallback] {agent.name} → Target {bestTargetIndex} (forced to emptiest)");
                }
            }

            if (bestTargetIndex >= 0)
            {
                //swarmManager.AssignUAVToTarget(agent, bestTargetIndex);
                //swarmManager.UpdateUAVTargetTracking(agent, bestTargetIndex);
                CommitAssignment(agent, bestTargetIndex);
                CommitTracking(agent, bestTargetIndex);
                targetLoads[bestTargetIndex]++;
                lastAssignmentTime[agent] = Time.time;
                currentAssignments[agent] = bestTargetIndex;
                fallbackAssignedAgents.Add(agent);

                Debug.Log($"[Voronoi Fallback] {agent.name} → Target {bestTargetIndex} (load:{targetLoads[bestTargetIndex]}, score:{bestAdjustedScore:F1})");
            }
        }

        // ═══════════════════════════════════════════════════════════════
        // FINAL CHECK: Ensure no empty targets if we have enough agents
        // ═══════════════════════════════════════════════════════════════
        EnsureFullCoverage(targetLoads);
    }
    /// <summary>
    /// Smart fallback: Assigns unassigned agents based on their best scores
    /// Respects capacity limits but allows overflow if necessary
    /// </summary>
    /*private void AssignUnassignedAgentsSmartly(List<PIEAS_UAV> unassignedAgents)
    {
        // Count current assignments per target
        Dictionary<int, int> targetLoads = new Dictionary<int, int>();
        for (int i = 0; i < swarmManager.allTargets.Count; i++)
        {
            targetLoads[i] = swarmManager.GetUAVCountForTarget(i);
        }

        // Sort unassigned agents by their best score (prioritize those closer to targets)
        var sortedAgents = unassignedAgents
            .Select(agent => new {
                agent = agent,
                bestScore = voronoiCells.ContainsKey(agent) && voronoiCells[agent].targetScores.Count > 0
                    ? voronoiCells[agent].targetScores.Min(kvp => kvp.Value)
                    : float.MaxValue
            })
            .OrderBy(x => x.bestScore)
            .ToList();

        foreach (var agentInfo in sortedAgents)
        {
            PIEAS_UAV agent = agentInfo.agent;

            if (!voronoiCells.ContainsKey(agent) || voronoiCells[agent].targetScores.Count == 0)
            {
                // No scores available - assign to nearest
                int nearestIdx = FindNearestTargetIndex(agent);
                if (nearestIdx >= 0)
                {
                    swarmManager.AssignUAVToTarget(agent, nearestIdx);
                    swarmManager.UpdateUAVTargetTracking(agent, nearestIdx);
                    targetLoads[nearestIdx]++;
                    fallbackAssignedAgents.Add(agent); // ✅ Track fallback assignment
                    Debug.Log($"[Voronoi Fallback] {agent.name} → Target {nearestIdx} (nearest)");
                }
                continue;
            }

            VoronoiCell cell = voronoiCells[agent];

            // Find best available target considering capacity
            Transform bestTarget = null;
            int bestTargetIndex = -1;
            float bestScore = float.MaxValue;

            foreach (var kvp in cell.targetScores.OrderBy(x => x.Value))
            {
                int targetIdx = swarmManager.GetTargetIndex(kvp.Key);
                if (targetIdx < 0) continue;

                int currentLoad = targetLoads[targetIdx];
                int capacity = swarmManager.GetTargetCapacity(targetIdx);

                // Allow assignment if within capacity OR if multiple agents per target is allowed
                if (allowMultipleAgentsPerTarget || currentLoad < capacity)
                {
                    // If multiple agents allowed, check max limit
                    if (allowMultipleAgentsPerTarget && currentLoad >= maxAgentsPerTarget)
                    {
                        continue; // Skip this target, too many already assigned
                    }

                    bestTarget = kvp.Key;
                    bestTargetIndex = targetIdx;
                    bestScore = kvp.Value;
                    break;
                }
            }

            // Try second-best / third-best targets before forcing
            foreach (var kvp in cell.targetScores.OrderBy(x => x.Value).Skip(1))
            {
                int targetIdx = swarmManager.GetTargetIndex(kvp.Key);
                if (targetIdx < 0) continue;

                int currentLoad = targetLoads[targetIdx];
                int capacity = swarmManager.GetTargetCapacity(targetIdx);

                if (currentLoad < capacity)
                {
                    bestTarget = kvp.Key;
                    bestTargetIndex = targetIdx;
                    bestScore = kvp.Value;
                    break;
                }
            }



            // If still no target found, allow forced assignment ONLY if enabled
            if (allowForcedAssignment && bestTargetIndex < 0 && cell.targetScores.Count > 0)
            {
                var bestKvp = cell.targetScores.OrderBy(x => x.Value).First();
                bestTarget = bestKvp.Key;
                bestTargetIndex = swarmManager.GetTargetIndex(bestTarget);
                bestScore = bestKvp.Value;

                Debug.LogWarning($"[Voronoi Fallback] {agent.name} → Target {bestTargetIndex} (forced, over capacity)");
            }

            if (bestTargetIndex >= 0)
            {
                swarmManager.AssignUAVToTarget(agent, bestTargetIndex);
                swarmManager.UpdateUAVTargetTracking(agent, bestTargetIndex);
                targetLoads[bestTargetIndex]++;
                lastAssignmentTime[agent] = Time.time;
                currentAssignments[agent] = bestTargetIndex;
                fallbackAssignedAgents.Add(agent); // ✅ Track fallback assignment

                //Debug.Log($"[Voronoi Fallback] {agent.name} → Target {bestTargetIndex} (score: {bestScore:F2})");
            }
        }
    }*/

    /// <summary>
    /// Simple fallback: Assigns unassigned agents to their nearest target
    /// </summary>
    private void AssignUnassignedAgentsToNearest(List<PIEAS_UAV> unassignedAgents)
    {
        foreach (var agent in unassignedAgents)
        {
            int nearestIdx = FindNearestTargetIndex(agent);

            if (nearestIdx >= 0)
            {
                //swarmManager.AssignUAVToTarget(agent, nearestIdx);
                //swarmManager.UpdateUAVTargetTracking(agent, nearestIdx);
                CommitAssignment(agent, nearestIdx);
                CommitTracking(agent, nearestIdx);
                lastAssignmentTime[agent] = Time.time;
                currentAssignments[agent] = nearestIdx;
                fallbackAssignedAgents.Add(agent); // ✅ Track fallback assignment

                Debug.Log($"[Voronoi Fallback] {agent.name} → Target {nearestIdx} (nearest)");
            }
            else
            {
                Debug.LogError($"[Voronoi Fallback] Could not find any target for {agent.name}!");
            }
        }
    }

    /// <summary>
    /// Finds the index of the nearest target to a given agent
    /// </summary>
    private int FindNearestTargetIndex(PIEAS_UAV agent)
    {
        if (swarmManager == null || swarmManager.allTargets.Count == 0 || agent.UAV == null)
        {
            return -1;
        }
        int nearestIdx = -1;
        float minDist = float.MaxValue;

        for (int i = 0; i < swarmManager.allTargets.Count; i++)
        {
            Transform target = swarmManager.allTargets[i];
            if (target == null) continue;

            float dist = Vector3.Distance(agent.UAV.position, target.position);
            if (dist < minDist)
            {
                minDist = dist;
                nearestIdx = i;
            }
        }

        return nearestIdx;
    }

    PolicyWeights GetPolicyWeights(PIEAS_UAV agent)
    {
        return unifiedWeights;
    }

    public int GetVoronoiTargetForAgent(PIEAS_UAV agent)
    {
        //Debug.Log($"[VorCheck] enabled={enableVoronoi} init={isInitialized} sm={(swarmManager!=null)} targets={(swarmManager!=null?swarmManager.allTargets.Count:-1)} inMap={currentAssignments.ContainsKey(agent)} mapCount={currentAssignments.Count}");
        if (!enableVoronoi || !isInitialized || swarmManager == null || swarmManager.allTargets.Count == 0)
        {
            return -1;
        }

        // ✅ FIX: Return Voronoi's RECOMMENDATION, not current assignment
        // This is what Voronoi thinks the agent SHOULD target
        if (currentAssignments.TryGetValue(agent, out int voronoiRecommendation))
        {
            // Validate the recommendation is still valid
            if (voronoiRecommendation >= 0 && voronoiRecommendation < swarmManager.allTargets.Count)
            {
                return voronoiRecommendation;
            }
        }

        // Fallback: compute from Voronoi cell if no stored assignment
        if (!voronoiCells.TryGetValue(agent, out VoronoiCell cell))
        {
            return -1;
        }

        if (cell.responsibleTargets.Count == 0)
        {
            return -1;
        }

        Transform bestTarget = cell.responsibleTargets
            .OrderBy(t => cell.targetScores.ContainsKey(t) ? cell.targetScores[t] : float.MaxValue)
            .FirstOrDefault();

        if (bestTarget == null)
        {
            return -1;
        }

        int targetIndex = swarmManager.GetTargetIndex(bestTarget);

        return targetIndex;
    }

    private int ChooseFallbackTarget(PIEAS_UAV agent)
    {
        if (swarmManager == null || swarmManager.allTargets.Count == 0)
        {
            return -1;
        }

        float minDist = float.MaxValue;
        int closest = -1;
        for (int i = 0; i < swarmManager.allTargets.Count; i++)
        {
            if (swarmManager.allTargets[i] == null) continue;
            float dist = Vector3.Distance(agent.UAV.position, swarmManager.allTargets[i].position);
            if (dist < minDist)
            {
                minDist = dist;
                closest = i;
            }
        }

        if (closest == -1)
        {
            closest = UnityEngine.Random.Range(0, swarmManager.allTargets.Count);
        }

        return closest;
    }

    public bool ShouldConsiderSwitch(PIEAS_UAV agent)
    {
        if (!lastAssignmentTime.TryGetValue(agent, out float lastTime))
            return true;

        return Time.time - lastTime >= switchCooldown;
    }

    public VoronoiStats GetStatistics()
    {
        VoronoiStats stats = new VoronoiStats();

        if (voronoiCells.Count == 0 || swarmManager == null) return stats;

        stats.totalAgents = voronoiCells.Count;
        stats.averageTargetsPerCell = (float)voronoiCells.Values
            .Average(cell => cell.responsibleTargets.Count);

        stats.emptyCells = voronoiCells.Values
            .Count(cell => cell.responsibleTargets.Count == 0);

        HashSet<Transform> coveredTargets = new HashSet<Transform>();
        foreach (var cell in voronoiCells.Values)
        {
            foreach (var target in cell.responsibleTargets)
            {
                coveredTargets.Add(target);
            }
        }
        stats.targetCoverage = swarmManager.allTargets.Count > 0
            ? (float)coveredTargets.Count / swarmManager.allTargets.Count
            : 0f;

        if (swarmManager.allTargets.Count > 0)
        {
            int[] loadsPerTarget = new int[swarmManager.allTargets.Count];
            for (int i = 0; i < swarmManager.allTargets.Count; i++)
            {
                loadsPerTarget[i] = swarmManager.GetUAVCountForTarget(i);
            }

            float mean = (float)loadsPerTarget.Average();
            float variance = (float)loadsPerTarget.Sum(x => Mathf.Pow(x - mean, 2)) / loadsPerTarget.Length;
            stats.loadBalanceStdDev = Mathf.Sqrt(variance);
        }

        return stats;
    }
    private void CommitAssignment(PIEAS_UAV agent, int targetIdx)
    {
        if (applyAssignments) swarmManager.AssignUAVToTarget(agent, targetIdx);
    }

    private void CommitTracking(PIEAS_UAV agent, int targetIdx)
    {
        if (applyAssignments) swarmManager.UpdateUAVTargetTracking(agent, targetIdx);
    }
    public struct VoronoiStats
    {
        public int totalAgents;
        public float averageTargetsPerCell;
        public int emptyCells;
        public float targetCoverage;
        public float loadBalanceStdDev;
    }

    Color GetColorForTarget(int targetIndex)
    {
        /*Color[] colors = {
            Color.red, Color.blue, Color.green, Color.yellow,
            Color.cyan, Color.magenta, new Color(1f, 0.5f, 0f)
        };*/
        return SwarmVisualDebug.TargetColor(targetIndex);
        //return colors[targetIndex % colors.Length];
    }

    void OnDrawGizmos()
    {
        //if (!visualizePartitions || !Application.isPlaying) return;
        if (!visualizePartitions || !Application.isPlaying || !SwarmVisualDebug.ShowVoronoi) return;
        if (voronoiCells.Count == 0) return;

        foreach (var kvp in voronoiCells)
        {
            VoronoiCell cell = kvp.Value;
            if (cell.agent == null || cell.agent.UAV == null) continue;

            Gizmos.color = Color.green;
            Gizmos.DrawWireSphere(cell.cellCenter, 2f);

            foreach (var target in cell.responsibleTargets)
            {
                if (target == null) continue;

                int targetIdx = swarmManager.GetTargetIndex(target);
                Gizmos.color = GetColorForTarget(targetIdx);
                Gizmos.DrawLine(cell.agent.UAV.position, target.position);
            }
        }
    }
}