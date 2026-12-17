using System.Collections.Generic;
using System.Linq;
using UnityEngine;
using Unity.MLAgents;
using System;

/// <summary>
/// Unified Policy Island Migration System
/// All UAVs follow ONE shared policy, but are organized into islands (swarms) around different targets.
/// UAVs physically migrate between target-based islands based on performance and learning dynamics.
/// This creates diversity through different local experiences while maintaining a single unified policy.
/// </summary>
public class UnifiedIslandMigration : MonoBehaviour
{
    [Header("Single Policy Configuration")]
    [SerializeField] private string unifiedPolicyName = "DroneSwarm_Target1";
    [Tooltip("All UAVs use this single policy, but experience different local contexts")]
    [SerializeField] private bool verifyPolicyUnity = true;

    [Header("Island (Target-Based Swarm) Configuration")]
    [Tooltip("Islands are formed around targets - UAVs assigned to same target form an island")]
    [SerializeField] private bool enableIslandMigration = true;
    [SerializeField] private int migrationInterval = 250; // Episodes between UAV migrations
    [SerializeField][Range(0.05f, 0.50f)] private float migrationPercentage = 0.15f; // % of UAVs to migrate

    [Header("Migration Strategy")]
    [SerializeField] private IslandMigrationMode migrationMode = IslandMigrationMode.PerformanceBalanced;
    [Tooltip("Minimum UAVs that must stay on each target")]
    [SerializeField] private int minUAVsPerTarget = 2;
    [Tooltip("Enable bidirectional exchange between islands")]
    [SerializeField] private bool enableBidirectionalSwap = true;

    [Header("Performance-Based Migration")]
    [SerializeField] private bool usePerformanceMetrics = true;
    [SerializeField] private int performanceWindowSize = 50; // Episodes to evaluate
    [Tooltip("Migrate top performers to struggling targets")]
    [SerializeField] private bool sendEliteToStrugglingIslands = true;

    [Header("Diversity & Exploration")]
    [Tooltip("Periodically shuffle some UAVs to maintain exploration")]
    [SerializeField] private bool enableDiversityMaintenance = true;
    [SerializeField] private int diversityShuffleInterval = 500;
    [SerializeField][Range(0.05f, 0.30f)] private float diversityShufflePercentage = 0.10f;

    [Header("Adaptive Island Sizing")]
    [Tooltip("Automatically balance island sizes based on target difficulty")]
    [SerializeField] private bool enableAdaptiveSizing = true;
    [SerializeField] private int sizingCheckInterval = 200;
    [Tooltip("Allocate more UAVs to difficult targets")]
    [SerializeField] private bool reinforceStrugglingTargets = true;

    [Header("References")]
    [SerializeField] private SwarmManager swarmManager;
    [SerializeField] private ExecutionModeManager executionModeManager;

    [Header("Debug & Monitoring")]
    [SerializeField] private bool debugMode = true;
    [SerializeField] private bool logMigrationEvents = true;
    [SerializeField] private bool recordDetailedMetrics = true;

    public enum IslandMigrationMode
    {
        PerformanceBalanced,    // Move UAVs from high-performing to low-performing islands
        RandomRotation,         // Random UAV rotation between islands
        EliteReinforcement,     // Send best UAVs to hardest targets
        LoadBalancing,          // Maintain equal UAV counts per target
        ExperienceDiversity     // Ensure all UAVs experience all targets over time
    }

    // Island represents a swarm of UAVs assigned to a specific target
    [Serializable]
    private class Island
    {
        public int targetIndex;
        public Transform target;
        public List<PIEAS_UAV_LEARNER> assignedUAVs = new List<PIEAS_UAV_LEARNER>();
        public IslandMetrics metrics = new IslandMetrics();

        public Island(int idx, Transform t)
        {
            targetIndex = idx;
            target = t;
        }
    }

    [Serializable]
    private class IslandMetrics
    {
        // Performance tracking
        public Queue<float> recentRewards = new Queue<float>();
        public Queue<float> recentSuccessRates = new Queue<float>();
        public Queue<float> recentCoverageTimes = new Queue<float>();

        public float avgReward = 0f;
        public float successRate = 0f;
        public float avgCoverageTime = 0f;
        public float performanceScore = 0f;

        // Difficulty estimation
        public float estimatedDifficulty = 0.5f; // 0=easy, 1=hard
        public int consecutiveFailures = 0;
        public int totalAttempts = 0;

        public void UpdateMetrics(List<PIEAS_UAV_LEARNER> uavs, Transform target, float targetRadius, int windowSize)
        {
            if (uavs.Count == 0) return;

            float totalReward = 0f;
            int successCount = 0;
            float totalCoverageTime = 0f;

            foreach (var uav in uavs)
            {
                if (uav == null) continue;

                totalReward += uav.GetCumulativeReward();

                float distToTarget = Vector3.Distance(uav.transform.position, target.position);
                if (distToTarget < targetRadius)
                {
                    successCount++;
                }
            }

            float episodeReward = totalReward / uavs.Count;
            float episodeSuccess = (float)successCount / uavs.Count;

            recentRewards.Enqueue(episodeReward);
            recentSuccessRates.Enqueue(episodeSuccess);

            while (recentRewards.Count > windowSize) recentRewards.Dequeue();
            while (recentSuccessRates.Count > windowSize) recentSuccessRates.Dequeue();

            avgReward = recentRewards.Count > 0 ? recentRewards.Average() : 0f;
            successRate = recentSuccessRates.Count > 0 ? recentSuccessRates.Average() : 0f;

            // Performance score: weighted combination
            performanceScore = (avgReward * 0.5f) + (successRate * 0.5f);

            // Update difficulty estimation
            totalAttempts++;
            if (episodeSuccess < 0.3f) // Less than 30% success
            {
                consecutiveFailures++;
                estimatedDifficulty = Mathf.Min(1f, estimatedDifficulty + 0.02f);
            }
            else
            {
                consecutiveFailures = 0;
                estimatedDifficulty = Mathf.Max(0f, estimatedDifficulty - 0.01f);
            }
        }
    }

    [Serializable]
    private class MigrationRecord
    {
        public int episode;
        public int fromIsland;
        public int toIsland;
        public List<string> migratedUAVNames = new List<string>();
        public float fromIslandScore;
        public float toIslandScore;
        public string reason;
    }

    // Internal state
    private Dictionary<int, Island> islands = new Dictionary<int, Island>();
    private Dictionary<PIEAS_UAV_LEARNER, int> uavExperienceCount = new Dictionary<PIEAS_UAV_LEARNER, int>(); // Tracks unique targets visited
    private List<MigrationRecord> migrationHistory = new List<MigrationRecord>();
    private int currentEpisode = 0;
    private int totalMigrations = 0;

    private void Awake()
    {
        if (swarmManager == null)
            swarmManager = FindObjectOfType<SwarmManager>();

        if (executionModeManager == null)
            executionModeManager = FindObjectOfType<ExecutionModeManager>();
    }

    private void Start()
    {
        StartCoroutine(InitializeSystem());
    }

    private System.Collections.IEnumerator InitializeSystem()
    {
        yield return new WaitForSeconds(0.5f);

        if (swarmManager == null || swarmManager.allTargets == null || swarmManager.allTargets.Count == 0)
        {
            Debug.LogError("[UnifiedIslandMigration] SwarmManager or targets not ready!");
            yield break;
        }

        InitializeIslands();
        VerifyPolicyUnity();

        if (debugMode)
        {
            Debug.Log($"[UnifiedIslandMigration] Initialized with {islands.Count} islands, {swarmManager.allUAVs.Count} UAVs");
            Debug.Log($"[UnifiedIslandMigration] All UAVs using unified policy: '{unifiedPolicyName}'");
        }
    }

    private void InitializeIslands()
    {
        islands.Clear();

        // Create an island for each target
        for (int i = 0; i < swarmManager.allTargets.Count; i++)
        {
            Transform target = swarmManager.allTargets[i];
            Island island = new Island(i, target);
            islands[i] = island;
        }

        // Assign all UAVs to islands based on their current target assignment
        foreach (var uav in swarmManager.allUAVs)
        {
            PIEAS_UAV_LEARNER learner = uav.GetComponent<PIEAS_UAV_LEARNER>();
            if (learner == null) continue;

            int targetIdx = learner.GetCurrentTargetIndex();
            if (targetIdx < 0 || !islands.ContainsKey(targetIdx))
            {
                // Assign to random island if no valid target
                targetIdx = UnityEngine.Random.Range(0, islands.Count);
            }

            islands[targetIdx].assignedUAVs.Add(learner);

            // Initialize experience counter
            if (!uavExperienceCount.ContainsKey(learner))
                uavExperienceCount[learner] = 1;
        }

        LogIslandDistribution();
    }

    private void VerifyPolicyUnity()
    {
        if (!verifyPolicyUnity) return;

        foreach (var uav in swarmManager.allUAVs)
        {
            var behaviorParams = uav.GetComponent<Unity.MLAgents.Policies.BehaviorParameters>();
            if (behaviorParams != null && behaviorParams.BehaviorName != unifiedPolicyName)
            {
                Debug.LogWarning($"[UnifiedIslandMigration] UAV {uav.name} has policy '{behaviorParams.BehaviorName}' instead of '{unifiedPolicyName}'. Correcting...");
                behaviorParams.BehaviorName = unifiedPolicyName;
            }
        }
    }

    private void OnEnable()
    {
        if (Academy.IsInitialized)
            Academy.Instance.OnEnvironmentReset += OnEpisodeEnd;
    }

    private void OnDisable()
    {
        if (Academy.IsInitialized)
            Academy.Instance.OnEnvironmentReset -= OnEpisodeEnd;
    }

    private void OnEpisodeEnd()
    {
        if (islands == null || islands.Count == 0)
        {
            Debug.LogWarning("Skipping - islands not initialized yet");
            return;
        }
        currentEpisode++;

        // Update metrics for all islands
        if (usePerformanceMetrics)
        {
            UpdateAllIslandMetrics();
        }

        // Check for migrations
        if (enableIslandMigration && currentEpisode % migrationInterval == 0 && currentEpisode > 0)
        {
            PerformIslandMigration();
        }

        // Diversity shuffle
        if (enableDiversityMaintenance && currentEpisode % diversityShuffleInterval == 0 && currentEpisode > 0)
        {
            PerformDiversityShuffle();
        }

        // Adaptive sizing
        if (enableAdaptiveSizing && currentEpisode % sizingCheckInterval == 0 && currentEpisode > 0)
        {
            AdaptIslandSizes();
        }

        // Record metrics
        if (recordDetailedMetrics)
        {
            RecordMetrics();
        }
    }

    private void UpdateAllIslandMetrics()
    {
        foreach (var island in islands.Values)
        {
            island.metrics.UpdateMetrics(
                island.assignedUAVs,
                island.target,
                swarmManager.targetRadius,
                performanceWindowSize
            );
        }
    }

    private void PerformIslandMigration()
    {
        switch (migrationMode)
        {
            case IslandMigrationMode.PerformanceBalanced:
                PerformanceBalancedMigration();
                break;
            case IslandMigrationMode.RandomRotation:
                RandomRotationMigration();
                break;
            case IslandMigrationMode.EliteReinforcement:
                EliteReinforcementMigration();
                break;
            case IslandMigrationMode.LoadBalancing:
                LoadBalancingMigration();
                break;
            case IslandMigrationMode.ExperienceDiversity:
                ExperienceDiversityMigration();
                break;
        }

        totalMigrations++;
        LogIslandDistribution();
    }

    private void PerformanceBalancedMigration()
    {
        // Sort islands by performance
        var sortedIslands = islands.Values
            .Where(i => i.assignedUAVs.Count > minUAVsPerTarget)
            .OrderByDescending(i => i.metrics.performanceScore)
            .ToList();

        if (sortedIslands.Count < 2) return;

        Island bestIsland = sortedIslands.First();
        Island worstIsland = sortedIslands.Last();

        if (logMigrationEvents)
        {
            Debug.Log($"[UnifiedIslandMigration] Episode {currentEpisode}: Performance-based migration");
            Debug.Log($"  Best Island (T{bestIsland.targetIndex}): Score={bestIsland.metrics.performanceScore:F3}, UAVs={bestIsland.assignedUAVs.Count}");
            Debug.Log($"  Worst Island (T{worstIsland.targetIndex}): Score={worstIsland.metrics.performanceScore:F3}, UAVs={worstIsland.assignedUAVs.Count}");
        }

        // Migrate UAVs from best to worst island
        int migrationCount = Mathf.Max(1, Mathf.FloorToInt(bestIsland.assignedUAVs.Count * migrationPercentage));

        if (sendEliteToStrugglingIslands)
        {
            // Send top performers to help struggling island
            MigrateTopPerformers(bestIsland, worstIsland, migrationCount);
        }
        else
        {
            // Send random UAVs
            MigrateRandomUAVs(bestIsland, worstIsland, migrationCount);
        }

        // Bidirectional swap if enabled
        if (enableBidirectionalSwap)
        {
            int returnCount = Mathf.Max(1, migrationCount / 2);
            MigrateRandomUAVs(worstIsland, bestIsland, returnCount);
        }
    }

    private void RandomRotationMigration()
    {
        // Rotate UAVs randomly between all islands
        var islandList = islands.Values.Where(i => i.assignedUAVs.Count > minUAVsPerTarget).ToList();
        if (islandList.Count < 2) return;

        foreach (var island in islandList)
        {
            int migrationCount = Mathf.Max(1, Mathf.FloorToInt(island.assignedUAVs.Count * migrationPercentage));

            // Pick random destination island
            Island destIsland = islandList[UnityEngine.Random.Range(0, islandList.Count)];
            while (destIsland == island && islandList.Count > 1)
                destIsland = islandList[UnityEngine.Random.Range(0, islandList.Count)];

            MigrateRandomUAVs(island, destIsland, migrationCount);
        }

        if (logMigrationEvents)
            Debug.Log($"[UnifiedIslandMigration] Episode {currentEpisode}: Random rotation migration completed");
    }

    private void EliteReinforcementMigration()
    {
        // Send elite UAVs to the most difficult targets
        var difficultIslands = islands.Values
            .OrderByDescending(i => i.metrics.estimatedDifficulty)
            .Take(2)
            .ToList();

        var easyIslands = islands.Values
            .Where(i => i.assignedUAVs.Count > minUAVsPerTarget)
            .OrderBy(i => i.metrics.estimatedDifficulty)
            .ToList();

        if (difficultIslands.Count == 0 || easyIslands.Count == 0) return;

        foreach (var difficultIsland in difficultIslands)
        {
            foreach (var easyIsland in easyIslands)
            {
                if (easyIsland == difficultIsland) continue;

                int migrationCount = Mathf.Max(1, Mathf.FloorToInt(easyIsland.assignedUAVs.Count * migrationPercentage * 0.5f));
                MigrateTopPerformers(easyIsland, difficultIsland, migrationCount);
            }
        }

        if (logMigrationEvents)
            Debug.Log($"[UnifiedIslandMigration] Episode {currentEpisode}: Elite reinforcement to difficult targets");
    }

    private void LoadBalancingMigration()
    {
        // Balance UAV counts across all islands
        int totalUAVs = swarmManager.allUAVs.Count;
        int targetPerIsland = totalUAVs / islands.Count;

        var overloadedIslands = islands.Values.Where(i => i.assignedUAVs.Count > targetPerIsland + 1).OrderByDescending(i => i.assignedUAVs.Count).ToList();
        var underloadedIslands = islands.Values.Where(i => i.assignedUAVs.Count < targetPerIsland - 1).OrderBy(i => i.assignedUAVs.Count).ToList();

        foreach (var overloaded in overloadedIslands)
        {
            foreach (var underloaded in underloadedIslands)
            {
                int excess = overloaded.assignedUAVs.Count - targetPerIsland;
                int deficit = targetPerIsland - underloaded.assignedUAVs.Count;
                int transferCount = Mathf.Min(excess, deficit);

                if (transferCount > 0)
                {
                    MigrateRandomUAVs(overloaded, underloaded, transferCount);
                }
            }
        }

        if (logMigrationEvents)
            Debug.Log($"[UnifiedIslandMigration] Episode {currentEpisode}: Load balancing migration (target={targetPerIsland} UAVs/island)");
    }

    private void ExperienceDiversityMigration()
    {
        // Ensure all UAVs experience different targets over time
        // Prioritize UAVs that have been on the same target longest

        foreach (var island in islands.Values)
        {
            if (island.assignedUAVs.Count <= minUAVsPerTarget) continue;

            // Find UAVs with least diverse experience
            var inexperiencedUAVs = island.assignedUAVs
                .OrderBy(uav => uavExperienceCount.GetValueOrDefault(uav, 0))
                .Take(Mathf.Max(1, Mathf.FloorToInt(island.assignedUAVs.Count * migrationPercentage)))
                .ToList();

            // Send them to islands they haven't experienced much
            foreach (var uav in inexperiencedUAVs)
            {
                Island destinationIsland = FindLeastExperiencedIsland(uav);
                if (destinationIsland != null && destinationIsland != island)
                {
                    MigrateSpecificUAV(uav, island, destinationIsland);
                }
            }
        }

        if (logMigrationEvents)
            Debug.Log($"[UnifiedIslandMigration] Episode {currentEpisode}: Experience diversity migration");
    }

    private void PerformDiversityShuffle()
    {
        // Randomly shuffle a small percentage of UAVs to maintain exploration
        int totalToShuffle = Mathf.FloorToInt(swarmManager.allUAVs.Count * diversityShufflePercentage);

        for (int i = 0; i < totalToShuffle; i++)
        {
            // Pick random source and destination islands
            var sourceIsland = islands.Values.Where(isle => isle.assignedUAVs.Count > minUAVsPerTarget).OrderBy(x => UnityEngine.Random.value).FirstOrDefault();
            var destIsland = islands.Values.OrderBy(x => UnityEngine.Random.value).FirstOrDefault();

            if (sourceIsland != null && destIsland != null && sourceIsland != destIsland)
            {
                MigrateRandomUAVs(sourceIsland, destIsland, 1);
            }
        }

        if (logMigrationEvents)
            Debug.Log($"[UnifiedIslandMigration] Episode {currentEpisode}: Diversity shuffle ({totalToShuffle} UAVs)");
    }

    private void AdaptIslandSizes()
    {
        if (!reinforceStrugglingTargets) return;

        // Allocate more UAVs to difficult targets
        var sortedByDifficulty = islands.Values.OrderByDescending(i => i.metrics.estimatedDifficulty).ToList();

        foreach (var difficultIsland in sortedByDifficulty.Take(2))
        {
            var easyIsland = sortedByDifficulty.Last();

            if (easyIsland.assignedUAVs.Count > minUAVsPerTarget + 2)
            {
                int transferCount = 1;
                MigrateRandomUAVs(easyIsland, difficultIsland, transferCount);
            }
        }

        if (logMigrationEvents)
            Debug.Log($"[UnifiedIslandMigration] Episode {currentEpisode}: Adaptive sizing adjustment");
    }

    private void MigrateTopPerformers(Island source, Island destination, int count)
    {
        // Sort UAVs by cumulative reward
        var topPerformers = source.assignedUAVs
            .OrderByDescending(uav => uav.GetCumulativeReward())
            .Take(count)
            .ToList();

        foreach (var uav in topPerformers)
        {
            MigrateSpecificUAV(uav, source, destination);
        }
    }

    private void MigrateRandomUAVs(Island source, Island destination, int count)
    {
        count = Mathf.Min(count, source.assignedUAVs.Count - minUAVsPerTarget);
        if (count <= 0) return;

        var uavsToMigrate = source.assignedUAVs
            .OrderBy(x => UnityEngine.Random.value)
            .Take(count)
            .ToList();

        foreach (var uav in uavsToMigrate)
        {
            MigrateSpecificUAV(uav, source, destination);
        }
    }

    private void MigrateSpecificUAV(PIEAS_UAV_LEARNER uav, Island source, Island destination)
    {
        // Remove from source
        source.assignedUAVs.Remove(uav);

        // Add to destination
        destination.assignedUAVs.Add(uav);

        // Update UAV's target assignment via SwarmManager
        if (swarmManager != null)
        {
            swarmManager.uavTargetMap[uav.GetComponent<PIEAS_UAV>()] = destination.targetIndex;
        }

        // Update experience count
        uavExperienceCount[uav] = uavExperienceCount.GetValueOrDefault(uav, 0) + 1;

        if (logMigrationEvents && UnityEngine.Random.value < 0.2f) // Log 20% of migrations
        {
            Debug.Log($"  Migrated {uav.name}: Island {source.targetIndex} → Island {destination.targetIndex}");
        }
    }

    private Island FindLeastExperiencedIsland(PIEAS_UAV_LEARNER uav)
    {
        // Find the island this UAV has spent least time on
        // This is a simplified version - you might track per-island experience in a more sophisticated system
        return islands.Values.OrderBy(x => UnityEngine.Random.value).FirstOrDefault();
    }

    private void RecordMetrics()
    {
        if (islands == null || islands.Count == 0)
        {
            Debug.LogWarning("Skipping - islands not initialized yet");
            return;
        }
        if (!Academy.IsInitialized) return;

        var statsRecorder = Academy.Instance.StatsRecorder;

        // Per-island metrics
        foreach (var island in islands.Values)
        {
            string prefix = $"Island_T{island.targetIndex}";

            statsRecorder.Add($"{prefix}/UAV_Count", island.assignedUAVs.Count);
            statsRecorder.Add($"{prefix}/Avg_Reward", island.metrics.avgReward);
            statsRecorder.Add($"{prefix}/Success_Rate", island.metrics.successRate);
            statsRecorder.Add($"{prefix}/Performance_Score", island.metrics.performanceScore);
            statsRecorder.Add($"{prefix}/Estimated_Difficulty", island.metrics.estimatedDifficulty);
            statsRecorder.Add($"{prefix}/Consecutive_Failures", island.metrics.consecutiveFailures);
        }

        // Global metrics
        float avgIslandSize = islands.Values.Any() ? (float)islands.Values.Average(i => i.assignedUAVs.Count) : 0f;
        float islandSizeVariance = CalculateVariance(islands.Values.Select(i => (float)i.assignedUAVs.Count).ToList());
        float avgPerformance = (float)islands.Values.Average(i => i.metrics.performanceScore);
        float performanceDiversity = CalculateVariance(islands.Values.Select(i => i.metrics.performanceScore).ToList());
        

        statsRecorder.Add("Island/Avg_Island_Size", avgIslandSize);
        statsRecorder.Add("Island/Island_Size_Variance", islandSizeVariance);
        statsRecorder.Add("Island/Avg_Performance", avgPerformance);
        statsRecorder.Add("Island/Performance_Diversity", performanceDiversity);
        statsRecorder.Add("Island/Total_Migrations", totalMigrations);
        statsRecorder.Add("Island/Current_Episode", currentEpisode);

        // UAV experience diversity
        float avgExperience = (float)uavExperienceCount.Values.Average();
        statsRecorder.Add("Island/Avg_UAV_Experience_Diversity", avgExperience);
    }

    private float CalculateVariance(List<float> values)
    {
        if (values.Count == 0) return 0f;
        float mean = values.Average();
        return values.Sum(v => Mathf.Pow(v - mean, 2)) / values.Count;
    }

    private void LogIslandDistribution()
    {
        if (!debugMode) return;

        Debug.Log($"=== Island Distribution (Episode {currentEpisode}) ===");
        foreach (var island in islands.Values)
        {
            Debug.Log($"  Target {island.targetIndex}: {island.assignedUAVs.Count} UAVs | " +
                     $"Score: {island.metrics.performanceScore:F3} | " +
                     $"Success: {island.metrics.successRate:P0} | " +
                     $"Difficulty: {island.metrics.estimatedDifficulty:F2}");
        }
    }

    // Public API
    public int GetIslandCount() => islands.Count;
    public int GetIslandSize(int targetIndex) => islands.ContainsKey(targetIndex) ? islands[targetIndex].assignedUAVs.Count : 0;
    public float GetIslandPerformance(int targetIndex) => islands.ContainsKey(targetIndex) ? islands[targetIndex].metrics.performanceScore : 0f;

    public void ForceReassignment()
    {
        InitializeIslands();
    }

    public void ForceMigration()
    {
        PerformIslandMigration();
    }

    // Inspector helpers
    [ContextMenu("Print Island Status")]
    private void PrintIslandStatus()
    {
        LogIslandDistribution();
    }

    [ContextMenu("Force Migration Now")]
    private void InspectorForceMigration()
    {
        ForceMigration();
    }

    [ContextMenu("Reset Island Assignment")]
    private void InspectorResetAssignment()
    {
        ForceReassignment();
    }

#if UNITY_EDITOR
    private void OnGUI()
    {
        if (!debugMode) return;

        GUILayout.BeginArea(new Rect(10, 200, 400, 300));
        GUIStyle style = new GUIStyle { fontSize = 14, normal = new GUIStyleState { textColor = Color.white } };
        
        GUILayout.Label($"=== Unified Island Migration ===", style);
        GUILayout.Label($"Policy: {unifiedPolicyName}", style);
        GUILayout.Label($"Episode: {currentEpisode} | Migrations: {totalMigrations}", style);
        GUILayout.Label($"Islands: {islands.Count} | Total UAVs: {(swarmManager != null ? swarmManager.allUAVs.Count : 0)}", style);
        
        GUILayout.Space(10);
        
        foreach (var island in islands.Values.OrderBy(i => i.targetIndex))
        {
            GUILayout.Label($"T{island.targetIndex}: {island.assignedUAVs.Count} UAVs | Score: {island.metrics.performanceScore:F2} | Diff: {island.metrics.estimatedDifficulty:F2}", style);
        }
        
        GUILayout.EndArea();
    }
#endif
}
