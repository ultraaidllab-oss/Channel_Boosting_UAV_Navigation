using System.Collections.Generic;
using System.Linq;
using UnityEngine;
using Unity.MLAgents;
using Unity.MLAgents.Policies;
using System;

/// <summary>
/// Island Model Policy Optimization Framework for Multi-Agent UAV System
/// Implements parameter migration between two independent PPO policies
/// </summary>
public class IslandMigrationManager : MonoBehaviour
{
    [Header("Policy References")]
    [SerializeField] private string policy1BehaviorName = "DroneSwarm_Target1";
    [SerializeField] private string policy2BehaviorName = "DroneSwarm_Target2";

    [Header("Agent Assignments")]
    [SerializeField] private List<PIEAS_UAV_LEARNER> policy1Agents = new List<PIEAS_UAV_LEARNER>();
    [SerializeField] private List<PIEAS_UAV_LEARNER> policy2Agents = new List<PIEAS_UAV_LEARNER>();

    [Header("Migration Settings")]
    [SerializeField] private bool enableMigration = true;
    [SerializeField] private MigrationStrategy migrationStrategy = MigrationStrategy.ScheduledAdaptive;
    [SerializeField] private bool useDynamicInterval = true;  // NEW: Enable/disable dynamic intervals
    [SerializeField] private int baseMigrationInterval = 100;  // NEW: Fallback/default value
    [SerializeField] private int minEpisodesBeforeMigration = 200;  // Grace period before first migration (~10k-15k steps)

    [Tooltip("Exploration phase interval (episodes)")]
    [SerializeField] private int explorationInterval = 1000;//500
    [Tooltip("Comparison phase interval (episodes)")]
    [SerializeField] private int comparisonInterval = 200;
    [Tooltip("Convergence phase interval (episodes)")]
    [SerializeField] private int convergenceInterval = 100;

    [SerializeField] private float migrationThreshold = 0.02f;  // Lowered to allow migration with variance-adjusted scores

    [SerializeField] private int evaluationEpisodes = 5;

    [Header("Phase Configuration (0.0 to 1.0)")]
    [Tooltip("End of exploration phase (0-50% recommended)")]
    [SerializeField] private float explorationPhaseEnd = 0.5f;
    [Tooltip("End of comparison phase (50-85% recommended)")]
    [SerializeField] private float comparisonPhaseEnd = 0.85f;


    [Header("Migration Strength (Tau)")]
    [SerializeField][Range(0.01f, 0.50f)] private float explorationTau = 0.25f;  // 25% = 1 agent per 4-agent policy
    [SerializeField][Range(0.05f, 0.50f)] private float comparisonTauStart = 0.05f;
    [SerializeField][Range(0.10f, 0.50f)] private float comparisonTauEnd = 0.15f; //0.05
    [SerializeField][Range(0.15f, 0.50f)] private float convergenceTauStart = 0.15f;
    [SerializeField][Range(0.20f, 0.60f)] private float convergenceTauEnd = 0.2f;//010

    [Header("Safety Settings")]
    [SerializeField] private int minAgentsPerPolicy = 3;
    [SerializeField] private bool enableDynamicMinimum = true;
    
    [Header("Migration Cooldown")]
    [Tooltip("Episodes to wait after migration before metrics stabilize")]
    [SerializeField] private int migrationCooldownEpisodes = 15;
    [Tooltip("Flag disturbed periods in TensorBoard (1=cooling down, 0=stable)")]
    [SerializeField] private bool trackCooldownInMetrics = true;

    [Header("Monitoring")]
    [SerializeField] private bool logMigrationEvents = true;
    [SerializeField] private bool recordMetrics = true;

    [Header("Entropy-Aware Migration")]
    [SerializeField] private bool enableEntropyAwareMigration = true;
    [Tooltip("Minimum entropy threshold - reduce migration strength below this")]
    [SerializeField] private float minEntropyThreshold = 0.2f;
    [Tooltip("Fraction of training to use conservative migration (0.0-1.0)")]
    [SerializeField] private float entropyGracePeriod = 0.5f;

    [Header("Emergency Intervention Settings")]
    [SerializeField] private float normalMigrationRate = 0.10f;      // 10% normal
    [SerializeField] private float emergencyMigrationRate = 0.20f;   // 20% emergency
    [SerializeField] private int maxAgentsPerMigration = 3;          // Cap to prevent instability
    [SerializeField] private int emergencyCooldown = 100;            // Episodes between emergency migrations
    [SerializeField] private float divergenceThresholdEarly = 0.40f; // 40% gap early training
    [SerializeField] private float divergenceThresholdLate = 0.25f;  // 25% gap late training
    [SerializeField] private int stagnationThresholdEarly = 300;     // Episodes before stagnation (early)
    [SerializeField] private int stagnationThresholdLate = 150;      // Episodes before stagnation (late)
    [SerializeField] private int lateTrainingEpisode = 500;          // When "late" training starts

    // Internal state
    private int currentEpisode = 0;
    [SerializeField] private int totalEpisodes = 2500; // From your config 20000000/3000000
    private TrainingPhase currentPhase = TrainingPhase.Exploration;

    private int totalMigrations = 0;
    private float lastMigrationTau = 0f;
    private List<float> performanceHistory = new List<float>();
    
    // Migration cooldown tracking
    private int episodesSinceLastMigration = 999;  // Start high (no recent migration)
    private bool isInCooldownPeriod = false;
    
    // Emergency intervention tracking
    private int lastSuccessfulMigrationEpisode = 0;
    private float preMigrationScore1 = 0f;
    private float preMigrationScore2 = 0f;
    private int consecutiveFailedMigrations = 0;
    private int emergencyInterventionCount = 0;
    private const int MAX_FAILED_MIGRATIONS = 3;

    // Performance tracking - using new EMA-based tracker
    private PolicyPerformanceTracker policy1Performance = new PolicyPerformanceTracker();
    private PolicyPerformanceTracker policy2Performance = new PolicyPerformanceTracker();

    // Migration history
    private List<MigrationEvent> migrationHistory = new List<MigrationEvent>();

    private Queue<float> recentEntropies = new Queue<float>();
    private const int ENTROPY_HISTORY_SIZE = 50;

    // References
    private SwarmManager swarmManager;

    private bool hasProcessedThisEpisode = false;
    private int lastProcessedEpisode = 0;

    private Queue<float> p1RewardHistory = new Queue<float>();
    private Queue<float> p2RewardHistory = new Queue<float>();
    private const int HISTORY_WINDOW = 10; // Smoothing window size

    private float latestScoreP1 = 0f;
    private float latestScoreP2 = 0f;
    private float latestVarP1=0f;
    private float latestVarP2=0f;

   
    private float latestSuccessRetP1=0f;
    private float latestSuccessRetP2=0f;

    [SerializeField] float variancePenaltyWeight = 1.0f;   // λ
    [SerializeField] private float successReturnWeight = 0.5f;
    [SerializeField] float maxExpectedVariance = 400f;       // scale from your logs

    public enum MigrationStrategy
    {
        ScheduledAdaptive,      // Recommended: Changes strength over time
        PerformanceBased,       // Based on relative performance
        BidirectionalSymmetric, // Always equal exchange
        WinnerTakesAll,         // Only best policy influences
        Hybrid                  // Combines multiple strategies
    }

    public enum TrainingPhase
    {
        Exploration,   // 0-40%: Maintain diversity
        Comparison,    // 40-70%: Compare strategies
        Convergence    // 70-100%: Converge to best
    }

    // ═══════════════════════════════════════════════════════════════
    // UNIFIED PERFORMANCE TRACKING - ALL EMA
    // ═══════════════════════════════════════════════════════════════
    [Serializable]
    private class PolicyPerformanceTracker
    {
        // ───────────────────────────────────────────────────────────
        // Configuration
        // ───────────────────────────────────────────────────────────
        private const float EMA_ALPHA_FAST = 0.2f;   // Responsive (5 episode half-life)
        private const float EMA_ALPHA_SLOW = 0.05f;  // Stable (20 episode half-life)
        private const int RECENT_WINDOW = 50;
        private const int MAX_HISTORY = 200;

        // ───────────────────────────────────────────────────────────
        // State
        // ───────────────────────────────────────────────────────────
        private Queue<float> recentScores = new Queue<float>();
        private Queue<float> allScores = new Queue<float>();

        private float emaFast = 0f;      // Quick response for trend detection
        private float emaSlow = 0f;      // Stable for migration decisions
        private bool initialized = false;

        private float bestScore = float.MinValue;
        private int totalRecorded = 0;

        // ───────────────────────────────────────────────────────────
        // Record new score
        // ───────────────────────────────────────────────────────────
        public void RecordScore(float score)
        {
            // Queue-based history
            recentScores.Enqueue(score);
            allScores.Enqueue(score);

            while (recentScores.Count > RECENT_WINDOW)
                recentScores.Dequeue();
            while (allScores.Count > MAX_HISTORY)
                allScores.Dequeue();

            // EMA updates
            if (!initialized)
            {
                emaFast = score;
                emaSlow = score;
                initialized = true;
            }
            else
            {
                emaFast = EMA_ALPHA_FAST * score + (1f - EMA_ALPHA_FAST) * emaFast;
                emaSlow = EMA_ALPHA_SLOW * score + (1f - EMA_ALPHA_SLOW) * emaSlow;
            }

            // Track best
            bestScore = Mathf.Max(bestScore, score);
            totalRecorded++;
        }

        // ───────────────────────────────────────────────────────────
        // PRIMARY: Use for migration decisions
        // ───────────────────────────────────────────────────────────
        public float GetScore()
        {
            // Use slow EMA for stable decisions
            return initialized ? emaSlow : 0f;
        }

        // ───────────────────────────────────────────────────────────
        // TREND: Use for detecting rapid changes
        // ───────────────────────────────────────────────────────────
        public float GetRecentTrend()
        {
            if (!initialized || totalRecorded < 10) return 0f;

            // Compare fast EMA to slow EMA
            // Fast > Slow = improving
            // Fast < Slow = declining
            float diff = emaFast - emaSlow;

            if (Mathf.Abs(emaSlow) < 1f)
                return diff;  // Absolute for small values

            return diff / Mathf.Abs(emaSlow);  // Relative
        }

        // ───────────────────────────────────────────────────────────
        // WINDOW-BASED: For specific time range comparisons
        // ───────────────────────────────────────────────────────────
        public float GetRecentScore(int window)
        {
            if (recentScores.Count == 0) return 0f;

            var scores = recentScores.ToArray();
            int count = Mathf.Min(window, scores.Length);

            return scores.Skip(scores.Length - count)
                         .DefaultIfEmpty(0f)
                         .Average();
        }

        public float GetPreviousScore(int episodesAgo, int windowSize)
        {
            if (allScores.Count == 0) return 0f;

            var scores = allScores.ToArray();
            int totalLength = scores.Length;

            int end = Mathf.Max(0, totalLength - episodesAgo);
            int start = Mathf.Max(0, end - windowSize);

            if (start >= end)
                return GetScore();

            return scores.Skip(start)
                         .Take(end - start)
                         .DefaultIfEmpty(0f)
                         .Average();
        }

        // ───────────────────────────────────────────────────────────
        // STABILITY: Variance check
        // ───────────────────────────────────────────────────────────
        public float GetVariance()
        {
            if (recentScores.Count < 2) return 0f;

            var scores = recentScores.ToArray();
            float mean = scores.Average();

            return scores.Sum(s => (s - mean) * (s - mean)) / (scores.Length - 1);
        }

        public bool IsStable(float varianceThreshold = 100f)
        {
            return GetVariance() < varianceThreshold;
        }

        // ───────────────────────────────────────────────────────────
        // ACCESSORS
        // ───────────────────────────────────────────────────────────
        public float GetFastEMA() => emaFast;
        public float GetSlowEMA() => emaSlow;
        public float GetBestScore() => bestScore;
        public int GetTotalRecorded() => totalRecorded;

        public void Reset()
        {
            recentScores.Clear();
            allScores.Clear();
            emaFast = 0f;
            emaSlow = 0f;
            initialized = false;
            bestScore = float.MinValue;
            totalRecorded = 0;
        }

        public string GetSummary()
        {
            return $"Score: {GetScore():F1} (fast:{emaFast:F1}/slow:{emaSlow:F1}) | " +
                   $"Trend: {GetRecentTrend():+0.0%;-0.0%} | Var: {GetVariance():F1}";
        }
    }

    [Serializable]
    private class MigrationEvent
    {
        public int episode;
        public TrainingPhase phase;
        public float tau;
        public float policy1Score;
        public float policy2Score;
        public string winnerPolicy;
        public float diversityBefore; 
        public float diversityAfter;
    }

    

    private void Update()
    {
        if (!enableMigration || !recordMetrics) return;
        if (policy1Agents.Count == 0 || policy2Agents.Count == 0) return;
        if (!Academy.IsInitialized) return;

        // ✅ Fallback: Only use Academy count if event system not available
        if (swarmManager == null || swarmManager.OnEpisodeEndEvent == null)
        {
            int academyCount = Academy.Instance.EpisodeCount;
            if (academyCount > lastProcessedEpisode)
            {
                currentEpisode = academyCount;
                TriggerEpisodeEndTasks();
                lastProcessedEpisode = academyCount;
            }
        }
    }

    
    private bool eventSubscribed = false;

    private void OnEnable()
    {
        Debug.Log($"[IslandMigration] OnEnable() - eventSubscribed={eventSubscribed}");

        // Backup if Awake ran first but didn't subscribe
        if (swarmManager != null && !eventSubscribed)
        {
            swarmManager.OnEpisodeEndEvent += HandleSwarmEpisodeEnd;
            eventSubscribed = true;
            Debug.Log("[IslandMigration] ✅ Backup subscription in OnEnable()");
        }
    }

    private void OnDisable()
    {
        Debug.Log("[IslandMigration] OnDisable() - keeping subscription");
    }

    private void HandleSwarmEpisodeEnd()
    {
        currentEpisode++;

        //Debug.Log($"<color=green>═══════════════════════════════════════</color>");
        //Debug.Log($"<color=green>[IslandMigration] Episode {currentEpisode} Complete!</color>");
        //Debug.Log($"<color=green>  Evaluating policies...</color>");
        //Debug.Log($"<color=green>═══════════════════════════════════════</color>");

        TriggerEpisodeEndTasks();
        DiscoverAndAssignAgents();
        Debug.Log("[IslandMigration] Agents re-discovered after episode end");
    }

    private void Awake()
    {
        
        // Clear the migration command file from previous runs
        string cmdPath = System.IO.Path.GetFullPath(Application.dataPath + "/../migration_commands.txt");
        if (System.IO.File.Exists(cmdPath)) System.IO.File.Delete(cmdPath);
        Debug.Log($"[MigrationFile] cleared {cmdPath}");
        
        Debug.Log("[IslandMigration] Awake() starting...");

        swarmManager = GetComponent<SwarmManager>();
        if (swarmManager == null)
            swarmManager = FindObjectOfType<SwarmManager>();

        if (swarmManager == null)
        {
            Debug.LogError("[IslandMigration] ❌ SwarmManager NOT FOUND!");
            enabled = false;
            return;
        }
        DontDestroyOnLoad(gameObject);
        // Subscribe to event HERE
        swarmManager.OnEpisodeEndEvent += HandleSwarmEpisodeEnd;
        eventSubscribed = true;
        Debug.Log("[IslandMigration] ✅ SwarmManager found, event subscribed");

    }

    

    public void Start()
    {
        
        //Debug.Log("[IslandMigration] Start() called - Beginning initialization...");
        StartCoroutine(InitializeWhenReady());
    }
    

    private System.Collections.IEnumerator InitializeWhenReady()
    {
        //Debug.Log("[IslandMigration] Waiting for Academy...");

        // Wait for Academy
        int waitFrames = 0;
        while (!Academy.IsInitialized && waitFrames < 300) // 5 second timeout
        {
            waitFrames++;
            yield return null;
        }

        if (!Academy.IsInitialized)
        {
            Debug.LogError("[IslandMigration] ❌ Academy initialization timeout!");
            yield break;
        }

        Debug.Log("[IslandMigration] ✅ Academy initialized");

        // ★★★ FIX: Use WaitForSeconds instead of WaitForEndOfFrame ★★★
        //Debug.Log("[IslandMigration] Waiting for agents to spawn...");
        //yield return new WaitForSeconds(); // Wait half second

        // Now discover agents
        //Debug.Log("[IslandMigration] Discovering agents...");
        DiscoverAndAssignAgents();

        // Verify agents were found
        if (policy1Agents.Count == 0 && policy2Agents.Count == 0)
        {
            Debug.LogWarning("[IslandMigration] ⚠️ No agents found yet, waiting 1 more second...");
            yield return new WaitForSeconds(1f);
            DiscoverAndAssignAgents(); // Try again
        }

        // Subscribe to episode events
        if (Academy.IsInitialized)
        {
            //Debug.Log("[IslandMigration] ✅ Using Update() for episode detection");
        }

        // Final status
        int totalAgents = policy1Agents.Count + policy2Agents.Count;
        if (totalAgents > 0)
        {
            /*Debug.Log($"[IslandMigration] ═══════════════════════════════════");
            Debug.Log($"[IslandMigration] ✅ INITIALIZATION COMPLETE!");
            Debug.Log($"[IslandMigration] Total agents: {totalAgents}");
            Debug.Log($"[IslandMigration] Policy 1: {policy1Agents.Count} agents");
            Debug.Log($"[IslandMigration] Policy 2: {policy2Agents.Count} agents");
            Debug.Log($"[IslandMigration] Migration enabled: {enableMigration}");
            Debug.Log($"[IslandMigration] Recording enabled: {recordMetrics}");
            Debug.Log($"[IslandMigration] ═══════════════════════════════════");
            Debug.Log($"[IslandMigration] ✅ Init Complete: {totalAgents} agents (P1:{policy1Agents.Count}, P2:{policy2Agents.Count})");*/

        }
        else
        {
            Debug.LogError("[IslandMigration] ❌ INITIALIZATION FAILED - No agents found!");
            enableMigration = false;
        }
    }

    

    private void OnDestroy()
    {
        if (swarmManager != null && eventSubscribed)
        {
            swarmManager.OnEpisodeEndEvent -= HandleSwarmEpisodeEnd;
            eventSubscribed = false;
            Debug.Log("[IslandMigration] Unsubscribed in OnDestroy()");
        }
    
    }

    /// <summary>
    /// Automatically discover agents and assign them to policies based on their behavior name
    /// </summary>
    private void DiscoverAndAssignAgents()
    {
        policy1Agents.Clear();
        policy2Agents.Clear();

        //Debug.Log("[IslandMigration] Searching for PIEAS_UAV_LEARNER components...");

        // Find all agents in the scene
        var allAgents = FindObjectsOfType<PIEAS_UAV_LEARNER>();

        //Debug.Log($"[IslandMigration] Found {allAgents.Length} total UAV agents");

        if (allAgents.Length == 0)
        {
            Debug.LogError("[IslandMigration] ❌ No PIEAS_UAV_LEARNER agents found in scene!");
            Debug.LogError("[IslandMigration] Make sure your UAV agents have PIEAS_UAV_LEARNER component!");
            enableMigration = false;
            return;
        }

        // Check if SwarmManager has the agents list
        if (swarmManager != null && swarmManager.allUAVs != null)
        {
            //Debug.Log($"[IslandMigration] SwarmManager has {swarmManager.allUAVs.Count} agents registered");
        }

        // Try to assign by behavior name
        int assignedByName = 0;
        List<string> foundBehaviorNames = new List<string>();

        foreach (var agent in allAgents)
        {
            var behaviorParams = agent.GetComponent<BehaviorParameters>();
            if (behaviorParams == null)
            {
                Debug.LogWarning($"[IslandMigration] ⚠️ Agent {agent.name} missing BehaviorParameters component!");
                continue;
            }

            string behaviorName = behaviorParams.BehaviorName;

            // Track unique behavior names found
            if (!foundBehaviorNames.Contains(behaviorName))
            {
                foundBehaviorNames.Add(behaviorName);
            }

            // Assign to policy
            if (behaviorName == policy1BehaviorName)
            {
                policy1Agents.Add(agent);
                assignedByName++;
                if (assignedByName <= 3) // Only log first few
                {
                    //Debug.Log($"[IslandMigration] ✅ Assigned {agent.name} to Policy 1");
                }
            }
            else if (behaviorName == policy2BehaviorName)
            {
                policy2Agents.Add(agent);
                assignedByName++;
                if (assignedByName <= 3)
                {
                    //Debug.Log($"[IslandMigration] ✅ Assigned {agent.name} to Policy 2");
                }
            }
        }

        // Log what behavior names were found
        //Debug.Log($"[IslandMigration] Behavior names found in scene: {string.Join(", ", foundBehaviorNames)}");
        //Debug.Log($"[IslandMigration] Looking for: '{policy1BehaviorName}' and '{policy2BehaviorName}'");

        // If no agents matched by name, use 50/50 split as fallback
        if (assignedByName == 0)
        {
            Debug.LogWarning($"[IslandMigration] ⚠️ NO agents matched expected behavior names!");
            Debug.LogWarning($"[IslandMigration] Expected: '{policy1BehaviorName}' and '{policy2BehaviorName}'");
            Debug.LogWarning($"[IslandMigration] Found: {string.Join(", ", foundBehaviorNames)}");
            Debug.LogWarning($"[IslandMigration] Using 50/50 split as fallback...");

            // Split agents 50/50
            for (int i = 0; i < allAgents.Length; i++)
            {
                if (i < allAgents.Length / 2)
                {
                    policy1Agents.Add(allAgents[i]);
                }
                else
                {
                    policy2Agents.Add(allAgents[i]);
                }
            }

            //Debug.Log($"[IslandMigration] Split complete: P1={policy1Agents.Count}, P2={policy2Agents.Count}");
        }

        // Final report
        //Debug.Log($"[IslandMigration] ═══════════════════════════════");
        //Debug.Log($"[IslandMigration] AGENT ASSIGNMENT RESULTS:");
        //Debug.Log($"[IslandMigration]   Policy 1 ({policy1BehaviorName}): {policy1Agents.Count} agents");
        //Debug.Log($"[IslandMigration]   Policy 2 ({policy2BehaviorName}): {policy2Agents.Count} agents");
        //Debug.Log($"[IslandMigration]   Assignment method: {(assignedByName > 0 ? "By Behavior Name ✅" : "50/50 Split ⚠️")}");
        //Debug.Log($"[IslandMigration] ═══════════════════════════════");

        // Check if assignment failed
        if (policy1Agents.Count == 0 || policy2Agents.Count == 0)
        {
            Debug.LogError("[IslandMigration] ❌ One or both policies have NO agents!");
            Debug.LogError("[IslandMigration] Migration will be DISABLED");
            enableMigration = false;
        }
        else
        {
            Debug.Log("[IslandMigration] ✅ Agent assignment SUCCESSFUL!");
        }
    }


    
    private void OnEpisodeEnd()
    {
        /*if (!swarmManager.IsEpisodeTerminated())
        {
            return;
        }*/

        // Safety checks
        if (policy1Agents == null || policy2Agents == null)
        {
            Debug.LogWarning("[IslandMigration] Agent lists are null!");
            return;
        }

        if (policy1Agents.Count == 0 || policy2Agents.Count == 0)
        {
            Debug.LogWarning($"[IslandMigration] Empty agent lists! P1={policy1Agents.Count}, P2={policy2Agents.Count}");
            return;
        }

        // Update training phase
        UpdateTrainingPhase();
        
        // Update migration cooldown tracking
        episodesSinceLastMigration++;
        isInCooldownPeriod = (episodesSinceLastMigration < migrationCooldownEpisodes);
        
        // Send cooldown status to TensorBoard
        if (trackCooldownInMetrics && Academy.IsInitialized)
        {
            Academy.Instance.StatsRecorder.Add("Island/Migration_Cooldown_Active", isInCooldownPeriod ? 1f : 0f);
            Academy.Instance.StatsRecorder.Add("Island/Episodes_Since_Migration", episodesSinceLastMigration);
        }

        int currentInterval = GetDynamicMigrationInterval();

        // ✅ FIX: Evaluate EVERY episode (not just every 10)
        // This gives agents consistent feedback
        bool shouldEvaluate = true;  // Always evaluate
        bool shouldRecord = (currentEpisode % 2 == 0) || currentEpisode <= 10;  // Record metrics every 10
        bool shouldMigrate = (currentEpisode % currentInterval == 0);  // Migrate based on interval

        if (shouldEvaluate)
        {
            // Always evaluate performance
            EvaluatePolicies();
        }

        if (recordMetrics && shouldRecord)
        {
            //RecordMetrics();
            RecordMetrics(latestScoreP1, latestScoreP2);
        }

        // ═══════════════════════════════════════════════════════════════
        // ✅ EMERGENCY CHECK: Detect critical divergence FIRST
        // ═══════════════════════════════════════════════════════════════
        if (enableMigration && currentEpisode >= minEpisodesBeforeMigration)
        {
            if (DetectCriticalDivergence())
            {
                EmergencyIntervention();
                return;  // Skip normal migration this frame
            }
        }

        // Migration trigger (with grace period)
        if (enableMigration && currentEpisode >= minEpisodesBeforeMigration && shouldMigrate)
        {
            if (logMigrationEvents)
            {
                Debug.Log($"[IslandMigration] 🔄 Migration triggered at episode {currentEpisode}");
            }

            PerformMigration();
        }
    }

    /// <summary>
    /// Update the current training phase based on progress
    /// </summary>
    private void UpdateTrainingPhase()
    {
        float progress = (float)currentEpisode / totalEpisodes;

        TrainingPhase previousPhase = currentPhase;

        if (progress < explorationPhaseEnd)
        {
            currentPhase = TrainingPhase.Exploration;
        }
        else if (progress < comparisonPhaseEnd)
        {
            currentPhase = TrainingPhase.Comparison;
        }
        else
        {
            currentPhase = TrainingPhase.Convergence;
        }

        if (currentPhase != previousPhase && logMigrationEvents)
        {
            Debug.Log($"[IslandMigration] Phase Transition at Episode {currentEpisode}: " +
                     $"{previousPhase} → {currentPhase} (Progress: {progress:P1})");

            int newInterval = GetDynamicMigrationInterval();
            Debug.Log($"[IslandMigration] Migration interval adjusted: {newInterval} episodes");
        }
    }

    /// <summary>
    /// Main migration logic - orchestrates parameter exchange between policies
    /// </summary>
    private void PerformMigration()
    {
        Debug.Log($"<color=magenta><size=28> MIGRATION at Episode {currentEpisode} | Gap was {Mathf.Abs(policy1Performance.GetScore() - policy2Performance.GetScore()):F3} | Tau={GetAdaptiveTau(0.05f):F3}</size></color>");
        Academy.Instance.StatsRecorder.Add("Island/Migration_Event", 1f);        // sends a spike
        Academy.Instance.StatsRecorder.Add("Island/Migration_Episode", currentEpisode);
        Academy.Instance.StatsRecorder.Add("Island/Migration_Tau", GetAdaptiveTau(0.05f));
        // Evaluate both policies
        EvaluatePolicies();

        // Calculate migration strength (tau) based on phase
        float tau = CalculateMigrationStrength();

        // Execute migration based on strategy
        switch (migrationStrategy)
        {
            case MigrationStrategy.ScheduledAdaptive:
                ScheduledAdaptiveMigration(tau);
                break;
            case MigrationStrategy.PerformanceBased:
                PerformanceBasedMigration(tau);
                break;
            case MigrationStrategy.BidirectionalSymmetric:
                BidirectionalMigration(tau);
                break;
            case MigrationStrategy.WinnerTakesAll:
                WinnerTakesAllMigration(tau);
                break;
            case MigrationStrategy.Hybrid:
                HybridMigration(tau);
                break;
        }

        // Log migration event
        LogMigrationEvent(tau);
    }

    private void EvaluatePolicies()
    {
        if (swarmManager == null)
        {
            Debug.LogError("[IslandMigration] SwarmManager is NULL!");
            return;
        }
        // ✅ VALIDATION: Check if SwarmManager has success data
        int totalLastEpisodeSuccessful = 0;
        foreach (var agent in policy1Agents.Concat(policy2Agents))
        {
            if (agent != null && swarmManager.WasAgentSuccessfulLastEpisode(agent))
                totalLastEpisodeSuccessful++;
        }

        if (currentEpisode % 50 == 0)
        {
            Debug.Log($"[IslandMigration] Episode {currentEpisode}: {totalLastEpisodeSuccessful} total agents marked successful");
        }

        // Get authoritative episode stats from SwarmManager
        var stats = swarmManager.LastEpisodeStats;

        // === Policy 1 Advanced Evaluation ===
        float p1Reward = CalculateAverageReward(policy1Agents);
        float p1Success = CalculateSuccessRate(policy1Agents);
        float p1Steps = stats.steps;

        // NEW: Calculate Variance and Success-Conditioned Return for Policy 1
        var p1Advanced = GetPolicyAdvancedMetrics(policy1Agents);

        // ✅ UPDATED: Use RecordScore for EMA tracking
        float p1Score = GetMultiObjectiveScore(p1Reward, p1Success, p1Advanced.variance, p1Advanced.successReturn);
        policy1Performance.RecordScore(p1Score);

        // === Policy 2 Advanced Evaluation ===
        float p2Reward = CalculateAverageReward(policy2Agents);
        float p2Success = CalculateSuccessRate(policy2Agents);
        float p2Steps = stats.steps;

        // NEW: Calculate Variance and Success-Conditioned Return for Policy 2
        var p2Advanced = GetPolicyAdvancedMetrics(policy2Agents);

        // ✅ UPDATED: Use RecordScore for EMA tracking
        float p2Score = GetMultiObjectiveScore(p2Reward, p2Success, p2Advanced.variance, p2Advanced.successReturn);
        policy2Performance.RecordScore(p2Score);

        // Store the scores globally for this class
        latestScoreP1 = p1Score;
        latestScoreP2 = p2Score;

        // Store variances globally so migration can use them
        latestVarP1 = p1Advanced.variance;
        latestVarP2 = p2Advanced.variance;

        latestSuccessRetP1 = p1Advanced.successReturn;
        latestSuccessRetP2 = p2Advanced.successReturn;

        // Add reward statistics
        var p1Rewards = policy1Agents.Select(a => a.lastCompletedEpisodeReward).ToList();
        var p2Rewards = policy2Agents.Select(a => a.lastCompletedEpisodeReward).ToList();

        if (currentEpisode % 50 == 0)
        {
            Debug.Log($"[IslandMigration] Episode {currentEpisode} Reward Stats:");
            Debug.Log($"  P1: min={p1Rewards.Min():F2}, max={p1Rewards.Max():F2}, avg={p1Rewards.Average():F2}");
            Debug.Log($"  P2: min={p2Rewards.Min():F2}, max={p2Rewards.Max():F2}, avg={p2Rewards.Average():F2}");
            Debug.Log($"  P1 Variance: {latestVarP1:F1}, P2 Variance: {latestVarP2:F1}");
        }

        // === Logging ===
        if (logMigrationEvents && (currentEpisode % 50 == 0 || currentEpisode <= 20))
        {
            int p1SuccessCount = (int)(p1Success * policy1Agents.Count);
            int p2SuccessCount = (int)(p2Success * policy2Agents.Count);

            Debug.Log($"<color=cyan>[IslandMigration] Episode {currentEpisode} Advanced Performance:</color>");
            Debug.Log($"  Policy 1: {policy1Performance.GetSummary()}");
            Debug.Log($"  Policy 2: {policy2Performance.GetSummary()}");
            Debug.Log($"  [Swarm] Global: Success={stats.episodeSuccess}, Rate={stats.successRate:P0}, AvgReward={stats.avgReward:F2}");
        }
    }


    /*private void EvaluatePolicies()
    {
        if (swarmManager == null)
        {
            Debug.LogError("[IslandMigration] SwarmManager is NULL!");
            return;
        }

        // ✅ Get authoritative episode stats from SwarmManager
        var stats = swarmManager.LastEpisodeStats;

        // === Policy 1 ===
        float p1Reward = CalculateAverageReward(policy1Agents);
        float p1Success = CalculateSuccessRate(policy1Agents);   // ratio 0..1
        float p1Steps = stats.steps;                              // ✅ FROM SWARM
        bool p1HasSuccess = p1Success > 0.1f;

        policy1Performance.UpdatePerformance(p1Reward, p1HasSuccess, p1Steps);

        // === Policy 2 ===
        float p2Reward = CalculateAverageReward(policy2Agents);
        float p2Success = CalculateSuccessRate(policy2Agents);   // ratio 0..1
        float p2Steps = stats.steps;                              // ✅ FROM SWARM
        bool p2HasSuccess = p2Success > 0.1f;

        policy2Performance.UpdatePerformance(p2Reward, p2HasSuccess, p2Steps);

        // === Logging ===
        if (logMigrationEvents && (currentEpisode % 50 == 0 || currentEpisode <= 20))
        {
            int p1SuccessCount = (int)(p1Success * policy1Agents.Count);
            int p2SuccessCount = (int)(p2Success * policy2Agents.Count);

            Debug.Log($"[IslandMigration] Episode {currentEpisode} Performance:");
            Debug.Log($"  Policy 1: Reward={p1Reward:F2}, Success={p1SuccessCount}/{policy1Agents.Count} ({p1Success:P0}), Steps={p1Steps:F0}");
            Debug.Log($"  Policy 2: Reward={p2Reward:F2}, Success={p2SuccessCount}/{policy2Agents.Count} ({p2Success:P0}), Steps={p2Steps:F0}");

            Debug.Log($"  [Swarm] Global: Success={stats.episodeSuccess}, Rate={stats.successRate:P0}, Steps={stats.steps}, AvgReward={stats.avgReward:F2}");
        }
    }*/


    private float CalculateAverageReward(List<PIEAS_UAV_LEARNER> agents)
    {
        if (agents == null || agents.Count == 0) return 0f;

        // Direct access to the cached reward that was saved at the end of the previous mission.
        // This ensures Policy 1 and Policy 2 are evaluated on their unique performances.
        return agents
            .Where(a => a != null)
            .Average(a => a.lastCompletedEpisodeReward);
    }

    private float CalculateSuccessRate(List<PIEAS_UAV_LEARNER> agents)
    {
        if (agents == null || agents.Count == 0)
        {
            Debug.LogWarning("[IslandMigration] CalculateSuccessRate: No agents provided");
            return 0f;
        }

        if (swarmManager == null)
        {
            Debug.LogError("[IslandMigration] CalculateSuccessRate: SwarmManager is null!");
            return 0f;
        }

        int successful = 0;
        int total = 0;

        foreach (var agent in agents)
        {
            if (agent == null) continue;
            total++;

            // ✅ Use the authoritative SwarmManager success tracking
            bool hasReached = swarmManager.WasAgentSuccessfulLastEpisode(agent);

            if (hasReached)
            {
                successful++;

                // Debug logging for first few episodes
                /*if (currentEpisode <= 50)
                {
                    Debug.Log($"[IslandMigration] {agent.name} was successful last episode");
                }*/
            }
        }

        float successRate = total > 0 ? (float)successful / total : 0f;

        // ✅ Enhanced logging
        if (currentEpisode % 25 == 0 || currentEpisode <= 10)
        {
            Debug.Log($"[IslandMigration] Policy Success Rate: {successful}/{total} = {successRate:P0}");
        }

        return successRate;
    }


    private float CalculateAverageSteps(List<PIEAS_UAV_LEARNER> agents)
    {
        if (agents.Count == 0) return 0f;
        return agents.Where(a => a != null).Average(a => (float)a.StepCount);
    }

    private float NormalizeRewardSigmoid(float rawReward)
    {
        // A scale factor of 50.0 is used to keep the gradient useful for your typical reward range
        float scale = 50.0f;
        return 1.0f / (1.0f + Mathf.Exp(-rawReward / scale));
    }

    private float GetMovingAverageReward(Queue<float> history, float newReward)
    {
        history.Enqueue(newReward);
        if (history.Count > HISTORY_WINDOW) history.Dequeue();
        return history.Average();
    }

    private (float variance, float successReturn) GetPolicyAdvancedMetrics(List<PIEAS_UAV_LEARNER> agents)
    {
        if (agents == null || agents.Count == 0) return (0f, 0f);

        var rewards = agents.Select(a => a.lastCompletedEpisodeReward).ToList();
        float avg = rewards.Average();

        // Variance: Measure of stability/spread in agent performance
        float variance = (float)rewards.Select(r => Mathf.Pow(r - avg, 2)).Average();

        // Success-Conditioned Return: Average reward for only successful agents
        var successfulRewards = agents
            .Where(a => swarmManager != null && swarmManager.WasAgentSuccessfulLastEpisode(a))
            .Select(a => a.lastCompletedEpisodeReward)
            .ToList();

        float successReturn = successfulRewards.Count > 0 ? successfulRewards.Average() : 0f;

        return (variance, successReturn);
    }

    private float GetMultiObjectiveScore(float avgReward, float successRate, float variance, float successReturn)
    {
        // 1. Normalize Reward component (0 to 1)
        float normReward = NormalizeRewardSigmoid(avgReward);

        // 2. Normalize Success Return (Average reward when winning)
        float normSuccessReturn = NormalizeRewardSigmoid(successReturn);

        // 3. Penalty for High Variance (Stable policies are better donors)
        //float stabilityPenalty = Mathf.Clamp01(variance / 500f) * 0.1f;
        float stabilityPenalty = Mathf.Clamp01(variance / maxExpectedVariance) * variancePenaltyWeight;

        // Weights: 50% Reward, 30% Success Rate, 20% Quality of Success
        float score = (normReward * 0.4f) + (successRate * 0.4f) + (normSuccessReturn * 0.2f);

        return score - stabilityPenalty;
    }

    /// <summary>
    /// Calculate tau (migration strength) based on current phase
    /// </summary>
    private float CalculateMigrationStrength()
    {
        float progress = (float)currentEpisode / totalEpisodes;

        switch (currentPhase)
        {
            case TrainingPhase.Exploration:
                return explorationTau;

            case TrainingPhase.Comparison:
                // Linear interpolation within comparison phase
                float comparisonProgress = (progress - explorationPhaseEnd) /
                                          (comparisonPhaseEnd - explorationPhaseEnd);
                return Mathf.Lerp(comparisonTauStart, comparisonTauEnd, comparisonProgress);

            case TrainingPhase.Convergence:
                // Linear interpolation within convergence phase
                float convergenceProgress = (progress - comparisonPhaseEnd) /
                                           (1.0f - comparisonPhaseEnd);
                return Mathf.Lerp(convergenceTauStart, convergenceTauEnd, convergenceProgress);

            default:
                return explorationTau;
        }
    }

    #region Migration Strategies

    /// <summary>
    /// Scheduled Adaptive Migration: Changes behavior based on training phase
    /// </summary>
    private void ScheduledAdaptiveMigration(float tau)
    {
        switch (currentPhase)
        {
            case TrainingPhase.Exploration:
                // Weak bidirectional migration
                BidirectionalMigration(tau);
                break;

            case TrainingPhase.Comparison:
                // Performance-weighted migration
                PerformanceBasedMigration(tau);
                break;

            case TrainingPhase.Convergence:
                // Winner-takes-all migration
                WinnerTakesAllMigration(tau);
                break;
        }
    }

    /// <summary>
    /// Bidirectional Migration: Both policies exchange equally
    /// </summary>
    private void BidirectionalMigration(float tau)
    {
        // NOTE: In Unity ML-Agents, we cannot directly access/modify network parameters
        // This is a conceptual implementation showing the logic
        // Actual implementation would require Python API integration

        float adaptiveTau = GetAdaptiveTau(tau);  // ← ADD THIS
        // ✅ ACTUAL MIGRATION
        
        if (logMigrationEvents)
        {
            Debug.Log($"[IslandMigration] Bidirectional migration (tau={adaptiveTau:F3}): UAVs reassigned, no parameters exchanged");
        }


        if (PerformActualAgentMigration(adaptiveTau, out int winner))
            LogMigrationIntent("bidirectional", adaptiveTau, -1);
    }

    /// <summary>
    /// Adjusts migration strength based on current entropy to prevent collapse
    /// </summary>
    private float GetAdaptiveTau(float baseTau)
    {
        if (!enableEntropyAwareMigration) return baseTau;

        // Estimate current entropy from agent behavior
        float avgEntropy = EstimateCurrentEntropy();

        // Store in history for smoothing
        recentEntropies.Enqueue(avgEntropy);
        if (recentEntropies.Count > ENTROPY_HISTORY_SIZE)
            recentEntropies.Dequeue();

        // Use smoothed entropy
        float smoothedEntropy = recentEntropies.Count > 0 ?
                               recentEntropies.Average() : avgEntropy;

        // If entropy is critically low, reduce migration strength dramatically
        if (smoothedEntropy < minEntropyThreshold)
        {
            float entropyScale = Mathf.Max(0.1f, smoothedEntropy / minEntropyThreshold);
            float reducedTau = baseTau * entropyScale;

            if (logMigrationEvents && currentEpisode % 100 == 0)
            {
                Debug.Log($"[IslandMigration] LOW ENTROPY DETECTED! " +
                         $"Reducing tau: {baseTau:F3} → {reducedTau:F3} " +
                         $"(entropy={smoothedEntropy:F3})");
            }

            return reducedTau;
        }

        // During early training, be extra conservative
        float progress = GetTrainingProgress();
        if (progress < entropyGracePeriod)
        {
            float graceFactor = 0.5f + (progress / entropyGracePeriod) * 0.5f; // 0.5 → 1.0
            return baseTau * graceFactor;
        }

        return baseTau;
    }

    // ═══════════════════════════════════════════════════════════════
    // EMERGENCY DIVERGENCE DETECTION & INTERVENTION
    // ═══════════════════════════════════════════════════════════════

    /// <summary>
    /// Detect if one policy has diverged critically from the other
    /// Triggers emergency migration to prevent collapse
    /// </summary>
    private bool DetectCriticalDivergence()
    {
        // Don't check during warm-up
        if (currentEpisode < minEpisodesBeforeMigration)
            return false;

        // Don't trigger if recently had emergency (prevent thrashing)
        if (currentEpisode - lastSuccessfulMigrationEpisode < emergencyCooldown)
            return false;

        float score1 = policy1Performance.GetScore();
        float score2 = policy2Performance.GetScore();

        // ═══════════════════════════════════════════════════════════════
        // CONDITION 1: Adaptive divergence threshold
        // ═══════════════════════════════════════════════════════════════
        float scoreDiff = Mathf.Abs(score1 - score2);
        float avgScore = (score1 + score2) / 2f;

        // Avoid division by zero and handle negative rewards
        float divergenceRatio;
        if (Mathf.Abs(avgScore) < 1f)
        {
            // For small/negative scores, use absolute difference
            divergenceRatio = scoreDiff / 100f;  // Normalize to reasonable range
        }
        else
        {
            divergenceRatio = scoreDiff / Mathf.Abs(avgScore);
        }

        // Adaptive threshold based on training phase
        bool isLateTraining = currentEpisode > lateTrainingEpisode;
        float divergenceThreshold = isLateTraining ? divergenceThresholdLate : divergenceThresholdEarly;

        if (divergenceRatio > divergenceThreshold)
        {
            Debug.LogWarning($"<color=orange>[DIVERGENCE] Gap: {divergenceRatio:P0} (threshold: {divergenceThreshold:P0})</color>");
            Debug.LogWarning($"<color=orange>  Policy1: {score1:F1}, Policy2: {score2:F1}</color>");
            return true;
        }

        // ═══════════════════════════════════════════════════════════════
        // CONDITION 2: Adaptive stagnation detection
        // ═══════════════════════════════════════════════════════════════
        int stagnationThreshold = isLateTraining ? stagnationThresholdLate : stagnationThresholdEarly;
        int episodesStagnant = currentEpisode - lastSuccessfulMigrationEpisode;

        if (episodesStagnant > stagnationThreshold)
        {
            // Additional check: Is performance actually stuck?
            float recentImprovement = CalculateRecentImprovement();

            if (recentImprovement < 0.05f)  // Less than 5% improvement recently
            {
                Debug.LogWarning($"<color=orange>[STAGNATION] No improvement for {episodesStagnant} episodes</color>");
                Debug.LogWarning($"<color=orange>  Recent improvement: {recentImprovement:P1}</color>");
                return true;
            }
        }

        // ═══════════════════════════════════════════════════════════════
        // CONDITION 3: One policy collapsing (sudden drop)
        // ═══════════════════════════════════════════════════════════════
        float policy1Trend = policy1Performance.GetRecentTrend();
        float policy2Trend = policy2Performance.GetRecentTrend();

        // If one policy is rapidly declining while other is stable/improving
        if (policy1Trend < -0.3f && policy2Trend > -0.1f)
        {
            Debug.LogWarning($"<color=red>[COLLAPSE] Policy1 declining rapidly! Trend: {policy1Trend:F2}</color>");
            return true;
        }
        if (policy2Trend < -0.3f && policy1Trend > -0.1f)
        {
            Debug.LogWarning($"<color=red>[COLLAPSE] Policy2 declining rapidly! Trend: {policy2Trend:F2}</color>");
            return true;
        }

        return false;
    }

    /// <summary>
    /// Execute emergency migration: migrate agents from weaker to stronger policy
    /// More aggressive than normal migration to escape local minima
    /// </summary>
    private void EmergencyIntervention()
    {
        Debug.Log("<color=red>╔════════════════════════════════════════╗</color>");
        Debug.Log("<color=red>║     EMERGENCY MIGRATION TRIGGERED      ║</color>");
        Debug.Log("<color=red>╚════════════════════════════════════════╝</color>");

        // Store pre-migration scores for tracking
        preMigrationScore1 = policy1Performance.GetScore();
        preMigrationScore2 = policy2Performance.GetScore();

        float score1 = preMigrationScore1;
        float score2 = preMigrationScore2;

        // Identify weaker and stronger policies
        bool policy1IsWeaker = score1 < score2;
        List<PIEAS_UAV_LEARNER> weakerPolicy = policy1IsWeaker ? policy1Agents : policy2Agents;
        List<PIEAS_UAV_LEARNER> strongerPolicy = policy1IsWeaker ? policy2Agents : policy1Agents;
        string strongerBehavior = policy1IsWeaker ? policy2BehaviorName : policy1BehaviorName;
        string weakerBehavior = policy1IsWeaker ? policy1BehaviorName : policy2BehaviorName;

        // ═══════════════════════════════════════════════════════════════
        // CALCULATE MIGRATION COUNT (conservative!)
        // ═══════════════════════════════════════════════════════════════

        // Base: 20% of weaker policy (conservative for emergency)
        int baseCount = Mathf.FloorToInt(weakerPolicy.Count * emergencyMigrationRate);

        // Cap at maxAgentsPerMigration to prevent instability
        int numToMigrate = Mathf.Clamp(baseCount, 1, maxAgentsPerMigration);

        // Reduce if we've had consecutive failed migrations
        if (consecutiveFailedMigrations > 0)
        {
            numToMigrate = Mathf.Max(1, numToMigrate - consecutiveFailedMigrations);
            Debug.Log($"<color=yellow>  Reduced migration due to {consecutiveFailedMigrations} failed attempts</color>");
        }

        // ═══════════════════════════════════════════════════════════════
        // SELECT AGENTS TO MIGRATE (use EMA, not single episode)
        // ═══════════════════════════════════════════════════════════════

        var agentsToMigrate = weakerPolicy
            .Where(a => a != null && a.gameObject.activeInHierarchy)
            .OrderBy(a => a.GetEMAReward())  // Use smoothed reward!
            .Take(numToMigrate)
            .ToList();

        // ═══════════════════════════════════════════════════════════════
        // PERFORM MIGRATION
        // ═══════════════════════════════════════════════════════════════

        int migratedCount = 0;
        foreach (var agent in agentsToMigrate)
        {
            var bp = agent.GetComponent<BehaviorParameters>();
            if (bp != null && bp.BehaviorName == weakerBehavior)
            {
                // Store migration metadata
                agent.previousBehaviorName = bp.BehaviorName;
                agent.migrationEpisode = currentEpisode;

                // Migrate
                //bp.BehaviorName = strongerBehavior;
                SwitchBehavior(agent, bp, strongerBehavior);

                migratedCount++;

                // Update agent lists
                weakerPolicy.Remove(agent);
                strongerPolicy.Add(agent);

                // Reset EMA after migration (fresh start with new policy)
                agent.ResetEMAReward();

                if (logMigrationEvents && migratedCount <= 3)
                {
                    Debug.Log($"  → {agent.name} migrated to {strongerBehavior}");
                }
            }
        }

        Debug.Log($"<color=red>🚨 EMERGENCY: {migratedCount} agents migrated</color>");
        Debug.Log($"<color=yellow>  Weaker ({weakerBehavior}): {score1:F1} → {weakerPolicy.Count} agents</color>");
        Debug.Log($"<color=green>  Stronger ({strongerBehavior}): {score2:F1} → {strongerPolicy.Count} agents</color>");

        // Update tracking
        lastSuccessfulMigrationEpisode = currentEpisode;
        episodesSinceLastMigration = 0;

        // Record to TensorBoard
        if (Academy.IsInitialized)
        {
            Academy.Instance.StatsRecorder.Add("Island/Emergency_Intervention", 1f);
            Academy.Instance.StatsRecorder.Add("Island/Emergency_Agents_Migrated", migratedCount);
        }

        emergencyInterventionCount++;
    }

    /// <summary>
    /// Calculate recent improvement trend (0 = no change, 1.0 = 100% improvement)
    /// </summary>
    private float CalculateRecentImprovement()
    {
        // Compare last 50 episodes vs previous 50 episodes
        float recentAvg = (policy1Performance.GetRecentScore(50) + policy2Performance.GetRecentScore(50)) / 2f;
        float previousAvg = (policy1Performance.GetPreviousScore(100, 50) + policy2Performance.GetPreviousScore(100, 50)) / 2f;

        if (Mathf.Abs(previousAvg) < 1f)
            return recentAvg - previousAvg;  // Absolute improvement for small values

        return (recentAvg - previousAvg) / Mathf.Abs(previousAvg);  // Relative improvement
    }
    private int GetDynamicMigrationInterval()
    {
        if (!useDynamicInterval)
            return baseMigrationInterval;  // Use fixed interval if dynamic disabled

        switch (currentPhase)
        {
            case TrainingPhase.Exploration:
                //return 300;  // ~8 migrations, 10% disturbance (15/150)
                return explorationInterval;

            case TrainingPhase.Comparison:
                return 250;  // ~7 migrations, 12% disturbance (15/125)
                return comparisonInterval;

            case TrainingPhase.Convergence:
                return 200;  // ~4 migrations, 15% disturbance (15/100)
                return convergenceInterval;

            default:
                return baseMigrationInterval;
        }
    }

    /// <summary>
    /// Estimates current entropy from agent action variance
    /// Higher variance = higher entropy = more exploration
    /// </summary>
    private float EstimateCurrentEntropy()
    {
        float totalVariance = 0f;
        float totalVelocity = 0f;
        int count = 0;

        // Check all agents in both policies
        foreach (var agent in policy1Agents.Concat(policy2Agents))
        {
            if (agent == null || agent.UAV == null) continue;

            var rb = agent.UAV.GetComponent<Rigidbody>();
            if (rb == null) continue;

            // Use velocity magnitude as exploration proxy
            float velocityMag = rb.linearVelocity.magnitude;
            totalVelocity += velocityMag;
            count++;

            //float maxSpeed = PIEAS_UAV._speed > 0 ? agent._speed : 10f;
            //float speedRatio = velocityMag / maxSpeed;

            // Add to variance calculation
            //totalVariance += speedRatio;
            //count++;
        }

        if (count == 0) return 0.5f; // Default moderate value

        //float avgVariance = totalVariance / count;
        float avgVelocity = totalVelocity / count;

        // Convert to entropy-like scale (0-2)

        // Typical UAV velocity ranges 0-15 m/s, normalize to ~0-12
        float normalizedVelocity = avgVelocity / 12f;

        // Higher velocity variance → higher entropy
        float estimatedEntropy = Mathf.Log(1f + normalizedVelocity * 5f);

        // Clamp to reasonable range
        return Mathf.Clamp(estimatedEntropy, 0f, 2f);
    }






    /// <summary>
    /// Performance-Based Migration: Better policy influences weaker one more
    /// </summary>
    private void PerformanceBasedMigration(float tau)
    {

        float adaptiveTau = GetAdaptiveTau(tau);

        float score1 = policy1Performance.GetScore();
        float score2 = policy2Performance.GetScore();

        float total = score1 + score2 + 1e-6f;
        float weight1 = score1 / total;
        float weight2 = score2 / total;

        float tau1 = adaptiveTau * weight2; // Policy 1 learns from Policy 2
        float tau2 = adaptiveTau * weight1; // Policy 2 learns from Policy 1

        if (logMigrationEvents)
        {
            Debug.Log($"[IslandMigration] Performance-Based Migration");
            Debug.Log($"  Policy 1 ← Policy 2 (tau={tau1:F3}, weight={weight2:F3})");
            Debug.Log($"  Policy 2 ← Policy 1 (tau={tau2:F3}, weight={weight1:F3})");
        }
        // ✅ ACTUAL MIGRATION
        //PerformActualAgentMigration(adaptiveTau);

        //LogMigrationIntent("performance_based", tau1, score1 > score2 ? 1 : 2);

        if (PerformActualAgentMigration(adaptiveTau, out int winner)) LogMigrationIntent("performance_based", tau1, winner);
    }

    /// <summary>
    /// Winner-Takes-All Migration: Only best policy influences the other
    /// </summary>
    private void WinnerTakesAllMigration(float tau)
    {
        float adaptiveTau = GetAdaptiveTau(tau);  // ← ADD THIS

        float score1 = policy1Performance.GetScore();
        float score2 = policy2Performance.GetScore();

        int winnerPolicy = score1 > score2 ? 1 : 2;
        string winnerName = winnerPolicy == 1 ? policy1BehaviorName : policy2BehaviorName;

        if (logMigrationEvents)
        {
            Debug.Log($"[IslandMigration] Winner-Takes-All Migration " +
                     $"(base tau={tau:F3}, adaptive tau={adaptiveTau:F3})");  // ← MODIFY THIS
            Debug.Log($"  Winner: Policy {winnerPolicy} ({winnerName}) " +
                     $"(Score: {(winnerPolicy == 1 ? score1 : score2):F2})");
            Debug.Log($"  {(winnerPolicy == 1 ? "Policy 2" : "Policy 1")} ← " +
                     $"{(winnerPolicy == 1 ? "Policy 1" : "Policy 2")}");
        }
        // ✅ ACTUAL MIGRATION
        if (PerformActualAgentMigration(adaptiveTau, out int winner)) LogMigrationIntent("winner_takes_all", adaptiveTau, winner);
    }

    /// <summary>
    /// Hybrid Migration: Combines multiple strategies
    /// </summary>
    private void HybridMigration(float tau)
    {
        float adaptiveTau = GetAdaptiveTau(tau);  // ← ADD THIS
        // Combine ring (bidirectional) and elite (winner) migration
        float ringTau = adaptiveTau * 0.3f;
        float eliteTau = adaptiveTau * 0.7f;

        if (logMigrationEvents)
        {
            Debug.Log($"[IslandMigration] Hybrid Migration " +
                 $"(base tau={tau:F3}, adaptive tau={adaptiveTau:F3})");
            Debug.Log($"  Ring component (tau={ringTau:F3})");
            Debug.Log($"  Elite component (tau={eliteTau:F3})");
        }

        // Execute bidirectional
        BidirectionalMigration(ringTau);

        // Then execute winner-takes-all
        WinnerTakesAllMigration(eliteTau);
    }

    #endregion

    /// Re-register the agent under a new behavior so the trainer sees a clean
    /// "leave old behavior / join new behavior" instead of a mid-stream switch.
    private void SwitchBehavior(PIEAS_UAV_LEARNER agent, BehaviorParameters bp, string newBehavior)
    {
        if (agent == null || bp == null || bp.BehaviorName == newBehavior) return;
        agent.enabled = false;          // ends the agent cleanly under the old behavior
        bp.BehaviorName = newBehavior;
        agent.enabled = true;           // registers it again under the new behavior
    }
    private bool PerformActualAgentMigration(float tau, out int winner)
    {
        winner = -1;
        
        // ═══════════════════════════════════════════════════════════════
        // SAFETY CHECKS
        // ═══════════════════════════════════════════════════════════════
        if (policy1Agents.Count == 0 || policy2Agents.Count == 0)
        {
            Debug.LogWarning($"[IslandMigration] Migration aborted: P1={policy1Agents.Count} P2={policy2Agents.Count}");
            return false;
        }

        if (tau <= 0f)
        {
            Debug.LogWarning($"[IslandMigration] Migration aborted: tau={tau} <= 0");
            return false;
        }

        Debug.Log($"[IslandMigration] Starting migration with tau={tau:F4}, P1={policy1Agents.Count} P2={policy2Agents.Count}");

        // ═══════════════════════════════════════════════════════════════
        // DIVERSITY GUARD - Strict minimum enforcement
        // Transfers STRONG agents to underpopulated policy
        // ═══════════════════════════════════════════════════════════════
        const int MIN_AGENTS_PER_ISLAND = 7; //4
        const float MIN_BALANCE_RATIO = 0.40f;//0.25

        int total = policy1Agents.Count + policy2Agents.Count;
        int minAllowed = Mathf.Max(MIN_AGENTS_PER_ISLAND, Mathf.CeilToInt(total * MIN_BALANCE_RATIO));

        int p1Count = policy1Agents.Count;
        int p2Count = policy2Agents.Count;

        List<PIEAS_UAV_LEARNER> underpopulated = p1Count < p2Count ? policy1Agents : policy2Agents;
        List<PIEAS_UAV_LEARNER> overpopulated = p1Count < p2Count ? policy2Agents : policy1Agents;
        string underpopulatedBehavior = p1Count < p2Count ? policy1BehaviorName : policy2BehaviorName;

        bool guardrailTriggered = false;

        if (underpopulated.Count < minAllowed && overpopulated.Count > minAllowed + 1)
        {
            int needed = minAllowed - underpopulated.Count;
            int canGive = Mathf.Min(needed, overpopulated.Count - minAllowed);
            canGive = Mathf.Min(canGive, 3);  // Cap at 3 per event

            if (canGive > 0)
            {
                // Move STRONGEST agents to help losing policy recover
                var toMove = overpopulated
                    .Where(a => a != null)
                    .OrderByDescending(a => a.GetEMAReward())
                    .Take(canGive)
                    .ToList();

                foreach (var agent in toMove)
                {
                    var bp = agent.GetComponent<BehaviorParameters>();
                    if (bp == null) continue;

                    //bp.BehaviorName = underpopulatedBehavior;
                    SwitchBehavior(agent, bp, underpopulatedBehavior);
                    overpopulated.Remove(agent);
                    underpopulated.Add(agent);
                    agent.ResetEMAReward();
                }

                Debug.Log($"<color=lime>[Diversity Guard] Sent {toMove.Count} STRONG agents → underpopulated island " +
                         $"(P1={policy1Agents.Count}, P2={policy2Agents.Count})</color>");

                episodesSinceLastMigration = 0;
                isInCooldownPeriod = true;
                guardrailTriggered = true;

                // Return early - let rebalance stabilize before normal migration
                return false;
            }
        }

        // ═══════════════════════════════════════════════════════════════
        // CALCULATE SCORES & IDENTIFY POLICIES
        // ═══════════════════════════════════════════════════════════════
        float adjScore1 = ConfidenceAdjustedScore(latestScoreP1, latestVarP1, latestSuccessRetP1);
        float adjScore2 = ConfidenceAdjustedScore(latestScoreP2, latestVarP2, latestSuccessRetP2);
        
        bool policy1Better = adjScore1 > adjScore2;
        float performanceGap = Mathf.Abs(adjScore1 - adjScore2);

        List<PIEAS_UAV_LEARNER> losingAgents = policy1Better ? policy2Agents : policy1Agents;
        List<PIEAS_UAV_LEARNER> winningAgents = policy1Better ? policy1Agents : policy2Agents;
        string winningBehavior = policy1Better ? policy1BehaviorName : policy2BehaviorName;
        string losingBehavior = policy1Better ? policy2BehaviorName : policy1BehaviorName;

        // ═══════════════════════════════════════════════════════════════
        // BIDIRECTIONAL DIVERSITY INJECTION
        // Only runs if guardrail didn't trigger
        // Sends 1 STRONG agent to help underdog - prevents entropy collapse
        // ═══════════════════════════════════════════════════════════════
        if (!guardrailTriggered &&
            (currentPhase == TrainingPhase.Exploration || currentPhase == TrainingPhase.Comparison))
        {
            float prob = currentPhase == TrainingPhase.Exploration ? 0.30f : 0.15f;

            if (UnityEngine.Random.value < prob)
            {
                // Send strong agent from winner to help underdog
                var donor = policy1Better ? policy1Agents : policy2Agents;
                var receiver = policy1Better ? policy2Agents : policy1Agents;
                string receiverBehavior = policy1Better ? policy2BehaviorName : policy1BehaviorName;

                if (donor.Count > minAllowed + 3 && receiver.Count < total * 0.48f)
                {
                    var migrant = donor
                        .Where(a => a != null)
                        .OrderByDescending(a => a.GetEMAReward())  // Send strong agent
                        .FirstOrDefault();

                    if (migrant != null)
                    {
                        var bp = migrant.GetComponent<BehaviorParameters>();
                        if (bp != null)
                        {
                            //bp.BehaviorName = receiverBehavior;
                            SwitchBehavior(migrant, bp, receiverBehavior);
                            donor.Remove(migrant);
                            receiver.Add(migrant);
                            migrant.ResetEMAReward();

                            Debug.Log($"<color=cyan>[Diversity Injection] 1 strong agent → weaker island " +
                                     $"(P1={policy1Agents.Count}, P2={policy2Agents.Count})</color>");
                        }
                    }
                }
            }
        }

        // ═══════════════════════════════════════════════════════════════
        // CHECK THRESHOLDS
        // ═══════════════════════════════════════════════════════════════
        if (losingAgents.Count <= minAllowed)
        {
            Debug.Log($"[IslandMigration] Skipping migration: losingAgents ({losingAgents.Count}) at minimum ({minAllowed})");
            return false;
        }

        if (performanceGap < migrationThreshold)
        {
            if (logMigrationEvents)
            {
                Debug.Log($"[IslandMigration] Scores | " +
                         $"P1 mean={latestScoreP1:F3} var={latestVarP1:F1} adj={adjScore1:F3} | " +
                         $"P2 mean={latestScoreP2:F3} var={latestVarP2:F1} adj={adjScore2:F3} | " +
                         $"Gap={performanceGap:F3} < threshold={migrationThreshold}");
            }
            return false;
        }

        // ═══════════════════════════════════════════════════════════════
        // CALCULATE MIGRATION COUNT
        // ═══════════════════════════════════════════════════════════════
        int numToMigrate = Mathf.Max(1, Mathf.FloorToInt(losingAgents.Count * tau));

        // Soft exponential cap based on performance gap
        int softCap = 1 + Mathf.FloorToInt(Mathf.Log(1 + performanceGap * 10));
        numToMigrate = Mathf.Min(numToMigrate, softCap);

        // Hard cap: max 10% of losing policy per migration
        int maxMigrationAllowed = Mathf.Max(1, Mathf.FloorToInt(losingAgents.Count * 0.10f));
        numToMigrate = Mathf.Min(numToMigrate, maxMigrationAllowed);

        // Never go below minimum agents per policy
        int maxCanLeave = losingAgents.Count - minAllowed;
        numToMigrate = Mathf.Clamp(numToMigrate, 0, maxCanLeave);

        if (numToMigrate <= 0)
        {
            Debug.Log($"[IslandMigration] numToMigrate=0, skipping (maxCanLeave={maxCanLeave})");
            return false;
        }

        Debug.Log($"[IslandMigration] numToMigrate={numToMigrate} (softCap={softCap}, max10%={maxMigrationAllowed}, maxCanLeave={maxCanLeave})");

        // ═══════════════════════════════════════════════════════════════
        // PERFORM NORMAL MIGRATION
        // Worst performers leave losing policy
        // ═══════════════════════════════════════════════════════════════
        var agentsToMigrate = losingAgents
            .Where(a => a != null)
            .OrderBy(a => a.GetEMAReward())  // Worst performers leave
            .Take(numToMigrate)
            .ToList();

        // Reset cooldown tracking
        episodesSinceLastMigration = 0;
        isInCooldownPeriod = true;

        int migratedCount = 0;
        foreach (var agent in agentsToMigrate)
        {
            var behaviorParams = agent.GetComponent<BehaviorParameters>();
            if (behaviorParams == null) continue;

            // Store migration metadata
            agent.previousBehaviorName = behaviorParams.BehaviorName;
            agent.migrationEpisode = currentEpisode;

            // Perform migration
            //behaviorParams.BehaviorName = winningBehavior;
            SwitchBehavior(agent, behaviorParams, winningBehavior);

            // Update agent lists
            losingAgents.Remove(agent);
            winningAgents.Add(agent);
            migratedCount++;

            // Reset agent's EMA after migration (fresh start on new policy)
            agent.ResetEMAReward();

            if (logMigrationEvents && migratedCount <= 3)
            {
                Debug.Log($"<color=magenta>[Migration] {agent.name} switched to {winningBehavior} " +
                         $"(EMA was {agent.GetEMAReward():F1})</color>");
            }
        }

        // Log results
        if (logMigrationEvents)
        {
            string direction = policy1Better ? "P2 → P1" : "P1 → P2";
            Debug.Log($"<color=magenta>[Migration] ✅ {migratedCount} agents migrated ({direction}) | Gap: {performanceGap:F3}</color>");
            Debug.Log($"<color=yellow>[Migration] New counts: P1={policy1Agents.Count}, P2={policy2Agents.Count}</color>");
            Debug.Log($"<color=yellow>[Migration] ⏳ Cooldown period started: {migrationCooldownEpisodes} episodes</color>");
        }

        // Record results to TensorBoard
        if (Academy.IsInitialized)
        {
            var stats = Academy.Instance.StatsRecorder;
            stats.Add("Island/Agents_Migrated_Count", migratedCount);
            stats.Add("Island/Final_Selection_Gap", performanceGap);
        }
        if (migratedCount == 0)
            return false;               // no UAV actually moved

        winner = policy1Better ? 1 : 2; // same comparison that decided the direction
        return true;
    }

    /*private void PerformActualAgentMigration(float tau)
    {
        // Safety checks
        if (policy1Agents.Count == 0 || policy2Agents.Count == 0) return;
        if (tau <= 0f) return;

        // Determine better policy
        float score1 = policy1Performance.GetScore();
        float score2 = policy2Performance.GetScore();
        bool policy1Better = score1 > score2;

        // Require minimum score difference (prevent thrashing)
        //if (Mathf.Abs(score1 - score2) < 0.5f) return;
        // Use the adjustable threshold from the Inspector
        if (Mathf.Abs(score1 - score2) < migrationThreshold)
        {
            if (logMigrationEvents)
                Debug.Log($"[IslandMigration] Gap {Mathf.Abs(score1 - score2):F3} < threshold {migrationThreshold}. Skipping migration.");
            return;
        }

        // Identify losing and winning policies
        List<PIEAS_UAV_LEARNER> losingAgents = policy1Better ? policy2Agents : policy1Agents;
        List<PIEAS_UAV_LEARNER> winningAgents = policy1Better ? policy1Agents : policy2Agents;
        string winningBehavior = policy1Better ? policy1BehaviorName : policy2BehaviorName;

        // Calculate agents to migrate
        int numToMigrate = Mathf.FloorToInt(losingAgents.Count * tau);
        numToMigrate = Mathf.Clamp(numToMigrate, 0, losingAgents.Count - 1); // Keep ≥1 in losing

        if (numToMigrate == 0) return;

        // Select worst performers
        var agentsToMigrate = losingAgents
            .Where(a => a != null)
            .OrderBy(a => a.GetCumulativeReward())
            .Take(numToMigrate)
            .ToList();

        // Migrate agents
        int migratedCount = 0;
        foreach (var agent in agentsToMigrate)
        {
            var behaviorParams = agent.GetComponent<BehaviorParameters>();
            if (behaviorParams == null) continue;

            // Switch to winning network
            behaviorParams.BehaviorName = winningBehavior;

            // Update lists
            losingAgents.Remove(agent);
            winningAgents.Add(agent);
            migratedCount++;

            if (logMigrationEvents && migratedCount <= 3)
            {
                Debug.Log($"[Migration]   • {agent.name} → {winningBehavior}");
            }
        }

        // Log results
        if (logMigrationEvents)
        {
            string direction = policy1Better ? "P2→P1" : "P1→P2";
            Debug.Log($"[Migration] ✅ {migratedCount} agents migrated ({direction})");
            Debug.Log($"[Migration]    P1: {policy1Agents.Count} agents (Score: {score1:F2})");
            Debug.Log($"[Migration]    P2: {policy2Agents.Count} agents (Score: {score2:F2})");
        }

        // Record to TensorBoard
        if (Academy.IsInitialized)
        {
            var stats = Academy.Instance.StatsRecorder;
            stats.Add("Island/Agents_Migrated", migratedCount);
            stats.Add("Island/Policy1_Agent_Count", policy1Agents.Count);
            stats.Add("Island/Policy2_Agent_Count", policy2Agents.Count);
        }
    }*/



    /// <summary>
    /// Log migration intent for Python trainer to execute
    /// </summary>
    private void LogMigrationIntent(string strategyName, float tau, int winnerPolicy)
    {
        // This creates a file that the Python trainer can read
        string migrationData = $"{currentEpisode},{strategyName},{tau},{winnerPolicy}," +
                              $"{policy1Performance.GetScore()},{policy2Performance.GetScore()}";

        // Write to a file that Python trainer monitors
        string path = Application.dataPath + "/../migration_commands.txt";
        System.IO.File.AppendAllText(path, migrationData + "\n");
        Debug.Log($"[MigrationFile] wrote '{migrationData}' to {System.IO.Path.GetFullPath(path)}");
    }




    /// <summary>
    /// Log detailed migration event for analysis
    /// </summary>
    private void LogMigrationEvent(float tau)
    {
        totalMigrations++;
        lastMigrationTau = tau;

        // Record migration event to TensorBoard
        if (Academy.IsInitialized)
        {
            var statsRecorder = Academy.Instance.StatsRecorder;

            // Binary indicator that migration happened
            statsRecorder.Add("Island/Migration_Event", 1.0f);

            // Migration strength
            statsRecorder.Add("Island/Migration_Tau", tau);

            // Current episode when migration happened
            statsRecorder.Add("Island/Migration_Episode", currentEpisode);

            // Scores before migration
            statsRecorder.Add("Island/Pre_Migration_Policy1_Score", policy1Performance.GetScore());
            statsRecorder.Add("Island/Pre_Migration_Policy2_Score", policy2Performance.GetScore());
            statsRecorder.Add("Island/Pre_Migration_Gap",
                Mathf.Abs(policy1Performance.GetScore() - policy2Performance.GetScore()));
        }

        // Console logging
        if (logMigrationEvents)
        {
            Debug.Log($"╔═══════════════════════════════════════════════════════╗");
            Debug.Log($"║ MIGRATION EVENT #{totalMigrations}");
            Debug.Log($"╠═══════════════════════════════════════════════════════╣");
            Debug.Log($"║ Episode: {currentEpisode}");
            Debug.Log($"║ Phase: {currentPhase}");
            Debug.Log($"║ Tau (Strength): {tau:F4}");
            Debug.Log($"╠═══════════════════════════════════════════════════════╣");
            Debug.Log($"║ Policy 1 Score: {policy1Performance.GetScore():F3}");
            Debug.Log($"║ Policy 2 Score: {policy2Performance.GetScore():F3}");
            Debug.Log($"║ Performance Gap: {Mathf.Abs(policy1Performance.GetScore() - policy2Performance.GetScore()):F3}");
            Debug.Log($"╚═══════════════════════════════════════════════════════╝");
        }

        migrationHistory.Add(new MigrationEvent
        {
            episode = currentEpisode,
            phase = currentPhase,
            tau = tau,
            policy1Score = policy1Performance.GetScore(),
            policy2Score = policy2Performance.GetScore(),
            winnerPolicy = policy1Performance.GetScore() > policy2Performance.GetScore() ? "Policy1" : "Policy2",
            diversityBefore = Mathf.Abs(policy1Performance.GetScore() - policy2Performance.GetScore()),
            diversityAfter = 0f // Will be updated in next evaluation
        });
    }


    //Get current training progress (0.0 to 1.0)
   
    public float GetTrainingProgress()
    {
        return (float)currentEpisode / totalEpisodes;
    }

    /// <summary>
    /// Get current training phase
    /// </summary>
    public TrainingPhase GetCurrentPhase()
    {
        return currentPhase;
    }

    private float GetCoordinationScore(List<PIEAS_UAV_LEARNER> agents)
    {
        if (swarmManager == null) return 0f;

        // Use the enhanced success rate which includes coordination metrics
        return swarmManager.GetEnhancedSuccessRate();
    }

    /// <summary>
    /// Get performance summary for UI display
    /// </summary>
    public string GetPerformanceSummary()
    {
        return $"Episode: {currentEpisode} | Phase: {currentPhase}\n" +
               $"Policy 1: {policy1Performance.GetScore():F2} ({policy1Agents.Count} agents)\n" +
               $"Policy 2: {policy2Performance.GetScore():F2} ({policy2Agents.Count} agents)\n" +
               $"Best: {Mathf.Max(policy1Performance.GetScore(), policy2Performance.GetScore()):F2}";
    }

    /// <summary>
    /// Calculate how different the two policies are (based on performance variance)
    /// </summary>
    private float CalculateDiversityScore()
    {
        // Check if enough history
        if (policy1Performance.GetTotalRecorded() < 5 ||
            policy2Performance.GetTotalRecorded() < 5)
            return 0f;

        // Score difference component
        float scoreDiff = Mathf.Abs(policy1Performance.GetScore() - policy2Performance.GetScore());

        // Performance variance component (how consistent each policy is)
        float variance1 = policy1Performance.GetVariance();
        float variance2 = policy2Performance.GetVariance();
        float avgVariance = (variance1 + variance2) / 2f;

        // Combine: high diversity = different scores OR high variance
        return Mathf.Clamp01(scoreDiff * 0.7f + avgVariance * 0.3f);
    }

    /// <summary>
    /// Calculate progress within current training phase (0-1)
    /// </summary>
    private float CalculatePhaseProgress()
    {
        float progress = GetTrainingProgress();

        switch (currentPhase)
        {
            case TrainingPhase.Exploration:
                // 0 to explorationPhaseEnd
                return Mathf.Clamp01(progress / explorationPhaseEnd);

            case TrainingPhase.Comparison:
                // explorationPhaseEnd to comparisonPhaseEnd
                float comparisonStart = explorationPhaseEnd;
                float comparisonLength = comparisonPhaseEnd - explorationPhaseEnd;
                if (comparisonLength <= 0) return 0f;
                return Mathf.Clamp01((progress - comparisonStart) / comparisonLength);

            case TrainingPhase.Convergence:
                // comparisonPhaseEnd to 1.0
                float convergenceStart = comparisonPhaseEnd;
                float convergenceLength = 1f - comparisonPhaseEnd;
                if (convergenceLength <= 0) return 0f;
                return Mathf.Clamp01((progress - convergenceStart) / convergenceLength);

            default:
                return 0f;
        }
    }


    /// <summary>
    /// Calculate rate of performance improvement (reward change per episode)
    /// </summary>
    private float CalculateImprovementRate()
    {
        if (performanceHistory.Count < 20)
            return 0f;

        // Compare recent performance to older performance
        var recent = performanceHistory.TakeLast(10).Average();
        var older = performanceHistory.Take(10).Average();

        return recent - older; // Positive = improving, Negative = degrading
    }

    /// <summary>
    /// Calculate load balance quality for a set of agents
    /// </summary>
    private float CalculateLoadBalance(List<PIEAS_UAV_LEARNER> agents)
    {
        if (agents.Count == 0 || swarmManager == null)
            return 0f;

        Dictionary<int, int> targetCounts = new Dictionary<int, int>();

        // Count agents per target
        foreach (var agent in agents)
        {
            if (agent == null) continue;
            int targetIdx = agent.GetCurrentTargetIndex();
            if (targetIdx < 0) continue; // Invalid target
            targetCounts[targetIdx] = targetCounts.GetValueOrDefault(targetIdx, 0) + 1;
        }

        if (targetCounts.Count == 0)
            return 0f;

        // Calculate distribution quality
        float avgLoad = agents.Count / (float)targetCounts.Count;
        float totalDeviation = 0f;

        foreach (var count in targetCounts.Values)
        {
            totalDeviation += Mathf.Abs(count - avgLoad);
        }

        float maxDeviation = agents.Count; // Worst case: all on one target
        float quality = 1f - (totalDeviation / maxDeviation);

        return Mathf.Clamp01(quality);
    }



    /// <summary>
    /// Calculate variance of a list of values
    /// </summary>
    private float CalculateVariance(List<float> values)
    {
        if (values.Count == 0)
            return 0f;

        float mean = values.Average();
        float sumSquaredDiff = values.Sum(v => Mathf.Pow(v - mean, 2));
        float variance = sumSquaredDiff / values.Count;

        return variance;
    }

    private void RecordMetrics(float p1Score, float p2Score)
    {
        // Initial log for first call
        if (currentEpisode == 1)
        {
            Debug.Log("[IslandMigration] 📊 RecordMetrics() called for FIRST TIME");
        }

        // Safety check: Academy
        if (!Academy.IsInitialized)
        {
            Debug.LogError("[IslandMigration] ❌ Cannot record - Academy not initialized!");
            return;
        }

        // Safety check: Agents
        if (policy1Agents.Count == 0 || policy2Agents.Count == 0)
        {
            Debug.LogError($"[IslandMigration] ❌ Cannot record - Missing agents! P1={policy1Agents.Count}, P2={policy2Agents.Count}");
            return;
        }

        var statsRecorder = Academy.Instance.StatsRecorder;

        try
        {

            // ✅ ADD: Raw success rate metrics for debugging
            float p1SuccessRate = CalculateSuccessRate(policy1Agents);
            float p2SuccessRate = CalculateSuccessRate(policy2Agents);

            statsRecorder.Add("Island/Policy1_Raw_Success_Rate", p1SuccessRate);
            statsRecorder.Add("Island/Policy2_Raw_Success_Rate", p2SuccessRate);
            statsRecorder.Add("Island/Success_Rate_Gap", Mathf.Abs(p1SuccessRate - p2SuccessRate));

            // Log success rate validation
            if (p1SuccessRate == 0f && p2SuccessRate == 0f && currentEpisode > 10)
            {
                Debug.LogWarning($"[IslandMigration] Episode {currentEpisode}: Both policies have 0% success rate!");
            }


            // Calculate scores

            // Use the normalized scores passed from TriggerEpisodeEndTasks
            float gap = Mathf.Abs(p1Score - p2Score);
            float bestScore = Mathf.Max(p1Score, p2Score);

            float policy1Score = policy1Performance.GetScore();
            float policy2Score = policy2Performance.GetScore();
            //float gap = Mathf.Abs(policy1Score - policy2Score);
            //float bestScore = Mathf.Max(policy1Score, policy2Score);
            float avgScore = (policy1Score + policy2Score) / 2f;

            // Extra logging for first 5 episodes or every 100
            if (currentEpisode <= 5 || currentEpisode % 100 == 0)
            {
                Debug.Log($"[IslandMigration] Scores → P1: {policy1Score:F3} | P2: {policy2Score:F3} | Gap: {gap:F3}");
            }

            // Record all metrics
            statsRecorder.Add("Island/Policy1_Selection_Score", p1Score);
            statsRecorder.Add("Island/Policy2_Selection_Score", p2Score);
            //statsRecorder.Add("Island/Policy1_Selection_Score", policy1Score);
            //statsRecorder.Add("Island/Policy2_Selection_Score", policy2Score);
            //statsRecorder.Add("Island/Policy1_Reward", policy1Performance.averageReward);
            //statsRecorder.Add("Island/Policy2_Reward", policy2Performance.averageReward);
            statsRecorder.Add("Island/Performance_Gap_Normalized", gap);
            statsRecorder.Add("Island/Best_Selection_Score", bestScore);

            //statsRecorder.Add("Island/Average_Score", avgScore);
            statsRecorder.Add("Island/Training_Phase", (int)currentPhase);
            

            // ✅ RECORD RAW METRICS (for deep analysis)
            statsRecorder.Add("Island/Policy1_Raw_Reward", policy1Performance.GetScore());
            statsRecorder.Add("Island/Policy2_Raw_Reward", policy2Performance.GetScore());
            statsRecorder.Add("Island/Policy1_Variance", policy1Performance.GetVariance());
            statsRecorder.Add("Island/Policy2_Variance", policy2Performance.GetVariance());

            // Tracking agent distribution between islands
            statsRecorder.Add("Island/Policy1_Agent_Count", policy1Agents.Count);
            statsRecorder.Add("Island/Policy2_Agent_Count", policy2Agents.Count);

            // ✅ CRITICAL: Add episode counter to verify metrics are updating
            statsRecorder.Add("Island/Current_Episode", currentEpisode);

            // Success confirmation
            if (currentEpisode == 1)
            {
                Debug.Log($"<color=green>[IslandMigration] ✅✅✅ Episode #1 - FIRST METRICS RECORDED! ✅✅✅</color>");
                Debug.Log("[IslandMigration] ✅✅✅ FIRST METRICS RECORDED SUCCESSFULLY! ✅✅✅");
                Debug.Log("[IslandMigration] Check TensorBoard for 'Island/*' metrics after ~100 episodes");
            }

            // ✅ CRITICAL: Add episode counter to verify metrics are updating
            statsRecorder.Add("Island/Current_Episode", currentEpisode);

            // Console Logging logic
            if (currentEpisode <= 5 || currentEpisode % 100 == 0)
            {
                Debug.Log($"<color=cyan>[IslandMigration] Episode #{currentEpisode} | P1 Score: {p1Score:F3} | P2 Score: {p2Score:F3} | Gap: {gap:F3}</color>");
            }

            if (currentEpisode == 1)
            {
                Debug.Log($"<color=green>[IslandMigration] ✅✅✅ FIRST METRICS RECORDED SUCCESSFULLY! ✅✅✅</color>");
            }

            // Always show current episode with scores
            /*Debug.Log($"<color=cyan>[IslandMigration] Episode #{currentEpisode} | P1 Score: {policy1Score:F2} | P2 Score: {policy2Score:F2} | Gap: {gap:F2}</color>");
            if (currentEpisode == 10)
            {
                Debug.Log($"<color=green>[IslandMigration] ✅ Episode #10 - Metrics recording consistently ✅</color>");
            }
            else if (currentEpisode % 100 == 0)
            {
                Debug.Log($"[IslandMigration] ✅ Checkpoint: {currentEpisode} episodes recorded");
            }*/
        }
        catch (System.Exception e)
        {
            Debug.LogError($"[IslandMigration] ❌ ERROR recording metrics: {e.Message}");
            Debug.LogError($"[IslandMigration] Stack trace: {e.StackTrace}");
        }
    }

    /*public void TriggerEpisodeEndTasks()
    {
        // This entire block of code is moved from Update()
        UpdateTrainingPhase();
        int currentInterval = GetDynamicMigrationInterval();

        bool shouldRecord = (currentEpisode % 2 == 0) || currentEpisode <= 10;
        if (recordMetrics && shouldRecord)
        {
            EvaluatePolicies();
            RecordMetrics();
        }

        bool shouldMigrate = (currentEpisode % currentInterval == 0);
        if (enableMigration && currentEpisode > 0 && shouldMigrate)
        {
            if (logMigrationEvents)
            {
                Debug.Log($"\\[IslandMigration\\] 🔄 Migration triggered at episode {currentEpisode}");
            }
            PerformMigration();
        }
    }*/

    public void TriggerEpisodeEndTasks()
    {
        // 1. Update Phase and Interval
        UpdateTrainingPhase();
        int currentInterval = GetDynamicMigrationInterval();

        // 2. Run Evaluation 
        // Evaluate first to update latestScoreP1 and latestScoreP2
        EvaluatePolicies();

        // 3. ✅ FIX: Pass the latest scores to RecordMetrics
        bool shouldRecord = (currentEpisode % 2 == 0) || currentEpisode <= 10;
        if (recordMetrics && shouldRecord)
        {
            // Add these two arguments here
            RecordMetrics(latestScoreP1, latestScoreP2);
        }

        // 4. Trigger Migration (first migration at minEpisodes + interval, not at minEpisodes)
        // currentInterval already declared at line 1740
        bool shouldMigrate = (currentEpisode >= minEpisodesBeforeMigration) && 
                            ((currentEpisode - minEpisodesBeforeMigration) % currentInterval == 0);
        
        if (currentEpisode % 100 == 0 || shouldMigrate)
        {
            Debug.Log($"[IslandMigration] Episode {currentEpisode}: enableMigration={enableMigration}, shouldMigrate={shouldMigrate}, " +
                     $"interval={currentInterval}, calc={(currentEpisode - minEpisodesBeforeMigration) % currentInterval}");
        }
        
        if (enableMigration && shouldMigrate)
        {
            if (logMigrationEvents)
            {
                Debug.Log($"[IslandMigration] 🔄 Migration triggered at episode {currentEpisode}");
            }
            //PerformActualAgentMigration(CalculateMigrationStrength());
            float migTau = CalculateMigrationStrength();
            if (PerformActualAgentMigration(migTau, out int migWinner))
                LogMigrationIntent(currentPhase.ToString(), migTau, migWinner);
        }
    }
    private void NormalizeBetweenPolicies(ref float s1, ref float s2)
    {
        float mean = 0.5f * (s1 + s2);
        float var =
            (s1 - mean) * (s1 - mean) +
            (s2 - mean) * (s2 - mean);
        var *= 0.5f;

        float std = Mathf.Sqrt(var) + 1e-6f;

        s1 = (s1 - mean) / std;
        s2 = (s2 - mean) / std;
    }
    private float ConfidenceAdjustedScore(float mean, float variance, float successReturn)
    {
        float normVar = Mathf.Clamp01(variance / maxExpectedVariance);
        //return mean - variancePenaltyWeight * normVar + successReturnWeight * successReturn;
        return mean - variancePenaltyWeight * normVar+ successReturnWeight * NormalizeRewardSigmoid(successReturn);
    }

    private float CalculateRewardVariance(List<PIEAS_UAV_LEARNER> agents)
    {
        if (agents == null || agents.Count == 0) return 0f;

        float mean = agents.Average(a => a.lastCompletedEpisodeReward);
        float sumSq = 0f;

        foreach (var a in agents)
        {
            float d = a.lastCompletedEpisodeReward - mean;
            sumSq += d * d;
        }

        return sumSq / agents.Count; // population variance
    }



}