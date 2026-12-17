using System.Collections.Generic;
using System.Linq;
using UnityEngine;
using System;
using Unity.MLAgents.Policies;
using Unity.MLAgents;
using System.Collections;


#if UNITY_MLAGENTS
using Unity.MLAgents;
#endif

public class SwarmManager : MonoBehaviour
{


    [SerializeField] private bool debugMode = true;


    public IReadOnlyList<PIEAS_UAV> AllUAVs => allUAVs;   // allUAVs is your internal List<PIEAS_UAV>


    // Performance optimization caches
    public List<PIEAS_UAV> allUAVs = new List<PIEAS_UAV>();//swarmagents

    public List<Transform> allTargets = new List<Transform>();//targets
    public Dictionary<PIEAS_UAV, int> uavTargetMap = new Dictionary<PIEAS_UAV, int>();
    private Dictionary<PIEAS_UAV, float> lastAssignmentTime = new Dictionary<PIEAS_UAV, float>();

    private Dictionary<int, List<PIEAS_UAV>> targetAssignments = new Dictionary<int, List<PIEAS_UAV>>();
    



    private int[] targetCapacities;
    private bool systemReady = false;

    // Single event system (simplified)
    public static event System.Action OnSystemReady;

    public System.Action<PIEAS_UAV, Transform, Transform> OnTargetChanged;

    private bool episodeResetDone = false;
    private int epArrivals;
    
    
    public Transform currentTarget;
    // 1. Create a variable to hold the 'Pot' for the step
    public float currentStepCooperationPool { get; private set; }


    [Header("Radius Configuration")]
    [Tooltip("Individual agent success radius - tight zone for mission completion")]
    [SerializeField] public float agentSuccessRadius = 6f;      // Individual UAV must be within 4m, 6
    // Curriculum-controlled hold tolerance radius (overrides agentSuccessRadius when curriculum active)
    private float holdToleranceRadius = 3f;  // default = original strict value
    [Tooltip("Voronoi partitioning radius - larger coverage zone for target assignment")]
    [SerializeField] public float voronoiCoverageRadius = 12f;  // Voronoi cell size for assignment
    [SerializeField] public float targetCoverageRadius = 8f;      // Target "covered" if agent within 8m
    // Legacy backward compatibility property
    [System.Obsolete("Use GetAgentSuccessRadius() instead")]
    public float targetRadius
    {
        get { return agentSuccessRadius; }
        set { agentSuccessRadius = value; }
    }

    public float GetSwarmHoldCounter() => swarmholdCounter;
    public float GetHoldSteps() => holdSteps;
    public bool IsSwarmHolding { get; private set; }

    public int holdSteps = 5; // must stay for N steps


    private readonly List<PIEAS_UAV> crashedUAVs = new List<PIEAS_UAV>();
    [SerializeField, Range(0f, 1f)] private float maxLostFractionPerPolicy = 0.5f;
    public int TotalUAVCount => allUAVs.Count + crashedUAVs.Count;

    [Header("Continuous Success Settings")]
    [SerializeField] private float successGracePeriod = 3.0f;      // Seconds before losing success
    //[SerializeField] private float stayingRewardPerStep = 0.50f;   // Reward for maintaining success
    //[SerializeField] private float leavingPenaltyPerStep = -0.015f; // Penalty while in grace period
    //[SerializeField] private float successLostPenalty = -0.25f;     // One-time penalty for losing success
    //[SerializeField] private float reenterBonus = 0.5f;            // ← ADD THIS LINE - Bonus for returning during grace

    [Header("Success Criteria")]
    [SerializeField] float requiredFraction = 0.5f;           // Swarm-level: 30% of targets 0.3
    //[SerializeField] float perTargetFraction = 0.6f;          // Target-level: 50% of assigned agents per target
    //[SerializeField] float perTargetThreshold = 0.5f;
    [SerializeField] float successNormRadius = 0.15f;  // normalized threshold 0.12

    [Header("Collective Success Rewards")]
    [SerializeField] float collectiveSuccessReward = 2.0f; // ÷20 normalization = 1.0 PPO signal — biggest event
    [SerializeField] float cooperationBonus = 1.5f;          // Bonus for successful agents
    [SerializeField] float earlySuccessMultiplier = 1.2f;    // Speed bonus multiplier

    public float GetCollectiveSuccessReward() => collectiveSuccessReward;
    public float GetCooperationBonus() => cooperationBonus;


    [SerializeField] private float maxBonusTime = 500f;              // Steps for full time bonus
    [SerializeField] private bool enableProgressiveRewards = true;   // Scale by contribution

    //[Header("Hold Counter Settings")]
    //[SerializeField] private float holdBuildRate = 1.0f;
    //[SerializeField] private float holdDecayRate = 0.08f;

    [SerializeField] private int safetyGraceFrames = 3;
    private int safetyFailCounter = 0;
    private int stuckCounter = 0;

    [SerializeField] private int finalGateGraceFrames = 3;
    private int finalGateFailCounter = 0;

    [Header("Controlled Randomization")]
    [SerializeField] private int randomizationInterval = 5; // Randomize every N episodes 15
    private int randomizationEpisodeCounter = 0;


    // Tracking data structures
    private HashSet<PIEAS_UAV> agentsCurrentlyAtTarget = new HashSet<PIEAS_UAV>();
    private HashSet<PIEAS_UAV> agentsInSuccessState = new HashSet<PIEAS_UAV>();      // CURRENTLY successful
    private HashSet<PIEAS_UAV> agentsCompletedHoldEver = new HashSet<PIEAS_UAV>();   // Completed hold at least once
    private Dictionary<PIEAS_UAV, float> agentGraceTimers = new Dictionary<PIEAS_UAV, float>();  // Grace period tracking
    private Dictionary<PIEAS_UAV, float> agentContinuousSuccessTime = new Dictionary<PIEAS_UAV, float>(); // How long successful
    private Dictionary<PIEAS_UAV, int> agentHoldCounters = new Dictionary<PIEAS_UAV, int>();  // Hold progress

    // Tracking
    private HashSet<PIEAS_UAV> successfulAgents = new HashSet<PIEAS_UAV>();
    private HashSet<PIEAS_UAV> lastEpisodeSuccessfulAgents = new HashSet<PIEAS_UAV>();  // ✅ ADD
    public bool collectiveSuccessAwarded = false;
    private float successAchievedTime = 0f;
    //private float bestSuccessRateThisEpisode = 0f;
    private bool episodeEndingScheduled = false; // Tracks if a reset is already queued
    [SerializeField] private int fatalCollisionsToEndEpisode = 10; // was 6: crashes allowed before the swarm episode ends
    [SerializeField] private int fatalGraceSteps = 50;            // crashes in the first N swarm steps don't count toward ending
    private int fatalCollisionsThisEpisode = 0;
    private float episodeEndLoadBalance = 0f;
    public enum CollisionKind { Obstacle, TargetRam, UavTransit, UavHolding, FatalObstacle, FatalRam }
    private int epObstacleHits, epTargetRams, epUavTransit, epUavHolding, epFatalObstacle, epFatalRam;
    public void ReportCollision(CollisionKind kind)
    {
        if (episodeTerminated || isResetting) return;
        switch (kind)
        {
            case CollisionKind.Obstacle:   epObstacleHits++; break;
            case CollisionKind.TargetRam:  epTargetRams++;   break;
            case CollisionKind.UavTransit: epUavTransit++;   break;
            case CollisionKind.UavHolding: epUavHolding++;   break;
            case CollisionKind.FatalObstacle: epFatalObstacle++; break;
            case CollisionKind.FatalRam:      epFatalRam++;      break;
        }
    }
    private float episodeMinSeparation = float.MaxValue; 
    /// <summary>Fatal (ram) collisions counted in the current/just-ended episode (for test logging).</summary>
    public int FatalCollisionsThisEpisode => fatalCollisionsThisEpisode;
    /// <summary>Numeric end-reason of the last episode (0=Success,1=Timeout,2=AllFailed,3=NearSuccess,4=Manual,5=Fatal).</summary>
    public int LastEpisodeEndReasonCode => (int)lastEpisodeEndReason;
    public bool IsSwarmHoldingEligible =>
    currentTier == "BUILDING" ||
    currentTier == "PARTIAL" ||
    currentTier == "GOOD" ||
    currentTier == "EXCELLENT";

    private string currentTier = "NONE";

    private float recentMeanEpisodeDuration = 0f;
    private int episodesObserved = 0;

    public float harmonicHoldFraction { get; private set; } = 0f;

    [Header("Episode Analysis & Logging")]
    [SerializeField] private bool enableEpisodeAnalysis = true;
    [SerializeField] private int detailedLogInterval = 50; // Log details every N episodes
    private int episodeCounter = 0;
    private Vector3 _lastT0Pos;

    bool episodeDone = false;      // debounce so we only end once per episode
    bool successLoggedThisEp = false; // track logging per episode

    public bool isAlmostFullCoverage { get; private set; } = false;
    public float almostThereBonusPerAgent { get; private set; } = 0f;
    
    public float GetShellRadius() => 4f;//1.75
    public float GetShellHalfWidth() => 2f;//0.5

    [SerializeField] private float coverageHysteresis = 0.2f;
    // --- Soft-cap option when not prioritizing ---
    [SerializeField] int softOverflowAllowance = 2;        // e.g., 2 lets each target exceed cap by 2

    //[SerializeField] int[] demandPerTarget;      // optional: desired agents per target (default=1)

    //[Header("Target Coverage Enforcement")]
    //[SerializeField] private bool enableEmergencyFallback = true; // Only force assignment in extreme cases
    //[SerializeField] private float emergencyRebalanceBonus = 1.0f; // Big reward for emergency heroism

    [Header("Autonomous PPO Control")]

    [SerializeField] private bool allowEmergencyIntervention = true;
    [SerializeField] private float emergencyTimeThreshold = 20.0f;
    [SerializeField] private float emergencyCheckInterval = 2.0f; // Check every 2 seconds (give RL time)

    [Header("PPO Incentives")]
    [SerializeField] private float pioneerBonusMultiplier = 2.0f;


    [Header("Curriculum Settings")]
    [SerializeField] private bool enableCurriculum = true;
    [SerializeField] private int easyEpisodes = 5000;      // First 5k episodes
    [SerializeField] private int mediumEpisodes = 15000;   // Episode
    [SerializeField] private int spawnRampEpisodes = 8000;
    public float CurrentCollisionPenalty { get; private set; } = 1.0f;

    private int episodeCount = 0;

    private float lastEmergencyCheck = 0f;
    private Dictionary<int, float> targetEmptySince = new Dictionary<int, float>();
    private Dictionary<int, int> targetEmergencyAssignments = new Dictionary<int, int>();

    [Header("Partial Observability Settings")]
    [SerializeField] private bool enablePartialObservability = true;
    [SerializeField] private float globalInfoCommRange = 25f;  // Range for "shared" swarm info

    // Cache for partial observability queries
    private Dictionary<PIEAS_UAV, float> lastGlobalInfoAccessTime = new Dictionary<PIEAS_UAV, float>();
    private const float GLOBAL_INFO_UPDATE_INTERVAL = 1.0f;  // Update global info every 1 second

    // === Dynamic Voronoi update settings ===

    //[SerializeField] private float targetMoveThreshold = 1.0f;       // world units; triggers rebalancing   smaller (0.5–1.5) = more reactive; larger (3–5) = more stable.
    [SerializeField] private bool enableVoronoiRebalancing = true; // Default OFF
    [SerializeField] private float voronoiCheckInterval = 2.0f;

    [SerializeField] private float targetObstacleClearance = 2.75f;   // shell outer radius 5.5 m + drone size,7
private static int ObstacleMaskAll => LayerMask.GetMask("obstacle", "Obstacle", "building", "Building");
    private float lastVoronoiCheck = 0f;

    public float episodeStartTime;

    private int framesSinceStart = 0;


    [Header("Spawn Obstacle Safety")]
    [SerializeField] private float spawnObstacleClearance = 3f;      // > drone collision radius
    [SerializeField] private string[] spawnObstacleLayers = { "obstacle" }; // EXACT layer name(s)
    //[SerializeField] private Vector3 environmentCenter = Vector3.zero;

    [Header("Agent-Aware Spawn Configuration")]
    [Tooltip("Minimum distance from swarm centroid to any target")]
    [SerializeField] private float minTargetDistanceFromAgents = 15f;  // ✅ Reduced from 15f to keep targets closer 8

    [Tooltip("Maximum distance from swarm centroid to any target")]
    [SerializeField] private float maxTargetDistanceFromAgents = 30f; // ✅ Reduced from 40f to prevent border spawning 20

    [Tooltip("Use controlled spawning for consistent difficulty")]
    [SerializeField] private bool useAgentAwareSpawning = true;

    [Tooltip("Spawn mode: 0=Targets first, 1=Agents first then targets")]
    [SerializeField] private int spawnMode = 1; // 1 = Agents first (recommended)


    [SerializeField] private bool enableAutoRebalance = true;


    [Header("Execution Mode")]
    [SerializeField] private bool enableDecentralizedExecution = true;
    private ExecutionModeManager executionModeManager;

    [Header("Enhanced Success Tracking")]
    [SerializeField] private float coordinationWeight = 0.3f;
    [SerializeField] private float coverageWeight = 0.4f;
    [SerializeField] private float speedWeight = 0.3f;


    // Tracking

    
    public float swarmholdCounter = 0;

    public bool episodeTerminated = false;
    public int holdCounter = 0;

    private bool hasEpisodeEnded = false;
    public bool isSystemReady = false;
    public bool isResetting = false;
    private bool resetAlreadyCalled = false;

    // Track decentralized assignments
    private Dictionary<PIEAS_UAV, int> agentChosenTargets = new Dictionary<PIEAS_UAV, int>();
    private Dictionary<PIEAS_UAV, float> lastDecentralizedUpdateTime = new Dictionary<PIEAS_UAV, float>();
    // to track active grace coroutines:
    private Dictionary<PIEAS_UAV, Coroutine> activeGraceCoroutines = new Dictionary<PIEAS_UAV, Coroutine>();

    public VoronoiTargetAssignment voronoiSystem;
    private IslandMigrationManager islandMigrationManager;
    public System.Action OnEpisodeEndEvent;

    private Dictionary<string, float> previousParamValues = new Dictionary<string, float>();
    private Dictionary<string, int> transitionEpisodesRemaining = new Dictionary<string, int>();
    private const int TRANSITION_EPISODES = 4;  // Interpolate over 4 episodes


    public float LastTargetCoverage { get; private set; }
    public float LastSuccessRate { get; private set; }
    public float LastLoadBalance { get; private set; }

    // ✅ ADD: Episode end tracking
    public enum EpisodeEndReason
    {
        CollectiveSuccess = 0,
        Timeout = 1,
        AllAgentsFailed = 2,
        NearSuccess = 3,
        ManualReset = 4,
        FatalCollision = 5
    }
    public enum AgentSuccessState
    {
        None,           // Never completed hold
        Holding,        // Currently at target but not yet completed hold
        Successful,     // Completed hold and currently at target (or in grace)
        Lost            // Had success before, but lost it (grace expired)
    }
    private EpisodeEndReason lastEpisodeEndReason;
    private float lastEpisodeEndTime;
    private int lastEpisodeSteps;
    public  EpisodeStats LastEpisodeStats;

    public int swarmStepCounter = 0;
    public int swarmEpisodeLength = 3000;  // Episodes every 512 steps   8000
    private bool hasLoggedAllSuccess = false;

    private Dictionary<PIEAS_UAV, float> gracePeriodStartTime = new Dictionary<PIEAS_UAV, float>();
    [SerializeField] private float reassignGraceDuration = 5.0f; // 5 seconds to recover

    public List<int> CurrentEmptyTargetIndices { get; private set; } = new List<int>();
    public float currentStepCooperationBonus { get; private set; }
    public float currentSwarmDenseReward { get; private set; }
    public bool isSwarmSuccessAchievedThisFrame { get; private set; }
    public float currentEpisodeTimeBonus { get; private set; }

    // ← ADD THIS LINE (the missing field)
    private readonly object successLock = new object();
    // Curriculum-controlled success gate thresholds (shared across policies)
    // Defaults match the original strict values so behavior is unchanged when curriculum is absent
    private float coverageGateTarget = 0.75f;
    private float successGateTarget = 0.30f;
    private float spawnDistanceFactor = 1.0f;  // default = full distance (original difficulty)
        // ═══════════════════════════════════════════════════════════════
    // TRAINING METRICS v2 — per-episode, measured from UAV positions
    // (same definitions as TestMetricsLoggerStandalone v5.13)
    // ═══════════════════════════════════════════════════════════════
    public static SwarmManager Instance { get; private set; }

    [Header("Training metrics v2")]
    [SerializeField] private bool logTrainingMetricsV2 = true;
    [Tooltip("Snapshot interval in physics steps (5 x 0.02 s = 0.1 s, as in the evaluation logger).")]
    [SerializeField] private int tmSnapshotEverySteps = 5;
    [Tooltip("Sustained success: all targets held AND at least this fraction of UAVs within the reach radius ...")]
    [SerializeField] private float tmSuccessAgentFraction = 0.5f;
    [Tooltip("... for this many consecutive snapshots (10 x 0.1 s = 1 s).")]
    [SerializeField] private int tmSuccessSustainSnapshots = 10;

    public enum GuidanceEvent { DecisionCall, BlockedByGuard, OverrideFollow, OverrideSwitch, PolicyProposal, PolicySwitchAccepted }

    private int tmStepCounter = 0, tmSnaps = 0;
    private float tmSumHeldCoverage, tmSumWithinRadius, tmSumLoadBalance, tmSumCompliance;
    private int tmComplianceSnaps = 0;
    private int tmConsecSuccess = 0, tmMaxConsecSuccess = 0;
    private bool tmSustainedHit = false;
    private float tmTimeToSuccess = -1f, tmEpisodeStartTime = 0f;
    private readonly Dictionary<PIEAS_UAV, int> tmMismatchRun = new Dictionary<PIEAS_UAV, int>();
    private long tmMismatchRunSum = 0; private int tmMismatchRunCount = 0;
    private int gmCalls, gmBlocked, gmOverrideFollow, gmOverrideSwitch, gmPolicyProposals, gmPolicyAccepted;
    private long fbSteps = 0, fbWeak = 0;
    private int tmMidEpisodeHardAssignments = 0;

    private void OnEnable()
    {
        if (Unity.MLAgents.Academy.IsInitialized)
        {
            Unity.MLAgents.Academy.Instance.OnEnvironmentReset += OnEpisodeEnd;
        }
    }

    private void OnDisable()
    {
        if (Unity.MLAgents.Academy.IsInitialized)
        {
            Unity.MLAgents.Academy.Instance.OnEnvironmentReset -= OnEpisodeEnd;
        }
    }

    void OnEnvReset()
    {
        // Single, centralized environment reset
        episodeResetDone = false; // ← Reset the flag!
        ResetEpisode();
    }


    private void Awake()
    {
        // Ensure we start fresh

        allUAVs.Clear();
        allTargets.Clear();
        uavTargetMap.Clear();
        lastAssignmentTime.Clear();
        islandMigrationManager = GetComponent<IslandMigrationManager>();
        Instance = this;   // training metrics v2
        Debug.Log($"[SwarmManager.Awake] Called on {this.gameObject.name}");
        DontDestroyOnLoad(gameObject);


    }



    private void Start()
    {
        Debug.Log("Time.timeScale = " + Time.timeScale);
        //InitializeSystem();
        //isSystemReady = true;

        voronoiSystem = GetComponent<VoronoiTargetAssignment>();

        if (voronoiSystem == null)
        {
            Debug.LogWarning("[SwarmManager] VoronoiTargetAssignment not found on this GameObject, searching scene...");
            voronoiSystem = FindObjectOfType<VoronoiTargetAssignment>();

            // If still not found, add one dynamically
            if (voronoiSystem == null)
            {
                Debug.LogWarning("[SwarmManager] VoronoiTargetAssignment not found; adding dynamically...");
                voronoiSystem = gameObject.AddComponent<VoronoiTargetAssignment>();
            }
        }
        
        InitializeSystem();
        isSystemReady = true;
        InitializeExecutionMode();

        // ✅ Delay the ResetEpisode slightly to let UAVs spawn and stabilize
        StartCoroutine(InitializeAfterDelay());
        UpdateDynamicTargetCapacities();
    }

    private IEnumerator InitializeAfterDelay()
    {
        // Wait a short delay or until end of frame so UAVs and physics are ready
        //yield return new WaitForSeconds(0.25f);
        yield return new WaitForFixedUpdate();
        yield return new WaitForFixedUpdate();

        if (voronoiSystem != null)
        {
            voronoiSystem.VoronoiPartitioning();
            //Debug.Log("[SwarmManager] Voronoi updated after UAV initialization.");
        }
        AssignInitialTargets();   // ← ensure first-episode targets are actually assigned here
        //ResetEpisode();

        Debug.Log($"[SwarmManager] System initialized: {allUAVs.Count} UAVs, {allTargets.Count} targets");
    }


    void InitializeSystem()
    {
        // 1 Find all UAVs, deduplicate if both scripts exist on same object
        var uavsBase = FindObjectsOfType<PIEAS_UAV>().ToList();
        var uavsLearner = FindObjectsOfType<PIEAS_UAV_LEARNER>().ToList();

        allUAVs = uavsBase.Concat(uavsLearner)
                          .Select(u => u.GetComponent<PIEAS_UAV>()) // Ensure we store the PIEAS_UAV reference
                          .Where(u => u != null && u.gameObject.activeInHierarchy)
                          .Distinct()
                          .ToList();

        // ADDED: Initialize each UAV's reference to this SwarmManager
        foreach (var uav in allUAVs)
        {
            var learner = uav.GetComponent<PIEAS_UAV_LEARNER>();
            if (learner != null)
            {
                // Set the SwarmManager reference in learner
                var smField = typeof(PIEAS_UAV_LEARNER).GetField("sm",
                    System.Reflection.BindingFlags.NonPublic |
                    System.Reflection.BindingFlags.Instance);
                smField?.SetValue(learner, this);

                // ✅ Also set Voronoi reference
                var voronoiField = typeof(PIEAS_UAV_LEARNER).GetField("voronoiSystem",
                    System.Reflection.BindingFlags.NonPublic |
                    System.Reflection.BindingFlags.Instance);
                voronoiField?.SetValue(learner, voronoiSystem);
            }
        }


        CacheTargets();
        CalculateTargetCapacities();

        systemReady = true;
        OnSystemReady?.Invoke();

        Debug.Log($"[SwarmManager] PPO System Ready: {allUAVs.Count} UAVs, {allTargets.Count} targets");
    }


    void CacheTargets()
    {
        allTargets.Clear();

        // Method 1: If you have specific target GameObjects
        var targetObjects = GameObject.FindGameObjectsWithTag("Target");

        if (targetObjects.Length > 0)

        {
            allTargets.AddRange(targetObjects.Select(go => go.transform));

            //Debug.Log($"[SwarmManager] Found {targetObjects.Length} targets by tag");
        }
        else
        {
            CreateDefaultTargets();
        }
        int targetCount = allTargets.Count;
        Debug.Log($"[SwarmManager] Total targets configured: {targetCount}");

    }

    void CreateDefaultTargets()
    {
        // Create 2 targets for binary swarm assignment
        for (int i = 0; i < 4; i++)
        {
            var target = new GameObject($"Target_{i}");
            target.tag = "Target";

            // Deterministic positioning (no random)
            float angle = i * 180f * Mathf.Deg2Rad;
            target.transform.position = new Vector3(
                Mathf.Cos(angle) * 30f,
                5f,
                Mathf.Sin(angle) * 30f
            );

            allTargets.Add(target.transform);
        }
    }

    void CalculateTargetCapacities()
    {
        int targetCount = allTargets.Count;
        targetCapacities = new int[targetCount];

        int baseCapacity = allUAVs.Count / targetCount;
        int remainder = allUAVs.Count % targetCount;

        for (int i = 0; i < targetCount; i++)
        {
            targetCapacities[i] = baseCapacity + (i < remainder ? 1 : 0);
        }
    }


    /*public void ReportAgentSuccess(PIEAS_UAV agent)
    {
        if (episodeTerminated || isResetting)  // ✅ ADD THIS CHECK
        {
            Debug.Log("<color=yellow>[SwarmManager] Ignoring agent success - episode already ended</color>");
            return;
        }
        if (agent == null || successfulAgents.Contains(agent)) return;
        
        successfulAgents.Add(agent);
        // ═══════════════════════════════════════════════════════════
        // ✅ ADD THIS DEBUG LOG
        // ═══════════════════════════════════════════════════════════
        Debug.Log($"<color=lime>[SwarmManager] Agent {agent.name} SUCCESS recorded! " +
                  $"Total: {successfulAgents.Count}/{allUAVs.Count} " +
                  $"({(successfulAgents.Count / (float)allUAVs.Count * 100f):F1}%)</color>");

        // Give cooperation bonus to all agents
        if (successfulAgents.Count > 1)
        {
            float rewardPerAgent = cooperationBonus / allUAVs.Count;

            foreach (var uav in allUAVs)
            {
                if (uav != null)
                {
                    var learner = uav.GetComponent<PIEAS_UAV_LEARNER>();
                    if (learner != null)
                    {
                        learner.AddReward(rewardPerAgent); // Distribute bonus
                    }
                }
            }
        }

        // Record metrics
        if (Academy.IsInitialized && Academy.Instance != null)
        {

            Academy.Instance.StatsRecorder.Add("swarm/successful_agents", successfulAgents.Count);
        }

       
        
    }*/
    public void ReportAgentSuccess(PIEAS_UAV agent)
    {
        // Prevent success reports during or after episode termination/reset
        if (episodeTerminated || isResetting)
        {
            if (debugMode)
            {
                Debug.Log($"<color=yellow>[SwarmManager] Ignoring {agent?.name} - " +
                  $"episodeTerminated={episodeTerminated}, isResetting={isResetting}</color>");
            }
            return;
        }

        if (agent == null)
        {
            Debug.LogWarning("[SwarmManager] ReportAgentSuccess called with null agent.");
            return;
        }

        lock (successLock)
        {
            if (successfulAgents.Contains(agent))
            {
                return; // Already recorded this episode
            }

            successfulAgents.Add(agent);

            // Detailed success log
            float percentage = (successfulAgents.Count / (float)allUAVs.Count) * 100f;
            Debug.Log($"<color=lime>[SwarmManager] Agent {agent.name} SUCCESS recorded! " +
                      $"Total: {successfulAgents.Count}/{allUAVs.Count} ({percentage:F1}%)" +
                      (percentage >= requiredFraction * 100f ? " → Swarm success threshold met!" : "") +
                      $"</color>");

            // Optional: distribute cooperation bonus when multiple agents are holding
            if (successfulAgents.Count > 1 && cooperationBonus > 0f)
            {
                float rewardPerAgent = cooperationBonus / allUAVs.Count;
                // The bonus for this step is calculated and stored
                currentStepCooperationBonus = cooperationBonus / allUAVs.Count;
            }
        }

        // Check for swarm success AFTER adding the agent and releasing the lock
        CheckSwarmSuccess();
    }

    public void ResetEpisode()
    {
        // ✅ PREVENT MULTIPLE CALLS
        if (resetAlreadyCalled || isResetting)
        {
            Debug.Log("<color=yellow>[SwarmManager] Reset already in progress, ignoring duplicate call</color>");
            return;
        }
        RestoreCrashedUAVs();
        // ✅ SET PROTECTION FLAGS IMMEDIATELY
        isResetting = true;
        resetAlreadyCalled = true;

        // Increment randomization counter
        randomizationEpisodeCounter++;

        // Only perform physical randomization if the interval is met or it's the very first episode
        if (randomizationEpisodeCounter >= randomizationInterval || framesSinceStart == 0)
        {
            Debug.Log($"<color=cyan>[SwarmManager] Interval reached ({randomizationEpisodeCounter}). Randomizing spawn layout.</color>");

            if (useAgentAwareSpawning)
            {
                SpawnWithControlledDifficulty();
            }
            else
            {
                RandomizeTargetPositions();
                ScatterAgentsRandomly();
            }

            // Reset the interval counter
            randomizationEpisodeCounter = 0;
        }
        else
        {
            Debug.Log($"<color=orange>[SwarmManager] Episode {randomizationEpisodeCounter}/{randomizationInterval}. Reusing previous layout.</color>");

            // CRITICAL: Even if we don't randomize position, we MUST reset physics 
            // and success flags so agents don't start with momentum or previous success.
            foreach (var uav in allUAVs)
            {
                if (uav == null) continue;
                uav.hasReachedTarget = false;

                Rigidbody rb = uav.GetComponent<Rigidbody>();
                if (rb != null)
                {
                    rb.linearVelocity = Vector3.zero;
                    rb.angularVelocity = Vector3.zero;
                }
            }
        }
        // ✅ ADD HERE: Assign distinct movement strategies for this episode
        // Runs whether or not positions were randomized — strategies refresh every episode
        //AssignDistinctStrategies();

        //episodeTerminated = true;  // ✅ KEEP TRUE - will be cleared by coroutine

        Debug.Log($"<color=magenta>║                  EPISODE RESET STARTING                   ║</color>");
        Debug.Log($"<color=magenta>║  Time: {Time.time:F2}                                            ║</color>");
        

        if (!systemReady) return;

        // Save successful agents for IslandMigration evaluation
        /*lastEpisodeSuccessfulAgents.Clear();
        foreach (var agent in agentsCompletedHoldEver)  // Or agentsInSuccessState
        {
            lastEpisodeSuccessfulAgents.Add(agent);
        }
        foreach (var agent in agentsInSuccessState) //agentsInSuccessState
        {

            if (agent != null)
                lastEpisodeSuccessfulAgents.Add(agent);
        }

        Debug.Log($"<color=cyan>[SwarmManager] Saved {lastEpisodeSuccessfulAgents.Count} successful agents for evaluation</color>");*/

        // ✅ CRITICAL: Reset episode global flags FIRST

        collectiveSuccessAwarded = false;
        isSwarmSuccessAchievedThisFrame = false;
        successLoggedThisEp = false;
        episodeDone = false;
        epArrivals = 0;
        episodeEndingScheduled = false; // ✅ ALLOW NEW COLLISIONS TO TRIGGER RESET
        fatalCollisionsThisEpisode = 0; // reset ram counter for the new episode
        episodeEndLoadBalance = 0f;   // captured before agents are reset
        epFatalObstacle = epFatalRam = 0;
        epObstacleHits = epTargetRams = epUavTransit = epUavHolding = 0;
        episodeMinSeparation = float.MaxValue;
        ResetTrainingMetrics();   // training metrics v2
        //episodeTerminated = false;       // ← Keep true until DelayedVoronoiAndAssignment finishes

        // ✅ ADDED: Reset "almost there" state
        isAlmostFullCoverage = false;
        almostThereBonusPerAgent = 0f;
        currentEpisodeTimeBonus = 1f;

        // STEP 5: Reset continuous success tracking
        
        agentsCurrentlyAtTarget.Clear();
        agentsInSuccessState.Clear();
        agentsCompletedHoldEver.Clear();
        agentGraceTimers.Clear();
        agentContinuousSuccessTime.Clear();
        agentHoldCounters.Clear();
        episodeResetDone = true;

        // Reset timing & counters
        episodeStartTime = Time.time;
        framesSinceStart = 0;
        //successAchievedTime = 0f;
        lastEmergencyCheck = Time.time;

        // Reset counters
        swarmholdCounter = 0;
        holdCounter = 0;
        swarmStepCounter = 0;  // ✅ ADDED
        
        hasLoggedAllSuccess = false;
   

        lock (successLock)
        {
            // Critical: invalidate all pending grace timers
            gracePeriodStartTime.Clear();

            // Clear success & assignment state
            successfulAgents.Clear();
            targetEmptySince.Clear();
            targetEmergencyAssignments.Clear();
            uavTargetMap.Clear();
            lastAssignmentTime.Clear();
        }

        // Apply curriculum every episode if Academy is running (training only).
        // Auto-skipped during inference/play without training.
        if (Academy.IsInitialized && Academy.Instance.IsCommunicatorOn)
        {
            episodeCount++;
            ApplyCurriculumDifficulty();
        }

        if (useAgentAwareSpawning)
        {
            SpawnWithControlledDifficulty();
        }
        else
        {
            // Original behavior
            RandomizeTargetPositions();
            ScatterAgentsRandomly();
        }
        //RandomizeTargetPositions();  // Randomize targets first
        //ScatterAgentsRandomly();// ✅✅✅ SCATTER AGENTS EVERY EPISODE ✅✅✅


        // Reset all UAV success counters
        foreach (var uav in allUAVs)
        {
            if (uav == null) continue;

            // Reset UAV's reached flag
            uav.hasReachedTarget = false;

            // Reset learner's counter
            var learner = uav.GetComponent<PIEAS_UAV_LEARNER>();
            if (learner != null)
            {
                learner.ResetSuccessCounter();
            }
        }
        // 4. TIMING RESET (Delayed to allow Metrics Logging)
        episodeStartTime = Time.time;
        // Use coroutine for proper timing
        StartCoroutine(DelayedVoronoiAndAssignment());
        StartCoroutine(DelayedFailureLog(0.5f)); // 0.5 seconds buffer
      
    }
    
    private IEnumerator DelayedVoronoiAndAssignment()
    {
        // ✅ Set resetting flag
        //isResetting = true;

        // Wait for physics to settle after scatter
        yield return new WaitForSeconds(0.1f);  // 100ms for physics
        yield return new WaitForFixedUpdate();   // Then one more physics step


        var voronoi = GetComponent<VoronoiTargetAssignment>();
        if (voronoi != null && voronoi.enableVoronoi)
        {
            
            // ── DIAGNOSTIC ONLY: measure how much the settled partition changes assignments
            //    vs whatever was in the cache before it. Read-only; changes no behavior. ──
            var preSettle = new Dictionary<PIEAS_UAV, int>();
            foreach (var u in allUAVs)
            {
                if (u == null) continue;
                preSettle[u] = voronoi.GetVoronoiTargetForAgent(u);
            }
            
            
            voronoi.VoronoiPartitioning();
            Debug.Log("[SwarmManager] Voronoi partitioning complete");

            int reassignDelta = 0;
            foreach (var u in allUAVs)
            {
                if (u == null) continue;
                int post = voronoi.GetVoronoiTargetForAgent(u);
                if (!preSettle.TryGetValue(u, out int pre) || pre != post) reassignDelta++;
            }
            if (Academy.IsInitialized)
                Academy.Instance.StatsRecorder.Add("reset/voronoi_reassign_delta", reassignDelta);


            yield return new WaitForFixedUpdate();

           
        }
        else
        {
            Debug.LogWarning("[SwarmManager] Voronoi system not found or disabled!");
        }


        // ✅ Extra safety wait
        //yield return new WaitForSeconds(1.0f);

        // ✅ Just wait a couple more physics frames
        yield return new WaitForFixedUpdate();
        yield return new WaitForFixedUpdate();

       
        // ✅ Clear resetting flag
        isResetting = false;
        episodeTerminated = false;  // ✅ ADD THIS LINE
        resetAlreadyCalled = false;  // ✅ CLEAR FLAG HERE
        //Debug.Log("<color=magenta>[SwarmManager] Delayed reset complete - ACCEPTING REPORTS</color>");
    }


    private IEnumerator DelayedFailureLog(float delay)
    {
        yield return new WaitForSeconds(delay);
        // Your failure analysis and logging here
    }

    
    void ApplyCurriculumDifficulty()
    {
        if (!Academy.IsInitialized) return;

        var envParams = Academy.Instance.EnvironmentParameters;

        // ── Per-policy values ──
        float t1Spawn   = envParams.GetWithDefault("spawn_distance_factor", 1.0f);
        float t2Spawn   = envParams.GetWithDefault("spawn_distance_factor", 1.0f);
        float t1Collide = envParams.GetWithDefault("collision_penalty_t1",   0.3f);//1
        float t2Collide = envParams.GetWithDefault("collision_penalty_t2",   0.3f);
        float t1Emerg   = envParams.GetWithDefault("emergency_intervention_t1", 1.0f);
        float t2Emerg   = envParams.GetWithDefault("emergency_intervention_t2", 1.0f);
        float t1Voronoi = envParams.GetWithDefault("voronoi_guidance_weight_t1", 0.6f);
        float t2Voronoi = envParams.GetWithDefault("voronoi_guidance_weight_t2", 0.6f);
        float t1Speed   = envParams.GetWithDefault("target_speed_t1", 12f);//14
        float t2Speed   = envParams.GetWithDefault("target_speed_t2", 12f);//14
        float t1Hold = envParams.GetWithDefault("hold_duration_t1", 5f);  
        float t2Hold = envParams.GetWithDefault("hold_duration_t2", 5f); 
        float separationPenaltyScale = envParams.GetWithDefault("separation_penalty_scale", 0f);
        float obstaclePenaltyScale   = envParams.GetWithDefault("obstacle_penalty_scale",   0f);

        float t1Prog = envParams.GetWithDefault("progress_weight_t1",  1.0f);//5
        float t2Prog = envParams.GetWithDefault("progress_weight_t2",  1.0f);
        float t1Coll = envParams.GetWithDefault("collective_weight_t1", 1.0f);
        float t2Coll = envParams.GetWithDefault("collective_weight_t2", 1.0f);

        // ── Scene-wide values: pick the harder (min spawn, max penalty, min emergency) ──
        // This errs on the side of fairness to whichever policy is further behind.
        float spawnRadiusFactor = Mathf.Min(t1Spawn, t2Spawn);
        float collisionPenalty  = Mathf.Min(t1Collide, t2Collide);  // gentler of the two
        bool  emergencyEnabled  = (t1Emerg > 0.5f) || (t2Emerg > 0.5f);
        float targetSpeed       = Mathf.Max(t1Speed, t2Speed);
        int scenewideHoldSteps  = Mathf.RoundToInt(Mathf.Max(t1Hold, t2Hold));  // harder of the two

        foreach (var randomizer in FindObjectsOfType<TargetPositionRandomizer>())
        {
            randomizer.UpdateSeparation(spawnRadiusFactor);
            randomizer.SetMoveSpeed(targetSpeed);
        }
        allowEmergencyIntervention = emergencyEnabled;
        CurrentCollisionPenalty    = collisionPenalty;

        // ── Per-agent: push each learner the Voronoi weight for ITS policy ──
        if (allUAVs == null || allUAVs.Count == 0)
        {
            // Episode reset fired before UAVs registered — Voronoi push will retry next episode
            Debug.LogWarning("[Curriculum] allUAVs empty when applying curriculum; Voronoi weight not pushed this episode.");
        }
        else
        {   // Apply scene-wide hold steps (swarm-level)
            this.holdSteps = scenewideHoldSteps;
            this.holdSteps = 50;   // stricter: the swarm must hold the gate for 3 s (150 physics steps
            foreach (var uav in allUAVs)
            {
                if (uav == null) continue;
                var learner = uav.GetComponent<PIEAS_UAV_LEARNER>();
                var bp = uav.GetComponent<Unity.MLAgents.Policies.BehaviorParameters>();
                if (learner == null || bp == null) continue;

                //float w = bp.BehaviorName.Contains("Target1") ? t1Voronoi : t2Voronoi;
                //learner.SetVoronoiGuidanceWeight(w);

                bool isT1 = bp.BehaviorName.Contains("Target1");
    
                float w = isT1 ? t1Voronoi : t2Voronoi;
                learner.SetVoronoiGuidanceWeight(w);
                
                int holdSteps = Mathf.RoundToInt(isT1 ? t1Hold : t2Hold);
                learner.SetIndividualHoldSteps(holdSteps);
                learner.SetAgentSeparationPenaltyScale(separationPenaltyScale);
                learner.SetObstaclePenaltyScale(obstaclePenaltyScale);

                learner.SetProgressWeight(isT1   ? t1Prog : t2Prog);
                learner.SetCollectiveWeight(isT1 ? t1Coll : t2Coll);
            }
        }
        // Read curriculum-controlled success gate thresholds
        if (Academy.IsInitialized)
        {
            coverageGateTarget = Academy.Instance.EnvironmentParameters.GetWithDefault(
                "coverage_gate", 0.60f);//0.75
            successGateTarget = Academy.Instance.EnvironmentParameters.GetWithDefault(
                "success_gate", 0.25f);//0.30f
            holdToleranceRadius = Academy.Instance.EnvironmentParameters.GetWithDefault(
                "hold_tolerance_radius", 3f); //6 
            spawnDistanceFactor = Academy.Instance.EnvironmentParameters.GetWithDefault(
                "spawn_distance_factor", 1.0f);//1.0
            UpdateSpawnDifficultyForCurriculum(spawnDistanceFactor);  
            /*float spawnProgress = Mathf.Clamp01((float)episodeCount / spawnRampEpisodes);
            UpdateSpawnDifficultyForCurriculum(spawnProgress);
            Academy.Instance.StatsRecorder.Add("curriculum/spawn_progress", spawnProgress);*/     
            
            // Log for TensorBoard verification
            Academy.Instance.StatsRecorder.Add("curriculum/coverage_gate", coverageGateTarget);
            Academy.Instance.StatsRecorder.Add("curriculum/success_gate", successGateTarget);
            Academy.Instance.StatsRecorder.Add("curriculum/hold_tolerance_radius", holdToleranceRadius);
            Academy.Instance.StatsRecorder.Add("curriculum/spawn_distance_factor", spawnDistanceFactor);
            Academy.Instance.StatsRecorder.Add("curriculum/min_target_dist", minTargetDistanceFromAgents);
            
        }
        // ── Log everything (both policies' curves visible) ──
        var stats = Academy.Instance.StatsRecorder;
        stats.Add("curriculum/spawn_radius_factor_t1",     t1Spawn);
        stats.Add("curriculum/spawn_radius_factor_t2",     t2Spawn);
        stats.Add("curriculum/collision_penalty_t1",       t1Collide);
        stats.Add("curriculum/collision_penalty_t2",       t2Collide);
        stats.Add("curriculum/emergency_intervention_t1",  t1Emerg);
        stats.Add("curriculum/emergency_intervention_t2",  t2Emerg);
        stats.Add("curriculum/voronoi_guidance_weight_t1", t1Voronoi);
        stats.Add("curriculum/voronoi_guidance_weight_t2", t2Voronoi);
        stats.Add("curriculum/target_speed_t1",            t1Speed);
        stats.Add("curriculum/target_speed_t2",            t2Speed);
        stats.Add("curriculum/hold_duration_t1", t1Hold);
        stats.Add("curriculum/hold_duration_t2", t2Hold);
        stats.Add("curriculum/separation_penalty_scale", separationPenaltyScale);
        stats.Add("curriculum/obstacle_penalty_scale",   obstaclePenaltyScale);

        stats.Add("curriculum/progress_weight_t1",   t1Prog);
        stats.Add("curriculum/progress_weight_t2",   t2Prog);
        stats.Add("curriculum/collective_weight_t1", t1Coll);
        stats.Add("curriculum/collective_weight_t2", t2Coll);
    }
    private float InterpolateParam(string key, float target)
    {
        if (!previousParamValues.TryGetValue(key, out float prev))
        {
            // First time seeing this param — no interpolation needed
            previousParamValues[key] = target;
            return target;
        }

        if (Mathf.Approximately(prev, target))
        {
            return target; // No transition happening
        }

        // Detect new transition
        if (!transitionEpisodesRemaining.ContainsKey(key))
        {
            transitionEpisodesRemaining[key] = TRANSITION_EPISODES;
        }

        int remaining = transitionEpisodesRemaining[key];
        float t = 1f - (remaining / (float)TRANSITION_EPISODES);
        float smoothed = Mathf.Lerp(prev, target, t);

        // Decrement next call
        transitionEpisodesRemaining[key]--;
        if (transitionEpisodesRemaining[key] <= 0)
        {
            transitionEpisodesRemaining.Remove(key);
            previousParamValues[key] = target;
        }

        return smoothed;
    }

    private float CalculateEnhancedSuccessRate()
    {
        float coordination = GetVoronoiCompliance();
        float coverage = GetTargetCoverage();
        float speed = GetAverageTargetReachTime();

        return coordination * coordinationWeight +
               coverage * coverageWeight +
               (1.0f - speed / maxBonusTime) * speedWeight;
    }

    public float GetTargetCoverage()
    {
        if (allTargets.Count == 0) return 0f;

        // Calculate world radius from normalized radius
        float R = PIEAS_UAV.EnvironmentRadius;
        float targetRadiusWorld = agentSuccessRadius;
        //float targetRadiusWorld = successNormRadius * R;

        int coveredTargets = 0;

        foreach (var target in allTargets)
        {
            // Check if target has at least one agent within service radius
            bool isCovered = allUAVs.Any(uav =>
                Vector3.Distance(uav.transform.position, target.position) <= targetRadiusWorld);

            if (isCovered) coveredTargets++;
        }

        return (float)coveredTargets / allTargets.Count;
    }

    private float GetAverageTargetReachTime()
    {
        if (allUAVs.Count == 0) return maxBonusTime;

        var learnerUAVs = allUAVs.OfType<PIEAS_UAV_LEARNER>().ToList();
        if (learnerUAVs.Count == 0) return maxBonusTime;

        float totalTime = 0f;
        int successfulAgents = 0;

        foreach (var uav in learnerUAVs)
        {
            if (uav.HasReachedTarget())
            {
                totalTime += uav.GetTimeToReachTarget();
                successfulAgents++;
            }
        }

        return successfulAgents > 0 ? totalTime / successfulAgents : maxBonusTime;
    }
    public float GetEnhancedSuccessRate()
    {
        return CalculateEnhancedSuccessRate();
    }

    // ============================================
    //  AssignInitialTargets
    // ============================================

    void AssignInitialTargets()
    {
        if (allUAVs.Count == 0 || allTargets.Count == 0)
        {
            Debug.LogError("[SwarmManager] Cannot assign: No UAVs or targets available");
            return;
        }

        //Debug.Log($"[SwarmManager] Assigning {allUAVs.Count} UAVs to {allTargets.Count} targets");

        // Calculate ideal distribution
        int baseCount = allUAVs.Count / allTargets.Count;
        int remainder = allUAVs.Count % allTargets.Count;

        int[] idealDistribution = new int[allTargets.Count];
        for (int i = 0; i < allTargets.Count; i++)
        {
            idealDistribution[i] = baseCount + (i < remainder ? 1 : 0);
        }

        //Debug.Log($"[SwarmManager] Ideal distribution: [{string.Join(", ", idealDistribution)}]");

        // === PHASE 1: TRY VORONOI ASSIGNMENTS ===Get Voronoi recommendations (already computed in DelayedVoronoiAndAssignment)
        Dictionary<PIEAS_UAV, int> voronoiRecommendations = new Dictionary<PIEAS_UAV, int>();

        foreach (var uav in allUAVs)
        {
            if (uav == null) continue;

            int recommendation = -1;
            if (voronoiSystem != null && voronoiSystem.enabled)
            {
                recommendation = voronoiSystem.GetVoronoiTargetForAgent(uav);
            }

            voronoiRecommendations[uav] = recommendation;
        }

        // Count Voronoi distribution--how many UAVs Voronoi assigned to each target
        int[] voronoiCounts = new int[allTargets.Count];
        foreach (var kvp in voronoiRecommendations)
        {
            if (kvp.Value >= 0 && kvp.Value < allTargets.Count)
            {
                voronoiCounts[kvp.Value]++;
            }
        }

        //Debug.Log($"[SwarmManager] Voronoi distribution: [{string.Join(", ", voronoiCounts)}]");

        // === PHASE 2: IDENTIFY PROBLEMS ===
        List<int> emptyTargets = new List<int>();
        List<int> overloadedTargets = new List<int>();

        for (int i = 0; i < allTargets.Count; i++)
        {
            if (voronoiCounts[i] == 0)
            {
                emptyTargets.Add(i);
            }
            else if (voronoiCounts[i] > idealDistribution[i] * 1.5f)  // 50% over ideal
            {
                overloadedTargets.Add(i);
            }
        }

        // === PHASE 3: BALANCE USING DISTANCE-BASED REALLOCATION ===
        if (emptyTargets.Count > 0)
        {
            Debug.Log("[SwarmManager] Applying distance-based balancing...");

            // For each empty target, find closest UAVs and reassign them
            foreach (int emptyTargetIdx in emptyTargets)
            {
                Transform emptyTarget = allTargets[emptyTargetIdx];
                int needed = idealDistribution[emptyTargetIdx];

                // Find closest UAVs regardless of current assignment
                var candidatesByDistance = allUAVs
                    .Where(u => u != null && u.UAV != null)
                    .Select(u => new {
                        UAV = u,
                        Distance = Vector3.Distance(u.UAV.position, emptyTarget.position),
                        CurrentTarget = voronoiRecommendations[u]
                    })
                    .OrderBy(x => x.Distance)
                    .ToList();

                int assigned = 0;
                foreach (var candidate in candidatesByDistance)
                {
                    if (assigned >= needed) break;

                    int currentTarget = candidate.CurrentTarget;

                    // Steal from overloaded targets first, then from anyone
                    bool canSteal = currentTarget < 0 ||  // Unassigned
                                   overloadedTargets.Contains(currentTarget) ||  // Overloaded
                                   voronoiCounts[currentTarget] > idealDistribution[currentTarget];  // Above ideal

                    if (canSteal)
                    {
                        // Update tracking
                        if (currentTarget >= 0 && currentTarget < allTargets.Count)
                        {
                            voronoiCounts[currentTarget]--;
                        }

                        voronoiRecommendations[candidate.UAV] = emptyTargetIdx;
                        voronoiCounts[emptyTargetIdx]++;
                        assigned++;


                    }
                }

            }
        }

        //Debug.Log($"[SwarmManager] Final distribution: [{string.Join(", ", voronoiCounts)}]");

        // === PHASE 4: APPLY FINAL ASSIGNMENTS ===
        int successCount = 0;
        int failCount = 0;

        foreach (var kvp in voronoiRecommendations)
        {
            PIEAS_UAV uav = kvp.Key;
            int targetIndex = kvp.Value;

            // Last resort: round-robin if still invalid
            if (targetIndex < 0 || targetIndex >= allTargets.Count)
            {
                targetIndex = allUAVs.IndexOf(uav) % allTargets.Count;
                Debug.LogWarning($"[SwarmManager] Emergency round-robin for {uav.name} → Target {targetIndex}");
            }

            bool success = AssignUAVToTarget(uav, targetIndex);

            if (success)
            {
                successCount++;
            }
            else
            {
                failCount++;
                Debug.LogError($"[SwarmManager] FAILED to assign {uav.name} to Target {targetIndex}!");
            }
        }

        Debug.Log($"[SwarmManager] Assignment complete: {successCount} successful, {failCount} failed");

        // === PHASE 5: VERIFY AND FIX EMPTY TARGETS ===
        //Debug.Log("=== FINAL ASSIGNMENT VERIFICATION ===");


        for (int t = 0; t < allTargets.Count; t++)
        {
            int count = GetUAVCountForTarget(t);

            if (count == 0)
            {
                Debug.LogError($"❌ Target {t}: EMPTY! Applying emergency fix...");

                // Emergency: Force assign nearest UAV
                PIEAS_UAV nearest = FindNearestUAV(allTargets[t]);
                if (nearest != null)
                {
                    AssignUAVToTarget(nearest, t);
                    Debug.LogWarning($"  Emergency: Moved {nearest.name} to Target {t}");
                }
            }
            else
            {
                //Debug.Log($"✓ Target {t}: {count} UAVs (ideal: {idealDistribution[t]})");
            }
        }

    }

    void StartNewEpisode()
    {
        episodeResetDone = false;
    }

    public bool IsValidAssignment(PIEAS_UAV uav, int targetIndex)   //hybrid
    {
        if (targetIndex < 0 || targetIndex >= allTargets.Count)
            return false;

        // Always allow staying with current target (no-op)
        if (GetUAVTarget(uav) == targetIndex)
            return true;

        int capacity = (targetCapacities != null && targetIndex < targetCapacities.Length)
            ? targetCapacities[targetIndex]
            : int.MaxValue;

        int currentCount = GetUAVCountForTarget(targetIndex);

        // Strict < so the *resulting* count never exceeds (capacity + softOverflowAllowance)
        return currentCount < capacity + Mathf.Max(0, softOverflowAllowance);
    }


    //Query Interface
    public int GetUAVTarget(PIEAS_UAV uav)
    {
        if (uav == null) return -1;

        // Use tracked assignment
        if (uavTargetMap.TryGetValue(uav, out int targetIndex))
        {
            return targetIndex;
        }

        // If not in map, return -1 (unassigned)
        return -1;

    }


    public Transform GetUAVTargetTransform(PIEAS_UAV uav)
    {
        int targetIndex = GetUAVTarget(uav);
        return targetIndex >= 0 ? allTargets[targetIndex] : null;
    }

    public int GetUAVCountForTarget(Transform target)
    {
        int targetIndex = allTargets.IndexOf(target);
        return targetIndex >= 0 ? GetUAVCountForTarget(targetIndex) : 0;
    }

    public int GetUAVCountForTarget(int targetIndex)
    {
        return uavTargetMap.Values.Count(t => t == targetIndex);
    }

    public Transform GetTargetByIndex(int index)
    {
        return index >= 0 && index < allTargets.Count ? allTargets[index] : null;
    }

    public int GetTargetIndex(Transform target)
    {
        return allTargets.IndexOf(target);
    }

    public int GetTargetCount() => allTargets.Count;

    bool IsSystemReady() => systemReady;



    void OnTargetDestroyed(Transform targetRoot, PIEAS_UAV hitter)
    {
        if (targetRoot == null) return;

        // 1) Find and remove the target from our list
        int idx = allTargets.IndexOf(targetRoot);
        if (idx >= 0)
        {
            allTargets.RemoveAt(idx);

            // Shift/clear UAV->target mapping that pointed at this target
            var keys = new List<PIEAS_UAV>(uavTargetMap.Keys);
            foreach (var u in keys)
            {
                int cur = uavTargetMap[u];
                if (cur == idx) uavTargetMap[u] = -1;         // lost target
                else if (cur > idx) uavTargetMap[u] = cur - 1; // shift down
            }
        }

        // 2) (Optional) destroy the actual GameObject
        if (targetRoot.gameObject != null)
            Destroy(targetRoot.gameObject);

        // 3) Reassign any agents that now have no valid target
        ReassignAgentsFromMissingTargets();
    }

    void ReassignAgentsFromMissingTargets()
    {
        // choose a policy you already have; here’s a safe default
        for (int i = 0; i < allUAVs.Count; i++)
        {
            var uav = allUAVs[i];
            int cur = GetUAVTarget(uav);             // returns -1 if none
            if (cur < 0 || cur >= allTargets.Count)  // invalid/missing target
            {
                int newIdx = ChooseLeastLoadedTargetIndex(); // implement or reuse your own
                if (newIdx >= 0)
                    AssignUAVToTarget(uav, newIdx);
            }
        }
    }


    int ChooseLeastLoadedTargetIndex()
    {
        if (allTargets.Count == 0) return -1;

        // Get behavior name (e.g., "PPO_A" or "PPO_B")
        string myPolicy = GetComponent<BehaviorParameters>().BehaviorName;

        var dist = GetTargetDistributionForPolicy(myPolicy);
        //var dist = GetTargetDistributionForPolicy(); // you already have this
        int best = 0;
        for (int i = 1; i < dist.Length; i++)
            if (dist[i] < dist[best]) best = i;
        return best;
    }



    // Calculate load balance quality for looging. evaluating voronoi
    public float GetLoadBalanceScore()
    {
        if (allTargets == null || allTargets.Count == 0) return 0f;
        int totalUAVs = allUAVs != null ? allUAVs.Count : 0;
        // In partial observability, global load balance is unknown
        /*if (enablePartialObservability)
        {
            // Return neutral value - agent must estimate from local observations
            return 0.5f;
        }*/
        
        // FULL OBSERVABILITY - original behavior
        // Calculate actual load balance
        //int totalUAVs = allUAVs.Count;
        float idealPerTarget = (float)totalUAVs / allTargets.Count;

        float totalDeviation = 0f;
        int validTargets = 0;

        foreach (var target in allTargets)
        {
            if (target == null) continue;

            int assignedCount = GetUAVCountForTarget(target);
            float deviation = Mathf.Abs(assignedCount - idealPerTarget);
            totalDeviation += deviation;
            validTargets++;
        }

        if (validTargets == 0) return 0f;

        float avgDeviation = totalDeviation / validTargets;
        float maxDeviation = idealPerTarget;  // Worst case: all on one target

        // Return 1.0 for perfect balance, 0.0 for maximum imbalance
        return maxDeviation > 0 ? 1f - (avgDeviation / maxDeviation) : 1f;
        
    }



    public float[] GetTargetDistributionForPolicy(string behaviorName)
    {
        float[] distribution = new float[allTargets.Count];
        //float[] distribution = new float[5];
        // Filter only UAVs of the same policy
        var samePolicyUAVs = allUAVs.Where(uav =>
            uav.GetComponent<BehaviorParameters>().BehaviorName == behaviorName).ToList();

        int totalUAVs = samePolicyUAVs.Count;
        if (totalUAVs == 0) return distribution;

        for (int i = 0; i < allTargets.Count; i++)
        {
            int count = samePolicyUAVs.Count(uav => GetUAVTarget(uav) == i);//allTargets[i]

            distribution[i] = (float)count / totalUAVs;
        }

        return distribution;
    }

    int GetUAVCountForTargetFromPolicy(Transform target, string policyName)
    {
        return allUAVs.Count(uav =>
            GetTargetByIndex(GetUAVTarget(uav)) == target &&
            uav.GetComponent<BehaviorParameters>().BehaviorName == policyName);
    }



    // Core assignment method - assigns UAV to target and updates all tracking

    public bool AssignUAVToTarget(PIEAS_UAV uav, int targetIndex)
    {
        if (uav == null || targetIndex < 0 || targetIndex >= allTargets.Count)
            return false;

        // Get previous target for event notification
        Transform previousTarget = GetUAVTargetTransform(uav);
        // training metrics v2: a hard (forced) target change while an episode is running
        if (!episodeTerminated && !isResetting && swarmStepCounter > 5 &&
            previousTarget != null && previousTarget != allTargets[targetIndex])
            tmMidEpisodeHardAssignments++;


        // === ADDED: Log unexpected reassignments ===
        if (previousTarget != null && previousTarget != allTargets[targetIndex])
        {
            //Debug.LogWarning($"[Voronoi] VORONOI REASSIGNMENT: {uav.name} " +
            //$"from Target {GetTargetIndex(previousTarget)} -> Target {targetIndex}");
        }


        // Update assignment mapping
        uavTargetMap[uav] = targetIndex;
        lastAssignmentTime[uav] = Time.time;

        // Set the UAV's current target
        Transform newTarget = allTargets[targetIndex];
        //uav.currentTarget = newTarget;
        uav.SetCurrentTarget(newTarget);

        // Update target assignments dictionary for quick lookups
        UpdateTargetAssignments(uav, targetIndex);

        // Fire events
        OnTargetChanged?.Invoke(uav, previousTarget, newTarget);

        if (debugMode)
        {

            //Debug.Log($"[Voronoi] {requestType} Assignment: UAV {uav.name} -> Target {targetIndex}");
        }

        return true;
    }


    // Update the target assignments dictionary for efficient queries

    void UpdateTargetAssignments(PIEAS_UAV uav, int targetIndex)
    {
        // Remove UAV from all target lists
        foreach (var kvp in targetAssignments.ToList())
        {
            if (kvp.Value.Contains(uav))
            {
                kvp.Value.Remove(uav);
            }
        }

        // Add UAV to new target list
        if (!targetAssignments.ContainsKey(targetIndex))
        {
            targetAssignments[targetIndex] = new List<PIEAS_UAV>();
        }

        targetAssignments[targetIndex].Add(uav);
    }


    // Get all UAVs assigned to a specific target

    List<PIEAS_UAV> GetUAVsForTarget(int targetIndex)
    {
        if (targetAssignments.TryGetValue(targetIndex, out List<PIEAS_UAV> uavs))
        {
            return new List<PIEAS_UAV>(uavs); // Return copy to prevent external modification
        }
        return new List<PIEAS_UAV>();
    }


    // Remove UAV from assignment system (when destroyed, etc.)
    void RemoveUAV(PIEAS_UAV uav)
    {
        if (uavTargetMap.ContainsKey(uav))
        {
            uavTargetMap.Remove(uav);
        }

        if (lastAssignmentTime.ContainsKey(uav))
        {
            lastAssignmentTime.Remove(uav);
        }

        // Remove from target assignments
        foreach (var kvp in targetAssignments.ToList())
        {
            if (kvp.Value.Contains(uav))
            {
                kvp.Value.Remove(uav);
            }
        }

        allUAVs.Remove(uav);
    }


    // Modified helper method to only count specific UAVs
    int CountAgentsNearTarget(Transform target, float radius, List<PIEAS_UAV> specificUAVs)
    {
        int count = 0;
        foreach (var agent in specificUAVs)
        {
            if (agent?.UAV != null &&
                Vector3.Distance(agent.UAV.position, target.position) <= radius)
            {
                count++;
            }
        }
        return count;
    }



    [ContextMenu("Debug System State")]
    void DebugSystemState()
    {
        Debug.Log($"=== SwarmManager Debug ===");
        Debug.Log($"System Ready: {systemReady}");
        //Debug.Log($"UAVs: {allUAVs.Count}, Targets: {allTargets.Count}");

        for (int i = 0; i < allTargets.Count; i++)
        {
            //Debug.Log($"Target {i}: {GetUAVCountForTarget(i)} UAVs");
        }
        //Debug.Log($"Load Balance Score: {GetLoadBalanceScore():F3}");
    }

    void FixedUpdate()
    {
        //Debug.Log($"[FixedUpdate] ready={isSystemReady} sys={systemReady} term={episodeTerminated} reset={isResetting} targets={(allTargets != null ? allTargets.Count : -1)}");
        // ═══════════════════════════════════════════════════════════════
        // GUARDS
        // ═══════════════════════════════════════════════════════════════
        if (!isSystemReady || episodeTerminated || isResetting) return;
        if (!systemReady || allTargets == null || allTargets.Count == 0) return;

        framesSinceStart++;
        swarmStepCounter++;
        SampleTrainingMetrics();   // training metrics v2

        // ── Closest approach between any two UAVs this episode ──
        for (int i = 0; i < allUAVs.Count; i++)
        {
            var a = allUAVs[i];
            if (a == null || a.UAV == null) continue;
            for (int j = i + 1; j < allUAVs.Count; j++)
            {
                var b = allUAVs[j];
                if (b == null || b.UAV == null) continue;
                float d = Vector3.Distance(a.UAV.position, b.UAV.position);
                if (d < episodeMinSeparation) episodeMinSeparation = d;
            }
        }


        // ── DIAGNOSTIC: per-physics-step target displacement ──
        if (allTargets[0] != null && Academy.IsInitialized)
        {
            float disp = (allTargets[0].position - _lastT0Pos).magnitude;
            if (disp < 5f)   // skip respawn teleports at episode start
            {
                Academy.Instance.StatsRecorder.Add("env/target_step_disp", disp);
            }
            _lastT0Pos = allTargets[0].position;
        }

        // ═══════════════════════════════════════════════════════════════
        // EXECUTION MODE & MONITORING
        // ═══════════════════════════════════════════════════════════════
        UpdateExecutionMode();

        if (enableVoronoiRebalancing && Time.time - lastVoronoiCheck > voronoiCheckInterval)
        {
            lastVoronoiCheck = Time.time;
            ValidateVoronoiCompliance();
        }

        // ═══════════════════════════════════════════════════════════════
        // PERIODIC VALIDATION (every 10 seconds)
        // ═══════════════════════════════════════════════════════════════
        if (Time.frameCount % 600 == 0)
        {
            int totalAssigned = targetAssignments.Values.Sum(list => list.Count);

            if (totalAssigned == 0 && allUAVs.Count > 0)
            {
                Debug.LogWarning($"[SwarmManager] Target assignments EMPTY! Rebuilding...");
                RebuildAllTargetAssignments();
            }
        }

        // ═══════════════════════════════════════════════════════════════
        // EPISODE TERMINATION: TIMEOUT ONLY
        // (Success is handled by CheckSwarmSuccess via ReportAgentSuccess)
        // ═══════════════════════════════════════════════════════════════
        if (swarmStepCounter < 100) return;
        if (swarmStepCounter >= swarmEpisodeLength)
        {
            Debug.Log($"<color=yellow>[SwarmManager] ⏱️ Episode TIMEOUT at step {swarmStepCounter}/{swarmEpisodeLength}</color>");
            lastEpisodeEndReason = EpisodeEndReason.Timeout;
            EndSwarmEpisode();
            //swarmStepCounter = 0;
            return;
        }

        

        MonitorCoverageStatus();

        /*if (allowEmergencyIntervention && Time.time - lastEmergencyCheck >= emergencyCheckInterval)
        {
            lastEmergencyCheck = Time.time;
            HandleEmergencyCoverage();
        }*/

        // ═══════════════════════════════════════════════════════════════
        // EMPTY TARGET BONUS (every 6 seconds)
        // ═══════════════════════════════════════════════════════════════
        if (enableDecentralizedExecution && Time.frameCount % 300 == 0)
        {
            CurrentEmptyTargetIndices.Clear();
            for (int i = 0; i < allTargets.Count; i++)
            {
                if (GetUAVsForTarget(i).Count == 0) CurrentEmptyTargetIndices.Add(i);
            }
        }

        // ═══════════════════════════════════════════════════════════════
        // SUCCESS CHECK (Single unified method)
        // ═══════════════════════════════════════════════════════════════
        if (!episodeTerminated)
        {
            CheckSwarmSuccess();  // ✅ Only ONE success check!
        }
       
    }

    void LateUpdate()
    {
        // Reset all "Pull" variables ONLY after all scripts have finished their updates
        currentSwarmDenseReward = 0f;
        currentStepCooperationBonus = 0f;
        isSwarmSuccessAchievedThisFrame = false;
    }

    private void CheckSwarmSuccess()
    {
        // ═══════════════════════════════════════════════════════════════
        // 0. Guards
        // ═══════════════════════════════════════════════════════════════
        if (swarmStepCounter < 100) return;
        //if (collectiveSuccessAwarded || episodeTerminated) return;
        if (episodeTerminated) return;
        if (allUAVs == null || allUAVs.Count == 0 || allTargets == null || allTargets.Count == 0)
            return;

        // ═══════════════════════════════════════════════════════════════
        // 1. Count successes and coverage + Quality Metrics
        // ═══════════════════════════════════════════════════════════════
        int agentsSuccessful = agentsInSuccessState.Count;
        int agentsAtTarget = agentsCurrentlyAtTarget.Count;

        bool[] targetHasSuccess = new bool[allTargets.Count];
        int voronoiAligned = 0;
        int totalAgentsWithTargets = 0;  // ✅ FIX: Count ALL agents, not just successful

        int[] pTotal = new int[3], pSuccess = new int[3], pAtTarget = new int[3];
        int[] pAligned = new int[3], pWithTarget = new int[3];
        bool[,] pTargetHasSuccess = new bool[3, allTargets.Count];
        
        float holdProgress = swarmholdCounter / holdSteps;

        foreach (var uav in allUAVs)
        {
            if (uav == null) continue;
            int pol = GetPolicyIndex(uav);
            if (pol > 0)
            {
                pTotal[pol]++;
                if (agentsInSuccessState.Contains(uav))
                {
                    pSuccess[pol]++;
                    int tt = GetUAVTarget(uav);
                    if (tt >= 0 && tt < allTargets.Count) pTargetHasSuccess[pol, tt] = true;
                }
                if (agentsCurrentlyAtTarget.Contains(uav)) pAtTarget[pol]++;
                int ct = GetUAVTarget(uav);
                if (ct >= 0)
                {
                    pWithTarget[pol]++;
                    if (voronoiSystem != null && voronoiSystem.GetVoronoiTargetForAgent(uav) == ct) pAligned[pol]++;
                }
            }

            // ✅ FIX: Check coverage for successful agents
            if (agentsInSuccessState.Contains(uav))
            {
                int t = GetUAVTarget(uav);
                if (t >= 0 && t < allTargets.Count)
                {
                    targetHasSuccess[t] = true;
                }
            }

            // ✅ FIX: Check Voronoi alignment for ALL agents with targets
            int currentTarget = GetUAVTarget(uav);
            if (currentTarget >= 0)
            {
                totalAgentsWithTargets++;

                //if (voronoiSystem != null)
                if (voronoiSystem != null && voronoiSystem.GetVoronoiTargetForAgent(uav) == currentTarget)
                {
                    voronoiAligned++;
                }
            }
        }

        int coveredTargets = 0;
        for (int i = 0; i < targetHasSuccess.Length; i++)
            if (targetHasSuccess[i]) coveredTargets++;

        // --- Per-target coverage & load logging (starvation diagnostic) ---
        if (Academy.IsInitialized)
        {
            var s = Academy.Instance.StatsRecorder;
            int minLoad = int.MaxValue;
            int maxLoad = 0;
            for (int i = 0; i < allTargets.Count; i++)
            {
                int load = GetUAVCountForTarget(i);
                float covered = targetHasSuccess[i] ? 1f : 0f;

                s.Add($"per_target/target_{i}_covered", covered);
                s.Add($"per_target/target_{i}_load", load);

                if (load < minLoad) minLoad = load;
                if (load > maxLoad) maxLoad = load;
            }

            s.Add("coordination/min_target_load", minLoad == int.MaxValue ? 0 : minLoad);
            s.Add("coordination/max_target_load", maxLoad);
            s.Add("coordination/load_spread", maxLoad - (minLoad == int.MaxValue ? 0 : minLoad));

            float worstCovered = 1f;
            for (int i = 0; i < targetHasSuccess.Length; i++)
                worstCovered = Mathf.Min(worstCovered, targetHasSuccess[i] ? 1f : 0f);
            s.Add("coordination/worst_target_covered", worstCovered);
        }

        
        float targetCoverage = (float)coveredTargets / allTargets.Count; // Fractional coverage
        float successRate = (float)agentsSuccessful / allUAVs.Count;
        float atTargetRate = (float)agentsAtTarget / allUAVs.Count;
    
        // Voronoi compliance should measure ALL agents, not just successful ones
        float voronoiCompliance = totalAgentsWithTargets > 0 ? (float)voronoiAligned / totalAgentsWithTargets : 0f;
        float loadBalance = GetLoadBalanceScore(); // 0-1, where 1 = perfect distribution

        // expose for CSV logging during inference runs
        LastTargetCoverage = targetCoverage;
        LastSuccessRate    = successRate;
        LastLoadBalance    = loadBalance;



        // ═══════════════════════════════════════════════════════════════
        // Harmonic Progress Score (0–1)
        // Penalizes imbalance between metrics
        // ═══════════════════════════════════════════════════════════════
        UpdateHarmonicHoldFraction();
        float eps = 1e-4f;

        // Core weights (must sum to 1)
        float wCoverage = 0.40f;
        float wSuccess = 0.35f;
        float wBalance = 0.25f;

        // Harmonic mean (weighted)
        /*float harmonicProgress =
            (wCoverage + wSuccess + wBalance) /
            (
                (wCoverage / Mathf.Max(targetCoverage, eps)) +
                (wSuccess / Mathf.Max(successRate, eps)) +
                (wBalance / Mathf.Max(loadBalance, eps))
            );*/
        float harmonicProgress =
            (wCoverage + wBalance) /
            (
                (wCoverage / Mathf.Max(targetCoverage, eps)) +
                (wBalance / Mathf.Max(loadBalance, eps))
            );

        // Optional soft clamp to avoid spikes
        harmonicProgress = Mathf.Clamp01(harmonicProgress);

        // ═══════════════════════════════════════════════════════════════
        // 2. Determine tier & build rate
        // ═══════════════════════════════════════════════════════════════
        float buildRate = 0f;
        string tier = "NONE";

        float requiredFullCoverage = 1f;   // Keep main goal intact
        float partialCoverageFraction = 0.50f; // Threshold for building hold
        float midCoverageFraction = 0.75f;

        // ✅ FIXED: Added load balance requirement for top tiers
        if (coveredTargets == allTargets.Count && successRate >= 0.80f && loadBalance >= 0.70f)
        {
            buildRate = 2.0f; tier = "EXCELLENT";
        }
        else if (coveredTargets == allTargets.Count && successRate >= 0.60f && loadBalance >= 0.60f)
        {
            buildRate = 1.5f; tier = "GOOD";
        }
        else if (coveredTargets == allTargets.Count && successRate >= 0.40f)
        {
            buildRate = 1.0f; tier = "PARTIAL";
        }
        // Fractional coverage tiers: allow hold accumulation below 100%
        else if (targetCoverage >= midCoverageFraction && successRate >= 0.30f)
        {
            buildRate = 0.5f; tier = "BUILDING";
        }
        else if (targetCoverage >= partialCoverageFraction && successRate >= 0.20f)
        {
            buildRate = 0.2f; tier = "EMERGING";
        }
        else if (targetCoverage >= partialCoverageFraction && successRate >= 0.10f)
        {
            buildRate = 0.08f; tier = "STRUGGLING";
        }
        else if (targetCoverage >= 0.25f && successRate >= 0.06f)
        {
            buildRate = 0.04f; tier = "LEARNING";
        }
        else if (targetCoverage >= 0.25f)
        {
            buildRate = 0.02f; tier = "RECOVERING";
        }
        else
        {
            buildRate = 0f; tier = "BROKEN";
        }

        /*else if (targetCoverage >= 0.75f && successRate >= 0.30f && loadBalance >= 0.50f)
        {
            buildRate = 0.5f; tier = "BUILDING";
        }
        else if (targetCoverage >= 0.50f && successRate >= 0.20f)
        {
            buildRate = 0.2f; tier = "EMERGING";
        }
        // ✅ FIX: Allow early learning progress to build hold counter
        else if (targetCoverage >= 0.50f && successRate >= 0.10f)
        {
            buildRate = 0.08f; tier = "STRUGGLING";  // Small progress for early learning
        }
        else if (targetCoverage >= 0.25f && successRate >= 0.06f)
        {
            buildRate = 0.04f; tier = "LEARNING";  // Minimal progress for 1-2 successful agents
        }
        else if (targetCoverage >= 0.25f)
        {
            buildRate = 0.02f;
            tier = "RECOVERING";   // ⬅ new tier
        }
        else
        {
            buildRate = 0f;
            tier = "BROKEN";       // ⬅ explicit terminal tier
        }*/


        // ✅ NEW: Penalize poor load balance
        if (loadBalance < 0.6f && tier != "NONE" && tier != "FAILED" && tier != "BROKEN")
        {
            buildRate *= 0.5f;
            tier += "_UNBALANCED";
        }

        // Limit max build rate if nearing full hold
        if (swarmholdCounter > holdSteps * 0.8f)
        {
            buildRate = Mathf.Min(buildRate, 0.3f);
        }
    
        currentTier = tier;


        // ═══════════════════════════════════════════════════════════════
        // 3. Update hold counter (with grace frames)
        // ═══════════════════════════════════════════════════════════════
        //bool certificationEligible = tier.Contains("BUILDING") || tier.Contains("PARTIAL") || 
        //tier.Contains("GOOD") || tier.Contains("EXCELLENT") ||
        //tier.Contains("EMERGING") || tier.Contains("STRUGGLING") ||
        //tier.Contains("LEARNING");  // ✅ Include early learning tiers

        // Sticky BROKEN logic: do not reset HOLD immediately
        float minimalBuildRate = 0.02f; // minimal accumulation for early learning tiers
        //float appliedBuildRate = Mathf.Max(buildRate, minimalBuildRate);
        // Harmonic-scaled build rate
        float harmonicScaledBuild = buildRate * Mathf.Lerp(0.25f, 1.0f, harmonicProgress);

        // Prevent total stagnation in early learning
        float appliedBuildRate = Mathf.Max(harmonicScaledBuild, minimalBuildRate);

        if (tier == "BROKEN")
        {
            // BROKEN tier: reset hold counter but allow "sticky" accumulation after grace frames
            //swarmholdCounter = 0f;
            //safetyFailCounter = 0;
            
            float decay = appliedBuildRate * 0.3f;   // same decay as the non-cert branch
            swarmholdCounter = Mathf.Max(0f, swarmholdCounter - decay);
            safetyFailCounter = 0;
        }
        else
        {
            //bool certificationEligible = (swarmholdCounter > 0f || tier != "NONE");
            bool certificationEligible = harmonicProgress >= 0.15f;


            if (certificationEligible)
            {
                swarmholdCounter += appliedBuildRate;
                safetyFailCounter = 0;
            }
            else
            {
                safetyFailCounter++;

                if (safetyFailCounter > safetyGraceFrames)
                {
                    //swarmholdCounter -= Mathf.Max(0.5f, appliedBuildRate);
                    //float decay = Mathf.Lerp(0.1f, 0.6f, 1f - harmonicProgress);
                    float decay = appliedBuildRate * 0.3f;
                    swarmholdCounter -= decay;
                    safetyFailCounter = 0;
                }
            }

            // Lock to BROKEN if counter exceeds "grace" frames of inactivity
            if (swarmholdCounter <= 0f && safetyFailCounter >= 50) // 50 steps of no progress
            {
                tier = "BROKEN";
                swarmholdCounter = 0f;
                safetyFailCounter = 0;
            }
        }

        // Clamp swarmholdCounter
        swarmholdCounter = Mathf.Clamp(swarmholdCounter, 0f, holdSteps);
        IsSwarmHolding = swarmholdCounter > 0f;
        
        // Debug log
        //Debug.Log($"[HOLD-TRACE] Step={swarmStepCounter} | Hold={swarmholdCounter:F2}/{holdSteps} | Tier={tier} | Build={appliedBuildRate:F2} | CertEligible={tier != "BROKEN" && swarmholdCounter > 0f}");

       
        

        // ═══════════════════════════════════════════════════════════════
        // 4. ✅ NEW: Island Migration Fitness Calculation
        // ═══════════════════════════════════════════════════════════════
        float islandFitness = targetCoverage * 0.35f +
                              successRate * 0.25f +
                              loadBalance * 0.20f +
                              voronoiCompliance * 0.10f +
                              (swarmholdCounter / holdSteps) * 0.10f;

        // ═══════════════════════════════════════════════════════════════
        // 5. Debug instrumentation (every 25 steps)
        // ═══════════════════════════════════════════════════════════════
        /*if (swarmStepCounter % 25 == 0)
        {
            Debug.Log(
                $"[SwarmSuccess] Step={swarmStepCounter} | " +
                $"Coverage={coveredTargets}/{allTargets.Count} ({targetCoverage:P0}) | " +
                $"Success={agentsSuccessful}/{allUAVs.Count} ({successRate:P0}) | " +
                $"Voronoi={voronoiCompliance:P0} | Balance={loadBalance:F2} | " +
                $"Hold={swarmholdCounter:F1}/{holdSteps} | Tier={tier} | Fitness={islandFitness:F3}"
            );
        }*/
   
        // ═══════════════════════════════════════════════════════════════
        // 6. Trigger success (deterministic)
        // ═══════════════════════════════════════════════════════════════
        //if (swarmholdCounter >= holdSteps)
        if (swarmholdCounter >= holdSteps && !collectiveSuccessAwarded)
        {
            float requiredCoverage = Mathf.Lerp(coverageGateTarget * 0.67f, coverageGateTarget, holdProgress);
            float requiredSuccess  = Mathf.Lerp(successGateTarget  * 0.67f, successGateTarget,  holdProgress);
            bool finalGateOK = targetCoverage >= requiredCoverage && successRate >= requiredSuccess;
        
            if (finalGateOK)
            {
                finalGateFailCounter = 0;

                collectiveSuccessAwarded = true;
                isSwarmSuccessAchievedThisFrame = true;

                float duration = Time.time - episodeStartTime;
                currentEpisodeTimeBonus = CalculateTimeBonusMultiplier(duration);
                lastEpisodeEndReason = EpisodeEndReason.CollectiveSuccess;

                Debug.Log($"<color=green>╔═══════════════════════════════════════════════════════╗</color>");
                Debug.Log($"<color=green>║            SWARM SUCCESS ACHIEVED                    ║</color>");
                Debug.Log($"<color=green>╠═══════════════════════════════════════════════════════╣</color>");
                Debug.Log($"<color=green>║ Coverage:   {coveredTargets}/{allTargets.Count} ({targetCoverage:P0})                     ║</color>");
                Debug.Log($"<color=green>║ Successful: {agentsSuccessful}/{allUAVs.Count} ({successRate:P0})                    ║</color>");
                Debug.Log($"<color=green>║ Voronoi:    {voronoiCompliance:P0}                              ║</color>");
                Debug.Log($"<color=green>║ Balance:    {loadBalance:F2}                                ║</color>");
                Debug.Log($"<color=green>║ Fitness:    {islandFitness:F3}                              ║</color>");
                Debug.Log($"<color=green>║ Time:       {duration:F1}s                               ║</color>");
                Debug.Log($"<color=green>╚═══════════════════════════════════════════════════════╝</color>");

                if (Academy.IsInitialized)
                {
                    var s = Academy.Instance.StatsRecorder;
                    //s.Add("swarm/success", 1f);
                    //s.Add("swarm/final_success_rate", successRate);
                   
                    //s.Add("swarm/final_load_balance", loadBalance);
                    
                    s.Add("swarm/time_to_success", duration);
                }

                //StartCoroutine(DelayedEpisodeEnd());
            }
            else
            {
                finalGateFailCounter++;

                if (finalGateFailCounter > finalGateGraceFrames)
                {
                    Debug.LogWarning(
                        $"[SwarmSuccess] Hold reached but gate failed " +
                        $"(Coverage={targetCoverage:P0} vs {requiredCoverage:P0}, " +
                        $"Success={successRate:P0} vs {requiredSuccess:P0}). Soft-reset."
                    );

                    swarmholdCounter = holdSteps * 0.5f;
                    finalGateFailCounter = 0;
                }
            }
        }

        
        // ═══════════════════════════════════════════════════════════════
        // 7. ✅ ENHANCED: TensorBoard Metrics (every 50 steps)
        // ═══════════════════════════════════════════════════════════════
        if (Academy.IsInitialized && swarmStepCounter % 50 == 0)
        {
            var stats = Academy.Instance.StatsRecorder;
        
            // Core metrics
            stats.Add("swarm/target_coverage", targetCoverage);
            
            stats.Add("swarm/success_rate", successRate);
            stats.Add("swarm/at_target_rate", atTargetRate);
        
            // ✅ NEW: Quality metrics
            
            stats.Add("swarm/load_balance", loadBalance);
                
            // Mean distance to assigned target, whole swarm (no policy split)
            float distSum = 0f; int distN = 0;
            foreach (var uav in allUAVs)
            {
                if (uav == null || uav.UAV == null || uav.CurrentTarget == null) continue;
                distSum += Vector3.Distance(uav.UAV.position, uav.CurrentTarget.position);
                distN++;
            }
            if (distN > 0) stats.Add("swarm/mean_distance_to_target", distSum / distN);
            
            // Hold progression
            stats.Add("swarm/hold_counter", swarmholdCounter);
            stats.Add("swarm/hold_progress", swarmholdCounter / holdSteps);
            stats.Add("swarm/build_rate", buildRate);
            stats.Add("swarm/harmonic_hold_fraction", harmonicHoldFraction);
   
            // ✅ NEW: Island fitness
            stats.Add("swarm/island_fitness", islandFitness);
        
            // ✅ NEW: Tier distribution tracking
            stats.Add($"swarm/tier_is_excellent", tier.Contains("EXCELLENT") ? 1f : 0f);
            stats.Add($"swarm/tier_is_good", tier.Contains("GOOD") ? 1f : 0f);
            stats.Add($"swarm/tier_is_partial", tier.Contains("PARTIAL") ? 1f : 0f);
            stats.Add($"swarm/tier_is_building", tier.Contains("BUILDING") ? 1f : 0f);
            stats.Add($"swarm/tier_is_unbalanced", tier.Contains("UNBALANCED") ? 1f : 0f);

            for (int p = 1; p <= 2; p++)
            {
                if (pTotal[p] == 0) continue;
                int pCovered = 0;
                for (int i = 0; i < allTargets.Count; i++) if (pTargetHasSuccess[p, i]) pCovered++;

                stats.Add($"swarm/Policy{p}_success_rate",       (float)pSuccess[p]  / pTotal[p]);
                stats.Add($"swarm/Policy{p}_at_target_rate",     (float)pAtTarget[p] / pTotal[p]);
                stats.Add($"swarm/Policy{p}_voronoi_compliance", pWithTarget[p] > 0 ? (float)pAligned[p] / pWithTarget[p] : 0f);
                stats.Add($"swarm/Policy{p}_target_coverage",    (float)pCovered / allTargets.Count);
                stats.Add($"swarm/Policy{p}_agent_count",        pTotal[p]);
            }
        }
    }


    
    public void UpdateHarmonicHoldFraction()
    {
        if (allTargets.Count == 0)
        {
            harmonicHoldFraction = 0f;
            return;
        }

        float sumInverse = 0f;
        int activeTargets = 0;

        foreach (var target in allTargets)
        {
            if (target == null) continue;

            int targetIndex = GetTargetIndex(target);
            if (targetIndex < 0)
            {
                // Optional warning – remove or comment out after testing
                // Debug.LogWarning($"[Swarm] Target {target?.name ?? "null"} not found in allTargets");
                continue;
            }

            // Declare outside the if block so they are visible later
            int load = 0;
            int ideal = 0;

            // Assign only if valid index
            load = GetTargetLoad(targetIndex);
            ideal = GetIdealTargetLoad(targetIndex);

            // Clamp fillRatio to [0,1] to prevent overfill bias
            // (e.g. load=4, ideal=2 → fillRatio=1.0 instead of 2.0)
            float fillRatio = ideal > 0 ? Mathf.Clamp01((float)load / ideal) : 0f;

            // Only include targets with positive fill
            if (fillRatio > 0f)
            {
                sumInverse += 1f / fillRatio;
                activeTargets++;
            }
        }

        // Classic harmonic mean: n / Σ(1/x_i)
        harmonicHoldFraction = activeTargets > 0 ? activeTargets / sumInverse : 0f;

        // Safety clamp (shouldn't be needed but good practice)
        harmonicHoldFraction = Mathf.Clamp01(harmonicHoldFraction);

        // Optional debug logging (uncomment during tuning)
        // if (debugMode && Time.frameCount % 50 == 0)
        // {
        //     Debug.Log($"[Swarm] Harmonic Hold Fraction = {harmonicHoldFraction:F3} " +
        //               $"(active targets: {activeTargets}/{allTargets.Count})");
        // }
    }


    private IEnumerator DelayedEpisodeEnd()
    {
        // Wait one physics step - agents will process OnActionReceived and get jackpot
        yield return new WaitForFixedUpdate();
        yield return new WaitForFixedUpdate();
        //yield return new WaitForEndOfFrame();

        

        // Now safe to end episode
        EndSwarmEpisode();
        //Debug.Log("<color=green>[SwarmManager] Episode ended due to swarm success!</color>");
        Debug.Log($"<color=green>[SwarmManager] Episode ended. Reason: {lastEpisodeEndReason}</color>");
        // Clear the flag (agents already pulled reward)

        isSwarmSuccessAchievedThisFrame = false;
        swarmStepCounter = 0;
        swarmholdCounter = 0;

        isResetting = false;
        episodeTerminated = false;
        resetAlreadyCalled = false;

        Debug.Log("<color=green>[SwarmManager] Reset complete. Swarm unfrozen.</color>");
    }
    // Helper method (add this somewhere in SwarmManager or base class)
    private void RewardAllAgents(float amount)
    {
        if (allUAVs == null) return;

        foreach (var uav in allUAVs)
        {
            var learner = uav.GetComponent<PIEAS_UAV_LEARNER>();
            if (learner != null && !learner.endedThisStep)
            {
                learner.StartScheduledBonus(amount, 20);  // spread over 20 steps
            }
        }
    }

    /// <summary>
    /// Enhanced reward distribution with time bonuses and contribution scaling
    /// </summary>
    /*private void AwardCollectiveSuccess(float finalSuccessRate)
    {
        if (collectiveSuccessAwarded) return;

        collectiveSuccessAwarded = true;
        //episodeTerminated = true;
        successAchievedTime = Time.time;

        float episodeDuration = Time.time - episodeStartTime;
        float timeBonus = CalculateTimeBonusMultiplier(episodeDuration);

        int totalAgents = allUAVs.Count;
        int successfulCount = successfulAgents.Count;


        // ✅ ADD: Track episode end info
        lastEpisodeEndReason = EpisodeEndReason.CollectiveSuccess;
        lastEpisodeEndTime = Time.time;
        lastEpisodeSteps = framesSinceStart;

        // ═══════════════════════════════════════════════════════════════
        // REWARD DISTRIBUTION
        // ═══════════════════════════════════════════════════════════════

        foreach (var agent in allUAVs)
        {
            if (agent == null) continue;

            var learner = agent.GetComponent<PIEAS_UAV_LEARNER>();
            if (learner == null) continue;

            float agentReward = 0f;

            // 1️⃣ Base collective reward (everyone gets this)
            float baseReward = collectiveSuccessReward * timeBonus;
            agentReward += baseReward;

            // 2️⃣ Success bonus (only for agents who reached targets)
            bool agentSucceeded = successfulAgents.Contains(agent);
            if (agentSucceeded)
            {
                agentReward += cooperationBonus;

                // 3️⃣ Contribution bonus (if progressive rewards enabled)
                if (enableProgressiveRewards)
                {
                    float contribution = CalculateAgentContribution(agent);
                    float contributionBonus = cooperationBonus * contribution;
                    agentReward += contributionBonus;

                    if (Academy.IsInitialized)
                    {
                        Academy.Instance.StatsRecorder.Add($"reward/contribution_{agent.name}", contribution);
                    }
                }
            }
            else
            {
                // Consolation for team players who didn't complete
                agentReward += collectiveSuccessReward * 0.3f;
            }

            // 4️⃣ Team efficiency bonus (based on overall success rate)
            float efficiencyBonus = finalSuccessRate * cooperationBonus;
            agentReward += efficiencyBonus;

            // 🎁 Award the reward WITHOUT ending episode - agents keep flying
            learner.AddReward(agentReward);

            // Log for tracking
           //Debug.Log($"<color=green>[{agent.name}] Received reward: {agentReward:F2}</color>");

            // 🎁 Award the reward and end episode
            //learner.EndEpisodeWithLog("swarm_collective_success", agentReward);
        }

        // ═══════════════════════════════════════════════════════════════
        // METRICS LOGGING
        // ═══════════════════════════════════════════════════════════════

        if (Academy.IsInitialized)
        {
            var stats = Academy.Instance.StatsRecorder;

            // Existing metrics
            stats.Add("swarm/collective_success_count", 1f);
            stats.Add("swarm/success_duration", episodeDuration);
            stats.Add("swarm/success_rate", finalSuccessRate);
            stats.Add("swarm/successful_agents", successfulCount);
            stats.Add("swarm/time_bonus_multiplier", timeBonus);
            stats.Add("env/success_episode", 1.0f);

            // ✅ ADD: New episode end metrics
            stats.Add("episode/end_reason", (float)lastEpisodeEndReason);
            stats.Add("episode/duration_seconds", episodeDuration);
            stats.Add("episode/total_steps", framesSinceStart);
            stats.Add("episode/success_rate", finalSuccessRate);
            stats.Add("episode/successful_agents", successfulCount);
            stats.Add("episode/failed_agents", totalAgents - successfulCount);
            stats.Add("episode/time_to_success", episodeDuration);
            stats.Add("episode/hold_counter_final", swarmholdCounter);
            stats.Add("episode/agents_per_second", successfulCount / episodeDuration);

            successLoggedThisEp = true;
        }

        // ✅ ADD: Console output (beautiful episode end summary)
        Debug.Log($"<color=green>╔═══════════════════════════════════════════════════════════╗</color>");
        Debug.Log($"<color=green>║           EPISODE END - COLLECTIVE SUCCESS                ║</color>");
        Debug.Log($"<color=green>╠═══════════════════════════════════════════════════════════╣</color>");
        Debug.Log($"<color=green>║  Reason:           Collective Success                     ║</color>");
        Debug.Log($"<color=green>║  Duration:         {episodeDuration:F2}s ({framesSinceStart} steps)                ║</color>");
        Debug.Log($"<color=green>║  Success Rate:     {finalSuccessRate:P0} ({successfulCount}/{totalAgents} agents)              ║</color>");
        Debug.Log($"<color=green>║  Hold Counter:     {swarmholdCounter}/{holdSteps} frames                            ║</color>");
        Debug.Log($"<color=green>║  Time Bonus:       {timeBonus:F2}x                                   ║</color>");
        Debug.Log($"<color=green>║  Time:             {System.DateTime.Now:HH:mm:ss}                           ║</color>");
        Debug.Log($"<color=green>╚═══════════════════════════════════════════════════════════╝</color>");

        // ✅ TRIGGER EVENT (before reset!)
        OnEpisodeEndEvent?.Invoke();

        Debug.Log($"<color=green>[SwarmManager] Episode end event triggered</color>");
        
              

        // Reset counters
        
        // ✅ SOFT RESET - Just clear counters, don't freeze agents
        successfulAgents.Clear();
        Debug.Log("<color=orange>[SwarmManager] Episode termination complete</color>");
        swarmholdCounter = 0;
        collectiveSuccessAwarded = false;
        episodeStartTime = Time.time;
        framesSinceStart = 0;

        // ✅✅✅ ADD THIS: Scatter agents for new episode ✅✅✅
        foreach (var uav in allUAVs)
        {
            if (uav != null)
            {
                uav.hasReachedTarget = false;  // Reset target flag
            }
        }

        //ScatterAgentsRandomly();
        Debug.Log("<color=cyan>[SwarmManager] Agents scattered for new episode</color>");
        // ✅✅✅ END ✅✅✅

    }*/


    /// Calculate time-based bonus multiplier (faster = higher reward)

    private float CalculateTimeBonusMultiplier(float duration)
    {
        if (!enableProgressiveRewards) return 1f;

        // Convert duration from seconds to approximate steps (assuming 50 FPS)
        float steps_time = duration * 50f;//this coverts time into steps

        // Linear bonus: 1.5x at 0 steps, 1.0x at maxBonusTime steps
        float normalizedTime = Mathf.Clamp01(steps_time / maxBonusTime);
        float bonus = Mathf.Lerp(earlySuccessMultiplier, 1f, normalizedTime);

        return bonus;
    }

    /// <summary>
    /// Calculate individual agent's contribution to collective success
    /// </summary>
    private float CalculateAgentContribution(PIEAS_UAV uav)
    {
        if (uav == null) return 0f;

        float contribution = 0f;

        // Factor 1: Agent reached target (40%)
        if (successfulAgents.Contains(uav))
            contribution += 0.4f;

        // Factor 2: Assignment stability (30%)
        if (lastAssignmentTime.ContainsKey(uav))
        {
            float timeOnTarget = Time.time - lastAssignmentTime[uav];
            float stabilityRatio = Mathf.Clamp01(timeOnTarget / 10f); // 10s = full stability
            contribution += 0.3f * stabilityRatio;
        }

        // Factor 3: Proximity to target at success (30%)
        if (uav.CurrentTarget != null && uav.UAV != null)
        {
            float distance = Vector3.Distance(uav.UAV.position, uav.CurrentTarget.position);
            float denominator = successNormRadius * PIEAS_UAV.EnvironmentRadius * 2f;
            float proximity = denominator > 0 ? Mathf.Clamp01(1f - distance / denominator) : 0f;
            contribution += 0.3f * proximity;
        }

        return Mathf.Clamp01(contribution);
    }

    // ============================================================================
    // NEW: Validation-only method (no reassignment)
    // ============================================================================

    private void ValidateVoronoiCompliance()
    {
        if (voronoiSystem == null) return;

        int mismatches = 0;
        foreach (var uav in allUAVs)
        {
            if (uav == null) continue;

            int voronoiTarget = voronoiSystem.GetVoronoiTargetForAgent(uav);
            int actualTarget = GetUAVTarget(uav);

            if (voronoiTarget != actualTarget && voronoiTarget >= 0)
            {
                mismatches++;
            }
        }

        if (mismatches > 0)
        {
            Debug.LogWarning($"[SwarmManager] {mismatches}/{allUAVs.Count} UAVs not following Voronoi assignments");
        }

        if (Academy.IsInitialized)
        {
            float compliance = 1f - (float)mismatches / Mathf.Max(1, allUAVs.Count);
            Academy.Instance.StatsRecorder.Add("voronoi/compliance_rate", compliance);
        }
    }


    // ========================================
    // COVERAGE MONITORING (NON-INTRUSIVE)
    // ========================================

    void MonitorCoverageStatus()
    {
        int emptyTargets = 0;
        List<int> emptyIndices = new List<int>();

        for (int i = 0; i < allTargets.Count; i++)
        {
            int count = GetUAVCountForTarget(i);

            if (count == 0)
            {
                emptyTargets++;
                emptyIndices.Add(i);

                if (!targetEmptySince.ContainsKey(i))
                {
                    targetEmptySince[i] = Time.time;
                }
            }
            else
            {
                if (targetEmptySince.ContainsKey(i))
                {
                    targetEmptySince.Remove(i);
                }
            }
        }

        // Log every 5 seconds
        if (Time.time % 5.0f < Time.fixedDeltaTime && emptyTargets > 0)
        {
            string emptyList = string.Join(", ", emptyIndices);
            //Debug.LogWarning($"[Coverage] {emptyTargets} empty targets: [{emptyList}]");
        }

        if (Academy.IsInitialized)
        {
            float coverageRatio = 1f - (float)emptyTargets / allTargets.Count;
            Academy.Instance.StatsRecorder.Add("env/target_coverage", coverageRatio);
            Academy.Instance.StatsRecorder.Add("env/empty_targets", emptyTargets);
        }
    }

    // ========================================
    // EMERGENCY INTERVENTION (LAST RESORT)
    // ========================================

    void HandleEmergencyCoverage()
    {
        List<int> criticalTargets = new List<int>();

        foreach (var kvp in targetEmptySince)
        {
            int targetIndex = kvp.Key;
            float emptySince = kvp.Value;
            float emptyDuration = Time.time - emptySince;

            if (emptyDuration > emergencyTimeThreshold)
            {
                criticalTargets.Add(targetIndex);
            }
        }

        if (criticalTargets.Count == 0) return;

        Debug.LogError($"[EMERGENCY] {criticalTargets.Count} targets empty for {emergencyTimeThreshold}s!");

        foreach (int targetIndex in criticalTargets)
        {
            PIEAS_UAV volunteer = FindEmergencyVolunteer(targetIndex);

            if (volunteer != null)
            {
                int oldTarget = GetUAVTarget(volunteer);
                bool assigned = ForceEmergencyAssignment(volunteer, targetIndex);

                if (assigned)
                {
                    if (!targetEmergencyAssignments.ContainsKey(targetIndex))
                        targetEmergencyAssignments[targetIndex] = 0;
                    targetEmergencyAssignments[targetIndex]++;

                    Debug.LogWarning($"  [FORCED] {volunteer.name}: Target {oldTarget} → {targetIndex}");

                    var learner = volunteer.GetComponent<PIEAS_UAV_LEARNER>();
                    if (learner != null)
                    {
                        //learner.AddReward(pioneerBonusMultiplier * 2.0f);
                        learner.StartEmergencyBonus(pioneerBonusMultiplier * 2.0f, 20);
                    }

                    targetEmptySince.Remove(targetIndex);
                }
            }
        }

        if (Academy.IsInitialized && criticalTargets.Count > 0)
        {
            Academy.Instance.StatsRecorder.Add("env/emergency_interventions", criticalTargets.Count);
        }
    }

    // ========================================
    // FIND EMERGENCY VOLUNTEER
    // ========================================

    PIEAS_UAV FindEmergencyVolunteer(int emptyTargetIndex)
    {
        Transform emptyTarget = allTargets[emptyTargetIndex];

        PIEAS_UAV bestCandidate = null;
        float bestScore = float.MinValue;

        foreach (var uav in allUAVs)
        {
            if (uav == null || uav.UAV == null) continue;

            int currentTargetIndex = GetUAVTarget(uav);
            if (currentTargetIndex < 0) continue;

            int currentTeamSize = GetUAVCountForTarget(currentTargetIndex);
            if (currentTeamSize <= 1) continue;

            // Guard: never reassign an agent that is more than 50% through their hold —
            // interrupting a near-complete hold destroys more value than the empty target costs.
            if (agentHoldCounters.TryGetValue(uav, out int agentHold) && agentHold > holdSteps * 0.5f)
                continue;

            float score = CalculateVolunteerScore(uav, currentTargetIndex, emptyTargetIndex);

            if (score > bestScore)
            {
                bestScore = score;
                bestCandidate = uav;
            }
        }

        return bestCandidate;
    }

    float CalculateVolunteerScore(PIEAS_UAV uav, int currentTarget, int emptyTarget)
    {
        float score = 0f;

        int teamSize = GetUAVCountForTarget(currentTarget);
        int avgTeamSize = allUAVs.Count / allTargets.Count;
        float oversizeRatio = (float)(teamSize - avgTeamSize) / Mathf.Max(1, avgTeamSize);
        score += Mathf.Max(0, oversizeRatio) * 50f;

        Transform emptyTargetTransform = allTargets[emptyTarget];
        float distance = Vector3.Distance(uav.UAV.position, emptyTargetTransform.position);
        float normalizedDistance = 1f - Mathf.Clamp01(distance / PIEAS_UAV.EnvironmentRadius);
        score += normalizedDistance * 30f;

        Transform currentTargetTransform = allTargets[currentTarget];
        float distToCurrent = Vector3.Distance(uav.UAV.position, currentTargetTransform.position);
        float normalizedDistCurrent = Mathf.Clamp01(distToCurrent / PIEAS_UAV.EnvironmentRadius);
        score += normalizedDistCurrent * 20f;

        return score;
    }

    // ========================================
    // FORCE EMERGENCY ASSIGNMENT
    // ========================================

    bool ForceEmergencyAssignment(PIEAS_UAV uav, int targetIndex)
    {
        if (uav == null || targetIndex < 0 || targetIndex >= allTargets.Count)
            return false;

        uavTargetMap[uav] = targetIndex;
        lastAssignmentTime[uav] = Time.time;

        Transform newTarget = allTargets[targetIndex];
        uav.SetCurrentTarget(newTarget);

        var learner = uav.GetComponent<PIEAS_UAV_LEARNER>();
        if (learner != null)
        {
            var method = typeof(PIEAS_UAV_LEARNER).GetMethod("ResetProgressTracking",
                System.Reflection.BindingFlags.NonPublic |
                System.Reflection.BindingFlags.Instance);
            method?.Invoke(learner, null);
        }

        return true;
    }


    // ===========================
    // TARGET QUERIES
    // ===========================






    public bool AreTargetsAvailable()
    {
        //return targets != null && targets.Count > 0 && targets.Any(t => t != null);
        return allTargets?.Any(t => t != null) ?? false;
    }


    public GPSData GetTargetGPSData(Transform target)
    {
        var staticTarget = target.GetComponent<StaticTargetWithGPS>();
        if (staticTarget != null) return staticTarget.GetTargetGPSData();

        var movingTarget = target.GetComponent<MovingTargetWithSensors>();
        if (movingTarget != null) return movingTarget.GetTargetGPSData();

        return GPSData.Invalid;
    }

    public float GetAverageProgressToTargets()
    {
        if (allUAVs == null || allUAVs.Count == 0) return 0f;

        // In partial observability, global progress is unknown
        if (enablePartialObservability)
        {
            // Return neutral estimate
            return 0.5f;
        }
        else
        {
            // FULL OBSERVABILITY - original behavior
            // Calculate actual average progress
            float totalProgress = 0f;
            int validUAVs = 0;

            foreach (var uav in allUAVs)
            {
                if (uav == null || uav.UAV == null) continue;

                var learner = uav.GetComponent<PIEAS_UAV_LEARNER>();
                if (learner == null || learner.CurrentTarget == null) continue;

                // Calculate progress (inverse of distance)
                float distance = Vector3.Distance(uav.UAV.position, learner.CurrentTarget.position);
                float normalizedDist = distance / PIEAS_UAV.EnvironmentRadius;
                float progress = 1f - Mathf.Clamp01(normalizedDist);

                totalProgress += progress;
                validUAVs++;
            }

            return validUAVs > 0 ? totalProgress / validUAVs : 0f;
        }
    }


    public float GetNearestTargetDistance(Vector3 pos)
    {
        if (allTargets == null || allTargets.Count == 0)
            return float.PositiveInfinity; // no targets available

        float best = float.PositiveInfinity;

        // allTargets is a List<Transform> in your setup
        for (int i = 0; i < allTargets.Count; i++)
        {
            var t = allTargets[i];
            if (t == null) continue;

            float d = Vector3.Distance(pos, t.position);
            if (d < best) best = d;
        }

        return best;
    }


    /// Update tracking for PPO autonomous assignment (no validation)
    /// Called AFTER agent has already switched

    public void UpdateUAVTargetTracking(PIEAS_UAV uav, int targetIndex)
    {
        if (uav == null || targetIndex < 0 || targetIndex >= allTargets.Count)
            return;

        // ═══════════════════════════════════════════════════════════════
        // Get old target for cleanup
        // ═══════════════════════════════════════════════════════════════
        int oldTarget = -1;
        if (uavTargetMap.ContainsKey(uav))
        {
            oldTarget = uavTargetMap[uav];
        }

        // Skip if no actual change
        if (oldTarget == targetIndex)
            return;

        // ═══════════════════════════════════════════════════════════════
        // Remove from old target assignment (if exists)
        // ═══════════════════════════════════════════════════════════════
        if (oldTarget >= 0 && targetAssignments.ContainsKey(oldTarget))
        {
            targetAssignments[oldTarget].Remove(uav);

            // Track if target becomes empty
            if (targetAssignments[oldTarget].Count == 0 && !targetEmptySince.ContainsKey(oldTarget))
            {
                targetEmptySince[oldTarget] = Time.time;
            }
        }

        // ═══════════════════════════════════════════════════════════════
        // Update tracking dictionaries
        // ═══════════════════════════════════════════════════════════════
        uavTargetMap[uav] = targetIndex;
        agentChosenTargets[uav] = targetIndex;
        lastAssignmentTime[uav] = Time.time;

        // ═══════════════════════════════════════════════════════════════
        // Add to new target assignment (incremental update)
        // ═══════════════════════════════════════════════════════════════
        if (!targetAssignments.ContainsKey(targetIndex))
        {
            targetAssignments[targetIndex] = new List<PIEAS_UAV>();
        }

        if (!targetAssignments[targetIndex].Contains(uav))
        {
            targetAssignments[targetIndex].Add(uav);
        }

        // Clear empty timestamp if this target was empty
        if (targetEmptySince.ContainsKey(targetIndex))
        {
            targetEmptySince.Remove(targetIndex);
        }

        // ═══════════════════════════════════════════════════════════════
        // Debug logging
        // ═══════════════════════════════════════════════════════════════
        if (debugMode)
        {
            int newCount = targetAssignments[targetIndex].Count;
            int oldCount = oldTarget >= 0 && targetAssignments.ContainsKey(oldTarget)
                          ? targetAssignments[oldTarget].Count
                          : 0;

            //Debug.Log($"[SwarmManager] {uav.name}: Target {oldTarget} → {targetIndex} " +
                     //$"(T{targetIndex} now has {newCount} agents, T{oldTarget} has {oldCount})");
        }
    }

    // Keep this method for full rebuilds (e.g., on episode reset)
    private void RebuildTargetAssignments()
    {
        targetAssignments.Clear();

        foreach (var kvp in agentChosenTargets)
        {
            int target = kvp.Value;
            if (!targetAssignments.ContainsKey(target))
                targetAssignments[target] = new List<PIEAS_UAV>();

            targetAssignments[target].Add(kvp.Key);
        }

        if (debugMode)
        {
            Debug.Log($"[SwarmManager] Rebuilt target assignments:");
            foreach (var kvp in targetAssignments)
            {
                Debug.Log($"  Target {kvp.Key}: {kvp.Value.Count} agents");
            }
        }
    }

    // Computes normalized density of nearby UAVs around a given agent within a specified radius.

    public float GetNearbyUAVDensity(PIEAS_UAV_LEARNER agent, float radius = 10f)
    {
        if (agent == null || agent.UAV == null) return 0f;

        // In partial observability, only count UAVs that agent can actually see
        if (enablePartialObservability)
        {
            // Use the radius parameter as sensor range
            int visibleCount = 0;
            foreach (var other in allUAVs)
            {
                if (other == null || other == agent || other.UAV == null) continue;

                float distance = Vector3.Distance(agent.UAV.position, other.UAV.position);
                if (distance <= radius)  // Only count if within sensor range
                {
                    visibleCount++;
                }
            }

            // Normalize by expected density at this radius
            float maxExpected = allUAVs.Count / 4f;  // Rough estimate
            return Mathf.Clamp01(visibleCount / maxExpected);
        }
        else
        {
            // FULL OBSERVABILITY - original behavior
            // Count all UAVs within radius regardless of visibility
            int count = 0;
            foreach (var other in allUAVs)
            {
                if (other == null || other == agent || other.UAV == null) continue;

                float distance = Vector3.Distance(agent.UAV.position, other.UAV.position);
                if (distance <= radius)
                {
                    count++;
                }
            }

            float maxExpected = allUAVs.Count / 4f;
            return Mathf.Clamp01(count / maxExpected);
        }
    }

    /*public float GetNearbyUAVDensity(PIEAS_UAV_LEARNER agent, float radius = 10f)   //for full observations
    {
        if (allUAVs == null || allUAVs.Count == 0 || agent == null)
            return 0f;

        int count = 0;
        Vector3 center = agent.transform.position;

        foreach (var other in allUAVs)
        {
            if (other == null || other == agent) continue;
            float dist = Vector3.Distance(center, other.transform.position);
            if (dist <= radius)
                count++;
        }

        // Normalize: ratio of nearby UAVs to possible total (excluding self)
        float normalized = (allUAVs.Count > 1) ? (float)count / (allUAVs.Count - 1) : 0f;
        return Mathf.Clamp01(normalized);
    }*/


    // Computes normalized entropy (0–1) of UAV coverage across all active targets.
    //Higher = more evenly distributed swarm.
    public float GetCoverageEntropy()
    {
        if (allTargets == null || allTargets.Count == 0) return 0f;

        // In partial observability, this is unknown unless within comm range
        // We'll return a degraded estimate
        if (enablePartialObservability)
        {
            // Return medium uncertainty - agent doesn't know global entropy
            return 0.5f;  // Neutral value indicating "unknown"
        }
        else
        {
            // FULL OBSERVABILITY - original behavior
            // Calculate actual coverage entropy
            float entropy = 0f;
            int totalUAVs = allUAVs.Count;

            if (totalUAVs == 0) return 0f;

            foreach (var target in allTargets)
            {
                if (target == null) continue;

                int assignedCount = GetUAVCountForTarget(target);
                if (assignedCount > 0)
                {
                    float probability = (float)assignedCount / totalUAVs;
                    entropy -= probability * Mathf.Log(probability, 2);
                }
            }

            // Normalize to 0-1 range
            float maxEntropy = Mathf.Log(allTargets.Count, 2);
            return maxEntropy > 0 ? entropy / maxEntropy : 0f;
        }
    }

    /*public float GetCoverageEntropy()  //for full observation
    {
        if (allTargets == null || allTargets.Count == 0 || allUAVs == null || allUAVs.Count == 0)
            return 0f;

        int targetCount = allTargets.Count;
        int[] counts = new int[targetCount];

        // Count UAVs per target
        foreach (var kvp in uavTargetMap)
        {
            int tIdx = kvp.Value;
            if (tIdx >= 0 && tIdx < targetCount)
                counts[tIdx]++;
        }

        // Compute normalized distribution (probabilities)
        float total = Mathf.Max(1, allUAVs.Count);
        float entropy = 0f;

        for (int i = 0; i < targetCount; i++)
        {
            float p = counts[i] / total;
            if (p > 0f)
                entropy -= p * Mathf.Log(p, targetCount);  // base = number of targets
        }

        // Normalize to [0,1]
        return Mathf.Clamp01(entropy);
    }*/

    public int GetTargetCapacity(int idx)
    {
        if (targetCapacities == null || idx < 0 || idx >= targetCapacities.Length)
            return 1;
        return targetCapacities[idx];
    }

    public VoronoiTargetAssignment GetVoronoiSystem()
    {
        return voronoiSystem;
    }

    /*private void ScatterUAVs(float minFrac = 0.30f, float maxFrac = 0.90f, float minY = 8f, float maxY = 30f)
    {
        float R = PIEAS_UAV.EnvironmentRadius;
        foreach (var u in allUAVs)
        {
            if (u == null || u.UAV == null) continue;
            float ang = UnityEngine.Random.Range(0f, 2f * Mathf.PI);
            float rad = UnityEngine.Random.Range(minFrac * R, maxFrac * R);
            float y = UnityEngine.Random.Range(minY, maxY);
            Vector3 pos = new Vector3(Mathf.Cos(ang) * rad, y, Mathf.Sin(ang) * rad);
            u.UAV.position = pos;
            u.UAV.rotation = Quaternion.Euler(0f, UnityEngine.Random.Range(0f, 360f), 0f);
            var rb = u.UAV.GetComponent<Rigidbody>();
            if (rb) { rb.linearVelocity = Vector3.zero; rb.angularVelocity = Vector3.zero; }
        }
        // Debug.Log($"[SwarmManager] UAVs scattered across environment radius {R:F1}");
    }*/



    PIEAS_UAV FindNearestUAV(Transform target)
    {
        if (target == null || allUAVs.Count == 0) return null;

        PIEAS_UAV nearest = null;
        float minDist = float.MaxValue;

        foreach (var uav in allUAVs)
        {
            if (uav == null || uav.UAV == null) continue;

            float dist = Vector3.Distance(uav.UAV.position, target.position);
            if (dist < minDist)
            {
                minDist = dist;
                nearest = uav;
            }
        }

        return nearest;
    }

    public int GetEmptyTargetCountSafe()
    {
        int emptyCount = 0;

        // Defensive null checks
        if (allTargets == null || allTargets.Count == 0)
            return 0;

        foreach (var t in allTargets)
        {
            if (t == null) continue;
            int assigned = GetUAVCountForTarget(t);
            if (assigned <= 0)
                emptyCount++;
        }

        return emptyCount;
    }

    public float GetVoronoiCompliance()
    {
        if (voronoiSystem == null) return 0f;

        int mismatches = 0;
        int totalValidAgents = 0;

        foreach (var uav in allUAVs)
        {
            if (uav == null) continue;

            // What Voronoi RECOMMENDS (based on current positions)
            int voronoiTarget = voronoiSystem.GetVoronoiTargetForAgent(uav);

            // What agent ACTUALLY chose (in CTDE mode, this is agent's decision)
            int actualTarget = -1;
            var learner = uav.GetComponent<PIEAS_UAV_LEARNER>();
            if (learner != null)
            {
                actualTarget = learner.GetCurrentTargetIndex();
            }
            else
            {
                actualTarget = GetAssignedTarget(uav);  // Fallback
            }

            // Skip invalid
            if (voronoiTarget < 0 || actualTarget < 0) continue;

            totalValidAgents++;

            if (voronoiTarget != actualTarget)
            {
                mismatches++;
            }
        }

        float compliance = totalValidAgents > 0 ? 1.0f - ((float)mismatches / totalValidAgents) : 0f;
        return compliance;
    }

    /*public float GetVoronoiCompliance()
    {
        if (voronoiSystem == null) return 0f;

        int mismatches = 0;
        int totalValidAgents = 0;

        foreach (var uav in allUAVs)
        {
            if (uav == null) continue;

            int voronoiTarget = voronoiSystem.GetVoronoiTargetForAgent(uav);
            int actualTarget = GetAssignedTarget(uav);

            totalValidAgents++;

            if (voronoiTarget != actualTarget && voronoiTarget >= 0)
            {
                mismatches++;
            }
        }

        // Return compliance rate (1.0 - mismatch rate)
        float compliance = totalValidAgents > 0 ? 1.0f - ((float)mismatches / totalValidAgents) : 0f;
        return compliance;
    }*/

    private int GetAssignedTarget(PIEAS_UAV uav)
    {
        if (uavTargetMap.ContainsKey(uav))
        {
            return uavTargetMap[uav];
        }
        return -1; // No assignment
    }

    private void InitializeExecutionMode()
    {
        executionModeManager = GetComponent<ExecutionModeManager>();

        if (executionModeManager == null)
        {
            Debug.LogWarning("[SwarmManager] ExecutionModeManager not found. Adding component...");
            executionModeManager = gameObject.AddComponent<ExecutionModeManager>();
        }

        // Subscribe to mode changes
        executionModeManager.OnModeChanged += OnExecutionModeChanged;
    }

    private void OnExecutionModeChanged(ExecutionModeManager.ExecutionMode newMode)
    {
        enableDecentralizedExecution = (newMode == ExecutionModeManager.ExecutionMode.CTDE);

        //Debug.Log($"[SwarmManager] Execution mode changed to {newMode}");

        if (newMode == ExecutionModeManager.ExecutionMode.CTCE)
        {
            // Switching back to CTCE - force Voronoi reassignment
            if (voronoiSystem != null)
            {
                voronoiSystem.VoronoiPartitioning();
                //Debug.Log("[SwarmManager] Forced Voronoi reassignment for CTCE mode");
            }
        }
        else
        {
            // Switching to CTDE - clear centralized assignments
            agentChosenTargets.Clear();
            Debug.Log("[SwarmManager] Cleared centralized assignments for CTDE mode");
        }
    }

    // Called by agents in CTDE mode to update their chosen target

    public void UpdateUAVTarget(PIEAS_UAV uav, int targetIndex)
    {
        if (!enableDecentralizedExecution)
        {
            Debug.LogWarning($"[SwarmManager] UpdateUAVTarget called in CTCE mode - ignoring");
            return;
        }

        if (uav == null || targetIndex < 0 || targetIndex >= allTargets.Count)
        {
            Debug.LogWarning($"[SwarmManager] Invalid UpdateUAVTarget call: uav={uav?.name}, targetIndex={targetIndex}");
            return;
        }

        // Update tracking
        int oldTarget = -1;
        if (agentChosenTargets.ContainsKey(uav))
        {
            oldTarget = agentChosenTargets[uav];
        }

        agentChosenTargets[uav] = targetIndex;
        lastDecentralizedUpdateTime[uav] = Time.time;

        // Update the main tracking dictionary
        uavTargetMap[uav] = targetIndex;
        lastAssignmentTime[uav] = Time.time;

        if (debugMode)
        {
            //Debug.Log($"[SwarmManager] [CTDE] {uav.name} changed target: {oldTarget} → {targetIndex}");
        }

        // Notify listeners
        if (oldTarget != targetIndex && OnTargetChanged != null)
        {
            Transform oldT = (oldTarget >= 0 && oldTarget < allTargets.Count) ? allTargets[oldTarget] : null;
            Transform newT = allTargets[targetIndex];
            OnTargetChanged.Invoke(uav, oldT, newT);
        }
    }


    // Get target assignment statistics for debugging/analysis

    public Dictionary<int, int> GetTargetAssignmentDistribution()
    {
        var distribution = new Dictionary<int, int>();

        for (int i = 0; i < allTargets.Count; i++)
        {
            distribution[i] = 0;
        }

        foreach (var kvp in uavTargetMap)
        {
            if (kvp.Value >= 0 && kvp.Value < allTargets.Count)
            {
                distribution[kvp.Value]++;
            }
        }

        return distribution;
    }




    // Get coordination efficiency metric
    // Compares current assignments to optimal Voronoi assignment

    /*public float GetCoordinationEfficiency()
    {
        if (!enableDecentralizedExecution || voronoiSystem == null)
            return 1f; // In CTCE mode, assume perfect coordination

        int matches = 0;
        int total = 0;

        foreach (var uav in allUAVs)
        {
            if (uav == null) continue;

            int voronoiTarget = voronoiSystem.GetVoronoiTargetForAgent(uav);
            int actualTarget = GetUAVTarget(uav);

            total++;
            if (voronoiTarget == actualTarget)
                matches++;
        }

        return total > 0 ? (float)matches / total : 0f;
    }*/

    private void UpdateExecutionMode()
    {
        if (enableDecentralizedExecution)
        {
            // CTDE Mode: Agents control their own assignments
            // Just monitor and provide metrics

            if (Time.time - lastVoronoiCheck > voronoiCheckInterval)
            {
                lastVoronoiCheck = Time.time;

                // Calculate efficiency metrics
                float loadBalance = GetLoadBalanceScore();
                float coordination = GetVoronoiCompliance();
                //Debug.Log($"[Debug] Coordination Efficiency = {coordination}");

                if (Unity.MLAgents.Academy.IsInitialized)
                {
                    var stats = Unity.MLAgents.Academy.Instance.StatsRecorder;
                    //stats.Add("ctde/load_balance_quality", loadBalance);
                    stats.Add("ctde/coordination_efficiency", coordination);
                    stats.Add("ctde/voronoi_override_rate",1f - coordination);

                    // Log distribution
                    /*var dist = GetTargetAssignmentDistribution();
                    for (int i = 0; i < allTargets.Count; i++)
                    {
                        stats.Add(
                            $"ctde/target_{i}_count", dist.ContainsKey(i) ? dist[i] : 0);
                    }*/
                }
            }
        }
        else
        {
            // CTCE Mode: Use existing Voronoi-based assignment
            // Your existing Update logic handles this
        }
    }
    public bool IsDecentralizedMode()
    {
        return enableDecentralizedExecution;
    }
    private void OnDrawGizmos()
    {
        if (!debugMode || !SwarmVisualDebug.ShowAssignments) return;

        for (int i = 0; i < allTargets.Count; i++)
        {
            if (allTargets[i] == null) continue;

            // Draw target sphere
            Gizmos.color = GetTargetColor(i);
            Gizmos.DrawWireSphere(allTargets[i].position, 5f);

            // Draw colored spheres at agent positions
            var uavs = GetUAVsForTarget(i);
            foreach (var uav in uavs)
            {
                if (uav != null && uav.UAV != null)
                {
                    Gizmos.color = GetTargetColor(i);
                    Gizmos.DrawSphere(uav.UAV.position, 0.5f);

                    // Optional: Draw a line to target for clarity
                    Gizmos.DrawLine(uav.UAV.position, allTargets[i].position);
                }
            }


#if UNITY_EDITOR
    try
    {
        if (allUAVs != null && allTargets != null && allUAVs.Count > 0 && allTargets.Count > 0)
        {
            // Collect UAV positions for helper
            List<Vector3> uavPositions = new List<Vector3>();
            foreach (var u in allUAVs)
                if (u != null && u.UAV != null)
                    uavPositions.Add(u.UAV.position);

            // Call the helper to draw full Voronoi visualization
            VoronoiHelper.DrawVoronoiVisualization(uavPositions, allTargets);
        }
    }
    catch (System.Exception ex)
    {
        Debug.LogWarning($"[Voronoi Gizmo] Error while drawing visualization: {ex.Message}");
    }
#endif
        }
    }

    public void OnEpisodeEnd()
    {
        if (!episodeTerminated) return;
        //Debug.LogError("🔥🔥🔥 OnEpisodeEnd() CALLED 🔥🔥🔥");
        // 1. Calculate metrics FIRST (before any clearing!)
        int totalAgents = allUAVs.Count;
        int finalSuccessful = agentsInSuccessState.Count;  // Capture NOW
        float finalSuccessRate = (float)finalSuccessful / Mathf.Max(1, totalAgents);
        int finalAtTarget = agentsCurrentlyAtTarget.Count;
        float episodeDuration = Time.time - episodeStartTime;

        Debug.Log($"[OnEpisodeEnd] Success: {finalSuccessful}/{totalAgents} ({finalSuccessRate:P0})");

        // ═══════════════════════════════════════════════════════════════
        // CALCULATE EPISODE METRICS
        // ═══════════════════════════════════════════════════════════════
        

        // Episode succeeds only if ALL agents reached targets
        //bool episodeSuccess = (successRate >= requiredFraction);
        bool episodeSuccess = collectiveSuccessAwarded;
        float actualSuccessRate = finalSuccessRate;
        Debug.Log($"[OnEpisodeEnd] episodeSuccess: {episodeSuccess}, " +
              $"successRate: {finalSuccessRate:P0}, " +
              $"holdCounter: {swarmholdCounter:F2}/{holdSteps}, " +
              $"collectiveSuccessAwarded: {collectiveSuccessAwarded}");

        // ═══════════════════════════════════════════════════════════════
        // TENSORBOARD METRICS
        // ═══════════════════════════════════════════════════════════════
        if (Academy.IsInitialized && Academy.Instance != null)
        {
            Debug.Log("[OnEpisodeEnd] Logging metrics to TensorBoard...");

            Academy.Instance.StatsRecorder.Add("episode/success", episodeSuccess ? 1f : 0f);
            Academy.Instance.StatsRecorder.Add("episode/success_rate", finalSuccessRate);
            Academy.Instance.StatsRecorder.Add("episode/successful_agents", finalSuccessful);
            Academy.Instance.StatsRecorder.Add("episode/total_agents", totalAgents);
            Academy.Instance.StatsRecorder.Add("episode/duration", episodeDuration);
            Academy.Instance.StatsRecorder.Add("episode/steps_taken", swarmStepCounter);

            float efficiency = episodeSuccess ? (swarmStepCounter / (float)swarmEpisodeLength) : 0f;
            Academy.Instance.StatsRecorder.Add("episode/efficiency", efficiency);

            bool earlySuccess = episodeSuccess && (swarmStepCounter < swarmEpisodeLength);
            Academy.Instance.StatsRecorder.Add("episode/early_success", earlySuccess ? 1f : 0f);


            //float loadBalance = GetLoadBalanceScore();
            //float loadBalance = episodeEndLoadBalance;   // value from the end of THIS episode
            //float coverage = GetCoveredTargetCount() / (float)GetTargetCount();
            //Academy.Instance.StatsRecorder.Add("episode/load_balance", loadBalance);
            //Academy.Instance.StatsRecorder.Add("episode/coverage", coverage);
            //Academy.Instance.StatsRecorder.Add("episode/collisions", totalCollisions);

            if (earlySuccess)
            {
                int stepsSaved = swarmEpisodeLength - swarmStepCounter;
                Debug.Log($"<color=lime>[Metrics] 🏆 EARLY SUCCESS! " +
                          $"Completed at {swarmStepCounter}/{swarmEpisodeLength} steps " +
                          $"(saved {stepsSaved} steps)</color>");
            }

            

            // Failure analysis
            if (!episodeSuccess)
            {
                int agentsMissing = totalAgents - finalSuccessful;
                string failureReason;

                if (finalSuccessful == 0)
                    failureReason = "no_agents_succeeded";
                else if (finalSuccessRate < 0.5f)
                    failureReason = "low_success_rate";
                else
                    failureReason = "timeout_partial_success";


                Academy.Instance.StatsRecorder.Add($"episode/failure_{failureReason}", 1f);
                Academy.Instance.StatsRecorder.Add("episode/agents_missing", agentsMissing);

                Debug.Log($"<color=yellow>║   ⚠️ Episode failed: {failureReason} " +
                          $"({finalSuccessful}/{totalAgents} agents)</color>");
            }
            
        }
        else
        {
            Debug.LogError("[OnEpisodeEnd] Academy NOT initialized - metrics not logged!");
        }

        // ═══════════════════════════════════════════════════════════════
        // DETAILED LOGGING (periodic or on failure)
        // ═══════════════════════════════════════════════════════════════
        episodeCounter++;
        bool shouldLogDetails = (episodeCounter % detailedLogInterval == 0) || !episodeSuccess;

        if (shouldLogDetails)
        {
            LogEpisodeDetails(episodeSuccess, finalSuccessRate, finalSuccessful,
                          totalAgents, episodeDuration);

        }
        

        // === Compute average reward from agents ===
        float totalReward = 0f;
        int agentCount = 0;

        foreach (var uav in allUAVs)
        {
            var learner = uav.GetComponent<PIEAS_UAV_LEARNER>();
            if (learner != null)
            {
                // Pull the cached value that survived the reset
                float val = learner.lastCompletedEpisodeReward;
                //Debug.Log($"[REWARD] {uav.name} sent: {val}");
                totalReward += val;
                agentCount++;
            }
        }

        float avgReward = agentCount > 0 ? totalReward / agentCount : 0f;
        Debug.Log($"Swarm avg reward = {avgReward}");

       
        // === Store authoritative episode stats ===
        LastEpisodeStats = new EpisodeStats
        {
            episodeSuccess = episodeSuccess,
            successRate = finalSuccessRate,
            successfulAgents = finalSuccessful,
            totalAgents = totalAgents,
            steps = swarmStepCounter,
            duration = episodeDuration,
            avgReward = avgReward
        };

        Debug.Log($"[SwarmManager] Stored EpisodeStats → " +
                  $"Success={episodeSuccess}, Rate={finalSuccessRate:P0}, " +
                  $"Steps={swarmStepCounter}, Reward={avgReward:F2}");


        // ============================================================
        // Survival-signal EMA for adaptive fatal-collision threshold.
        // episodeDuration computed above (line ~2175); runs before ResetEpisode.
        // ============================================================
        recentMeanEpisodeDuration = (episodesObserved == 0)
            ? episodeDuration
            : 0.98f * recentMeanEpisodeDuration + 0.02f * episodeDuration;

        episodesObserved++;

        if (Academy.IsInitialized)
        {
            Academy.Instance.StatsRecorder.Add("fatal/count_per_episode", fatalCollisionsThisEpisode);
            Academy.Instance.StatsRecorder.Add("curriculum/episode_duration_ema", recentMeanEpisodeDuration);
        }

        // Save successful agents for IslandMigration evaluation — BEFORE the event
        lastEpisodeSuccessfulAgents.Clear();
        foreach (var agent in agentsCompletedHoldEver)
            if (agent != null) lastEpisodeSuccessfulAgents.Add(agent);
        foreach (var agent in agentsInSuccessState)
            if (agent != null) lastEpisodeSuccessfulAgents.Add(agent);
        //Debug.Log($"[EvalSnapshot] saved {lastEpisodeSuccessfulAgents.Count} agents BEFORE migration event");

        // ✅ TRIGGER EVENT (before reset!)
        OnEpisodeEndEvent?.Invoke();
        //LastEpisodeStats.steps = swarmStepCounter;
        // ═══════════════════════════════════════════════════════════════
        // RESET FOR NEXT EPISODE
        // ═══════════════════════════════════════════════════════════════
        ResetEpisode();
        // ✅ Allow next episode
        //episodeTerminated = false;
        
        //swarmStepCounter = 0;
        //episodeStartTime = Time.time;
    }
    
    public class EpisodeStats
    {
        public bool episodeSuccess;
        public float successRate;
        public int successfulAgents;
        public int totalAgents;
        public int steps;
        public float duration;
        public float avgReward;

        // Optional: Add more fields as needed later
        // public float holdProgress;
        // public int coveredTargets;
    }

    private void LogTargetDistributionMetrics()
    {
        Dictionary<int, int> targetLoads = new Dictionary<int, int>();
        Dictionary<int, int> targetSuccesses = new Dictionary<int, int>();

        // Collect per-target statistics
        foreach (var uav in allUAVs)
        {
            var learner = uav.GetComponent<PIEAS_UAV_LEARNER>();
            if (learner == null) continue;

            int targetIdx = learner.GetCurrentTargetIndex();
            if (targetIdx < 0) continue; // Invalid target

            bool succeeded = agentsInSuccessState.Contains(uav);

            targetLoads[targetIdx] = targetLoads.GetValueOrDefault(targetIdx, 0) + 1;
            if (succeeded)
            {
                targetSuccesses[targetIdx] = targetSuccesses.GetValueOrDefault(targetIdx, 0) + 1;
            }
        }

        // Log per-target metrics
        for (int i = 0; i < allTargets.Count; i++)
        {
            int assigned = targetLoads.GetValueOrDefault(i, 0);
            int succeeded = targetSuccesses.GetValueOrDefault(i, 0);
            float successRate = assigned > 0 ? (float)succeeded / assigned : 0f;

            if (Academy.IsInitialized)
            {
                Academy.Instance.StatsRecorder.Add($"episode/target_{i}_assigned", assigned);
                Academy.Instance.StatsRecorder.Add($"episode/target_{i}_success_count", succeeded);
                Academy.Instance.StatsRecorder.Add($"episode/target_{i}_success_rate", successRate);
            }
        }

        // Calculate load balance quality
        if (allTargets.Count > 0)
        {
            float avgLoad = allUAVs.Count / (float)allTargets.Count;
            float totalDeviation = targetLoads.Values.Sum(load => Mathf.Abs(load - avgLoad));
            float maxDeviation = allUAVs.Count; // Worst case: all on one target
            float loadBalance = 1f - (totalDeviation / maxDeviation);

            if (Academy.IsInitialized)
            {
                //Academy.Instance.StatsRecorder.Add("episode/load_balance_quality", loadBalance);
                //Academy.Instance.StatsRecorder.Add("episode/avg_agents_per_target", avgLoad);
                Academy.Instance.StatsRecorder.Add("episode/load_deviation", totalDeviation);
            }
        }
    }


    // ============================================================================
    // STEP 5: Add detailed console logging
    // ============================================================================

    private void LogEpisodeDetails(bool episodeSuccess, float finalSuccessRate,
                                   int finalSuccessfulAgents, int totalAgents,
                                   float episodeDuration)
    {
        var executionMode = GetComponent<ExecutionModeManager>();
        string mode = executionMode != null ? executionMode.GetCurrentMode().ToString() : "Unknown";

        Debug.Log($"╔═══════════════════════════════════════════════════════════════╗");
        Debug.Log($"Episode {episodeCounter} Analysis");
        
        Debug.Log($"Episode Success: {(episodeSuccess ? "<color=green>✅ YES</color>" : "<color=red>❌ NO</color>")}");
        Debug.Log($"Mode: {mode}");
        Debug.Log($"Duration: {episodeDuration:F1}s");
        
        Debug.Log($"Success Metrics:");
        Debug.Log($"  • Final Success Rate: {finalSuccessRate:P0} ({finalSuccessfulAgents}/{totalAgents})");
        Debug.Log($"  • Required: {requiredFraction:P0}");
        Debug.Log($"  • Hold Progress: {swarmholdCounter}/{holdSteps} steps");
        Debug.Log($"╠═══════════════════════════════════════════════════════════════╣");

        // Target distribution
        LogTargetDistributionDetails();

        // Failure analysis
        if (!episodeSuccess)
        {
            Debug.Log($"╠═══════════════════════════════════════════════════════════════╣");
            Debug.Log($"<color=yellow>Failure Analysis:</color>");

            if (swarmholdCounter < holdSteps)
            {
                Debug.Log($" ⚠️ Hold time insufficient: {swarmholdCounter}/{holdSteps}");
                Debug.Log($"  → Agents not maintaining formation");
            }

            if (finalSuccessRate < requiredFraction)
            {
                int needed = Mathf.CeilToInt(totalAgents * requiredFraction);
                int missing = needed - finalSuccessfulAgents;
                Debug.Log($" ⚠️ Success rate too low: {finalSuccessRate:P0} < {requiredFraction:P0}");
                Debug.Log($" → Need {missing} more agent(s) to succeed");
            }
        }

        Debug.Log($"╚═══════════════════════════════════════════════════════════════╝");
    }


    // ============================================================================
    // STEP 6: Add target distribution console logging
    // ============================================================================

    private void LogTargetDistributionDetails()
    {
        Dictionary<int, int> targetLoads = new Dictionary<int, int>();
        Dictionary<int, int> targetSuccesses = new Dictionary<int, int>();

        foreach (var uav in allUAVs)
        {
            var learner = uav.GetComponent<PIEAS_UAV_LEARNER>();
            if (learner == null) continue;

            int targetIdx = learner.GetCurrentTargetIndex();
            if (targetIdx < 0) continue;

            //bool succeeded = successfulAgents.Contains(uav);
            bool succeeded = agentsInSuccessState.Contains(uav);

            targetLoads[targetIdx] = targetLoads.GetValueOrDefault(targetIdx, 0) + 1;
            if (succeeded)
            {
                targetSuccesses[targetIdx] = targetSuccesses.GetValueOrDefault(targetIdx, 0) + 1;
            }
        }

        Debug.Log($"║ Target Distribution:");

        float avgLoad = allUAVs.Count / (float)allTargets.Count;

        foreach (int i in targetLoads.Keys.OrderBy(k => k))
        {
            int assigned = targetLoads[i];
            int succeeded = targetSuccesses.GetValueOrDefault(i, 0);

            // Visual indicator
            string status = succeeded == assigned ? "✅" :
                           succeeded == 0 ? "❌" :
                           "⚠️";

            // Load balance indicator
            string loadStatus = "";
            if (assigned > avgLoad * 1.5f)
                loadStatus = " <color=red>[OVERLOADED]</color>";
            else if (assigned < avgLoad * 0.5f)
                loadStatus = " <color=orange>[UNDERLOADED]</color>";

            Debug.Log($"║   {status} Target {i}: {succeeded}/{assigned} agents{loadStatus}");
        }

        // Calculate and display load balance
        float totalDeviation = targetLoads.Values.Sum(load => Mathf.Abs(load - avgLoad));
        float loadBalance = 1f - (totalDeviation / allUAVs.Count);

        Color balanceColor = loadBalance > 0.8f ? Color.green :
                            loadBalance > 0.6f ? Color.yellow :
                            Color.red;

        string balanceColorTag = loadBalance > 0.8f ? "green" :
                                loadBalance > 0.6f ? "yellow" :
                                "red";

        Debug.Log($"║ Load Balance Quality: <color={balanceColorTag}>{loadBalance:P0}</color>");
    }

    public void RemoveDeadAgentTracking(PIEAS_UAV uav)
    {
        if (uav == null)
            return;

        // Remove from all tracking dictionaries
        if (uavTargetMap.ContainsKey(uav))
        {
            int targetIndex = uavTargetMap[uav];
            uavTargetMap.Remove(uav);

            // Remove from target assignments
            if (targetAssignments.ContainsKey(targetIndex))
            {
                targetAssignments[targetIndex].Remove(uav);
            }
        }

        agentChosenTargets.Remove(uav);
        lastAssignmentTime.Remove(uav);
        lastDecentralizedUpdateTime.Remove(uav);

        if (debugMode)
        {
            Debug.Log($"[SwarmManager] Removed dead agent tracking: {uav.name}");
        }
    }

    private void RebuildAllTargetAssignments()
    {
        targetAssignments.Clear();

        foreach (var uav in allUAVs)
        {
            if (uav == null) continue;

            var learner = uav.GetComponent<PIEAS_UAV_LEARNER>();
            if (learner == null) continue;

            int targetIdx = learner.GetCurrentTargetIndex();
            if (targetIdx < 0 || targetIdx >= allTargets.Count) continue;

            if (!targetAssignments.ContainsKey(targetIdx))
            {
                targetAssignments[targetIdx] = new List<PIEAS_UAV>();
            }

            targetAssignments[targetIdx].Add(uav);
        }

        Debug.Log($"[SwarmManager] Rebuilt assignments for {allUAVs.Count} UAVs:");
        foreach (var kvp in targetAssignments)
        {
            Debug.Log($"  Target {kvp.Key}: {kvp.Value.Count} agents");
        }
    }


    /// <summary>
    /// Get nearby UAVs that can share information with this agent
    /// </summary>
    private List<PIEAS_UAV> GetUAVsInCommRange(PIEAS_UAV_LEARNER agent)
    {
        if (agent == null || agent.UAV == null) return new List<PIEAS_UAV>();

        List<PIEAS_UAV> nearbyUAVs = new List<PIEAS_UAV>();

        foreach (var other in allUAVs)
        {
            if (other == null || other == agent || other.UAV == null) continue;

            float distance = Vector3.Distance(agent.UAV.position, other.UAV.position);
            if (distance <= globalInfoCommRange)
            {
                nearbyUAVs.Add(other);
            }
        }

        return nearbyUAVs;
    }

    /// <summary>
    /// Calculate coverage entropy based on locally visible targets
    /// </summary>
    public float GetLocalCoverageEntropy(PIEAS_UAV_LEARNER agent, float sensorRange)
    {
        if (agent == null || allTargets == null) return 0.5f;

        // Count how many targets are visible
        int visibleTargets = 0;
        foreach (var target in allTargets)
        {
            if (target == null) continue;
            float dist = Vector3.Distance(agent.UAV.position, target.position);
            if (dist <= sensorRange)
                visibleTargets++;
        }

        // Estimate entropy from visible targets only
        if (visibleTargets == 0) return 0.5f;  // Unknown

        float estimatedEntropy = visibleTargets / (float)allTargets.Count;
        return Mathf.Clamp01(estimatedEntropy);
    }

    public bool IsEpisodeTerminated()
    {
        return episodeTerminated;
    }

    public bool IsCollectiveSuccessAwarded()
    {
        return collectiveSuccessAwarded;
    }

    public bool IsAgentSuccessful(PIEAS_UAV agent)
    {
        if (agent == null) return false;
        return successfulAgents.Contains(agent);
    }

    public int GetSuccessfulAgentCount()
    {
        return successfulAgents.Count;
    }


    public EpisodeEndReason GetLastEpisodeEndReason()
    {
        return lastEpisodeEndReason;
    }

    public float GetLastEpisodeDuration()
    {
        return lastEpisodeEndTime - episodeStartTime;
    }

    public int GetLastEpisodeSteps()
    {
        return lastEpisodeSteps;
    }

    private void SpawnWithControlledDifficulty()
    {
        //Debug.Log("<color=cyan>[SwarmManager] Using Agent-Aware Spawning</color>");

        // ═══════════════════════════════════════════════════════════════
        // PHASE 1: Scatter agents randomly (they don't need target awareness yet)
        // ═══════════════════════════════════════════════════════════════
        ScatterAgentsOnly();

        // ═══════════════════════════════════════════════════════════════
        // PHASE 2: Calculate swarm centroid (average agent position)
        // ═══════════════════════════════════════════════════════════════
        Vector3 swarmCentroid = CalculateSwarmCentroid();
        float swarmSpread = CalculateSwarmSpread(swarmCentroid);

        //Debug.Log($"[SwarmManager] Swarm centroid: {swarmCentroid}, spread: {swarmSpread:F1}m");

        // ═══════════════════════════════════════════════════════════════
        // PHASE 3: Place targets at controlled distances from centroid
        // ═══════════════════════════════════════════════════════════════
        RandomizeTargetPositionsAgentAware(swarmCentroid, swarmSpread);

        // ═══════════════════════════════════════════════════════════════
        // PHASE 4: Voronoi and assignment (existing logic)
        // ═══════════════════════════════════════════════════════════════
        var voronoi = GetComponent<VoronoiTargetAssignment>();
        if (voronoi != null && voronoi.enableVoronoi)
        {
            voronoi.VoronoiPartitioning();
        }

        AssignInitialTargets();

        // Log final distances for verification
        LogAgentTargetDistances();
    }


    private void ScatterAgentsOnly()
    {
        if (allUAVs == null || allUAVs.Count == 0) return;

        float environmentRadius = PIEAS_UAV.EnvironmentRadius;
        float minSeparation = 12f;
        float minSpawnHeight = 15f;
        float maxSpawnHeight = 35f;
        float spawnRadius = environmentRadius * 0.85f;

        Vector3 environmentCenter = Vector3.zero;

        // Build the obstacle mask ONCE (case-sensitive layer names!)
        int ObstacleMask = LayerMask.GetMask(spawnObstacleLayers);

        int agentCount = allUAVs.Count;
        List<Vector3> spawnedPositions = new List<Vector3>();

        // ---- polar grid ring allocation (unchanged) ----
        int numRings = Mathf.CeilToInt(Mathf.Sqrt(agentCount / Mathf.PI));
        numRings = Mathf.Max(numRings, 2);
        float ringWidth = spawnRadius / numRings;

        List<int> agentsPerRing = new List<int>();
        float totalArea = Mathf.PI * spawnRadius * spawnRadius;
        int assignedAgents = 0;
        for (int ring = 0; ring < numRings; ring++)
        {
            float innerR = ring * ringWidth;
            float outerR = (ring + 1) * ringWidth;
            float ringArea = Mathf.PI * (outerR * outerR - innerR * innerR);
            int ringAgents = Mathf.RoundToInt((ringArea / totalArea) * agentCount);
            ringAgents = Mathf.Max(ringAgents, assignedAgents < agentCount ? 1 : 0);
            ringAgents = Mathf.Min(ringAgents, agentCount - assignedAgents);
            agentsPerRing.Add(ringAgents);
            assignedAgents += ringAgents;
        }
        while (assignedAgents < agentCount) { agentsPerRing[numRings - 1]++; assignedAgents++; }

        // local helper: is this position clear of buildings AND other drones?
        bool IsFree(Vector3 pos)
        {
            if (Physics.CheckSphere(pos + environmentCenter, spawnObstacleClearance, ObstacleMask))
                return false;
            foreach (var p in spawnedPositions)
                if (Vector3.Distance(p, pos) < minSeparation) return false;
            return true;
        }

        int agentIndex = 0;
        for (int ring = 0; ring < numRings; ring++)
        {
            int agentsInThisRing = agentsPerRing[ring];
            if (agentsInThisRing == 0) continue;

            float innerRadius = ring * ringWidth;
            float outerRadius = (ring + 1) * ringWidth;
            float midRadius = (innerRadius + outerRadius) / 2f;
            float angleStep = (Mathf.PI * 2f) / agentsInThisRing;
            float angleOffset = UnityEngine.Random.Range(0f, angleStep);

            for (int i = 0; i < agentsInThisRing; i++)
            {
                if (agentIndex >= allUAVs.Count) break;
                var uav = allUAVs[agentIndex];
                if (uav == null) { agentIndex++; continue; }

                Vector3 position = Vector3.zero;
                bool foundValid = false;

                // ---- primary search: obstacle + separation checked ----
                for (int attempt = 0; attempt < 50; attempt++)
                {
                    float baseAngle = angleOffset + (i * angleStep);
                    float angle = baseAngle + UnityEngine.Random.Range(-angleStep * 0.3f, angleStep * 0.3f);

                    float t = UnityEngine.Random.Range(0f, 1f);
                    float radius = Mathf.Sqrt(Mathf.Lerp(innerRadius * innerRadius, outerRadius * outerRadius, t));
                    radius += UnityEngine.Random.Range(-ringWidth * 0.1f, ringWidth * 0.1f);
                    radius = Mathf.Clamp(radius, Mathf.Max(0.5f, innerRadius + 0.5f), outerRadius - 0.5f);

                    float x = Mathf.Cos(angle) * radius;
                    float z = Mathf.Sin(angle) * radius;
                    float y = UnityEngine.Random.Range(minSpawnHeight, maxSpawnHeight);
                    Vector3 candidate = new Vector3(x, y, z);

                    if (new Vector2(x, z).magnitude > spawnRadius) continue;   // radial bound
                    if (!IsFree(candidate)) continue;                          // obstacle + separation

                    position = candidate; foundValid = true; break;
                }

                // ---- FALLBACK: also obstacle-checked. Sweep the whole ring, rising height,
                //      then spiral outward, until a building-free spot is found. ----
                if (!foundValid)
                {
                    for (int f = 0; f < 72 && !foundValid; f++)              // 72 = 5° steps around the ring
                    {
                        float faAngle = (Mathf.PI * 2f) * (f / 72f);
                        for (float rMul = 1f; rMul <= 1.6f && !foundValid; rMul += 0.2f)
                        {
                            float rr = Mathf.Min(midRadius * rMul, spawnRadius);
                            Vector3 cand = new Vector3(
                                Mathf.Cos(faAngle) * rr,
                                UnityEngine.Random.Range(minSpawnHeight, maxSpawnHeight),
                                Mathf.Sin(faAngle) * rr);
                            // fallback may relax separation but NEVER obstacle clearance:
                            if (!Physics.CheckSphere(cand + environmentCenter, spawnObstacleClearance, ObstacleMask))
                            {
                                position = cand; foundValid = true;
                            }
                        }
                    }
                    if (!foundValid)
                    {
                        // last resort: environment center at max height (assumed open sky)
                        position = new Vector3(0f, maxSpawnHeight, 0f);
                        Debug.LogWarning($"[SwarmManager] Agent {uav.name}: no obstacle-free spawn found; " +
                                        $"using center/high fallback. Check clearance/layers.");
                    }
                    else
                    {
                        Debug.LogWarning($"[SwarmManager] Agent {uav.name} used Obstacle-safe ring fallback.");
                    }
                }

                uav.transform.position = position;
                uav.transform.rotation = Quaternion.Euler(0, UnityEngine.Random.Range(0f, 360f), 0);
                spawnedPositions.Add(position);

                Rigidbody rb = uav.GetComponent<Rigidbody>();
                if (rb != null) { rb.linearVelocity = Vector3.zero; rb.angularVelocity = Vector3.zero; }

                agentIndex++;
            }
        }

        ValidateSpawnSeparation(spawnedPositions, minSeparation);
        ValidateSpatialDistribution(spawnedPositions, spawnRadius, numRings);
        //Debug.Log($"<color=green>[SwarmManager] Scattered {agentCount} agents (Obstacle-checked spawn)</color>");
    }

    /*private void ScatterAgentsOnly()
    {
        if (allUAVs == null || allUAVs.Count == 0) return;

        // ✅ FIX 1: Use actual environment radius
        float environmentRadius = PIEAS_UAV.EnvironmentRadius;
        float minSeparation = 12f;//12
        float minSpawnHeight = 15f;
        float maxSpawnHeight = 35f;
        float spawnRadius = environmentRadius * 0.85f;  // 15% margin from edge
        
        int agentCount = allUAVs.Count;
        List<Vector3> spawnedPositions = new List<Vector3>();

        // ═══════════════════════════════════════════════════════════════
        // ✅ FIX 5: POLAR GRID with area-proportional distribution
        // ═══════════════════════════════════════════════════════════════

        int numRings = Mathf.CeilToInt(Mathf.Sqrt(agentCount / Mathf.PI));
        numRings = Mathf.Max(numRings, 2);
        float ringWidth = spawnRadius / numRings;

        // Calculate agents per ring (proportional to ring AREA)
        List<int> agentsPerRing = new List<int>();
        float totalArea = Mathf.PI * spawnRadius * spawnRadius;
        int assignedAgents = 0;

        for (int ring = 0; ring < numRings; ring++)
        {
            float innerRadius = ring * ringWidth;
            float outerRadius = (ring + 1) * ringWidth;
            float ringArea = Mathf.PI * (outerRadius * outerRadius - innerRadius * innerRadius);

            int ringAgents = Mathf.RoundToInt((ringArea / totalArea) * agentCount);
            ringAgents = Mathf.Max(ringAgents, assignedAgents < agentCount ? 1 : 0);
            ringAgents = Mathf.Min(ringAgents, agentCount - assignedAgents);

            agentsPerRing.Add(ringAgents);
            assignedAgents += ringAgents;
        }

        // Distribute remaining agents to outer rings
        while (assignedAgents < agentCount)
        {
            agentsPerRing[numRings - 1]++;
            assignedAgents++;
        }

        // ═══════════════════════════════════════════════════════════════
        // SPAWN AGENTS IN EACH RING
        // ═══════════════════════════════════════════════════════════════

        int agentIndex = 0;

        for (int ring = 0; ring < numRings; ring++)
        {
            int agentsInThisRing = agentsPerRing[ring];
            if (agentsInThisRing == 0) continue;

            float innerRadius = ring * ringWidth;
            float outerRadius = (ring + 1) * ringWidth;
            float midRadius = (innerRadius + outerRadius) / 2f;

            float angleStep = (Mathf.PI * 2f) / agentsInThisRing;
            float angleOffset = UnityEngine.Random.Range(0f, angleStep);

            for (int i = 0; i < agentsInThisRing; i++)
            {
                if (agentIndex >= allUAVs.Count) break;

                var uav = allUAVs[agentIndex];
                if (uav == null)
                {
                    agentIndex++;
                    continue;
                }

                Vector3 position = Vector3.zero;
                bool foundValid = false;
                int maxAttempts = 50;

                for (int attempt = 0; attempt < maxAttempts; attempt++)
                {
                    // ✅ FIX 2: POLAR COORDINATES (always inside circle)
                    float baseAngle = angleOffset + (i * angleStep);
                    float angleJitter = UnityEngine.Random.Range(-angleStep * 0.3f, angleStep * 0.3f);
                    float angle = baseAngle + angleJitter;

                    // ✅ FIX 6: Uniform area distribution (sqrt trick)
                    float t = UnityEngine.Random.Range(0f, 1f);
                    float radiusSq = Mathf.Lerp(innerRadius * innerRadius, outerRadius * outerRadius, t);
                    float radius = Mathf.Sqrt(radiusSq);

                    float radiusJitter = UnityEngine.Random.Range(-ringWidth * 0.1f, ringWidth * 0.1f);
                    radius = Mathf.Clamp(radius + radiusJitter,
                                        Mathf.Max(0.5f, innerRadius + 0.5f),
                                        outerRadius - 0.5f);

                    float x = Mathf.Cos(angle) * radius;
                    float z = Mathf.Sin(angle) * radius;
                    float y = UnityEngine.Random.Range(minSpawnHeight, maxSpawnHeight);

                    Vector3 candidate = new Vector3(x, y, z);

                    // ✅ FIX 3: SEPARATION CHECK
                    bool tooClose = false;
                    foreach (var existingPos in spawnedPositions)
                    {
                        if (Vector3.Distance(existingPos, candidate) < minSeparation)
                        {
                            tooClose = true;
                            break;
                        }
                    }
                    if (tooClose) continue;

                    // ✅ FIX 4: OBSTACLE CHECK
                    if (Physics.CheckSphere(candidate, 3f, LayerMask.GetMask("Obstacle", "Building")))
                    {
                        continue;
                    }

                    // ✅ FIX 2: RADIAL BOUNDARY CHECK (redundant safety)
                    if (new Vector2(x, z).magnitude > spawnRadius)
                    {
                        continue;
                    }

                    position = candidate;
                    foundValid = true;
                    break;
                }

                // FALLBACK: Use ring midpoint
                if (!foundValid)
                {
                    float fallbackAngle = angleOffset + (i * angleStep) + (agentIndex * 0.1f);
                    position = new Vector3(
                        Mathf.Cos(fallbackAngle) * midRadius,
                        UnityEngine.Random.Range(minSpawnHeight, maxSpawnHeight),
                        Mathf.Sin(fallbackAngle) * midRadius
                    );
                    Debug.LogWarning($"[SwarmManager] Agent {uav.name} using fallback in ring {ring}");
                }

                // Apply position
                uav.transform.position = position;
                uav.transform.rotation = Quaternion.Euler(0, UnityEngine.Random.Range(0f, 360f), 0);
                spawnedPositions.Add(position);

                // Reset physics
                Rigidbody rb = uav.GetComponent<Rigidbody>();
                if (rb != null)
                {
                    rb.linearVelocity = Vector3.zero;
                    rb.angularVelocity = Vector3.zero;
                }

                agentIndex++;
            }
        }

        // Validation
        ValidateSpawnSeparation(spawnedPositions, minSeparation);
        ValidateSpatialDistribution(spawnedPositions, spawnRadius, numRings);

        Debug.Log($"<color=green>[SwarmManager] Scattered {agentCount} agents: " +
                  $"polar grid, {numRings} rings, {minSeparation}m separation</color>");
    }*/
    /// <summary>
    /// Scatter agents without target distance checking (targets don't exist yet)
    /// </summary>
    /*private void ScatterAgentsOnly()
    {
        if (allUAVs == null || allUAVs.Count == 0) return;

        float environmentRadius = PIEAS_UAV.EnvironmentRadius;
        float envWidth = environmentRadius * 2f;
        float envLength = environmentRadius * 2f;

        // ═══════════════════════════════════════════════════════════════
        // FIXED: Better spread settings
        // ═══════════════════════════════════════════════════════════════
        float minSeparation = 12f;        // Increased from 8f - agents stay apart
        float minSpawnHeight = 15f;
        float maxSpawnHeight = 35f;
        float margin = environmentRadius * 0.1f;  // ✅ 10% margin scales with env size

        // Use FULL environment, not just center
        float spawnAreaWidth = envWidth - (margin * 2f);    // ~90m
        float spawnAreaLength = envLength - (margin * 2f);  // ~90m

        List<Vector3> spawnedPositions = new List<Vector3>();

        foreach (var uav in allUAVs)
        {
            if (uav == null) continue;

            Vector3 validPosition = Vector3.zero;
            bool foundValid = false;
            int maxAttempts = 100;

            for (int attempt = 0; attempt < maxAttempts; attempt++)
            {
                // ═══════════════════════════════════════════════════════════════
                // FIXED: Spawn across FULL environment, not just center
                // ═══════════════════════════════════════════════════════════════
                float x = UnityEngine.Random.Range(-spawnAreaWidth / 2f, spawnAreaWidth / 2f);
                float z = UnityEngine.Random.Range(-spawnAreaLength / 2f, spawnAreaLength / 2f);
                float y = UnityEngine.Random.Range(minSpawnHeight, maxSpawnHeight);

                Vector3 candidate = new Vector3(x, y, z);

                // Check separation from other agents
                bool tooClose = false;
                foreach (var pos in spawnedPositions)
                {
                    if (Vector3.Distance(pos, candidate) < minSeparation)
                    {
                        tooClose = true;
                        break;
                    }
                }
                if (tooClose) continue;

                validPosition = candidate;
                foundValid = true;
                break;
            }

            // Fallback: grid placement with good spacing
            if (!foundValid)
            {
                int agentCount = allUAVs.Count;
                int cols = Mathf.CeilToInt(Mathf.Sqrt(agentCount));
                int rows = Mathf.CeilToInt(agentCount / (float)cols);

                int index = spawnedPositions.Count;
                int row = index / cols;
                int col = index % cols;

                // Spread across full environment
                float cellWidth = spawnAreaWidth / cols;
                float cellLength = spawnAreaLength / rows;

                float x = -spawnAreaWidth / 2f + cellWidth * (col + 0.5f);
                float z = -spawnAreaLength / 2f + cellLength * (row + 0.5f);
                float y = UnityEngine.Random.Range(minSpawnHeight, maxSpawnHeight);

                validPosition = new Vector3(x, y, z);

                Debug.LogWarning($"[SwarmManager] Agent {uav.name} using grid fallback position");
            }

            // Apply position
            uav.transform.position = validPosition;
            uav.transform.rotation = Quaternion.Euler(0, UnityEngine.Random.Range(0f, 360f), 0);
            spawnedPositions.Add(validPosition);

            // Reset physics
            Rigidbody rb = uav.GetComponent<Rigidbody>();
            if (rb != null)
            {
                rb.linearVelocity = Vector3.zero;
                rb.angularVelocity = Vector3.zero;
            }
        }

        //Debug.Log($"[SwarmManager] Scattered {spawnedPositions.Count} agents with min separation {minSeparation}m");
    }*/

    /// <summary>
    /// Calculate the center point of all agents
    /// </summary>
    private Vector3 CalculateSwarmCentroid()
    {
        if (allUAVs == null || allUAVs.Count == 0) return Vector3.zero;

        Vector3 sum = Vector3.zero;
        int count = 0;

        foreach (var uav in allUAVs)
        {
            if (uav != null && uav.transform != null)
            {
                sum += uav.transform.position;
                count++;
            }
        }

        return count > 0 ? sum / count : Vector3.zero;
    }

    /// <summary>
    /// Calculate how spread out the swarm is (average distance from centroid)
    /// </summary>
    private float CalculateSwarmSpread(Vector3 centroid)
    {
        if (allUAVs == null || allUAVs.Count == 0) return 0f;

        float totalDist = 0f;
        int count = 0;

        foreach (var uav in allUAVs)
        {
            if (uav != null && uav.transform != null)
            {
                totalDist += Vector3.Distance(uav.transform.position, centroid);
                count++;
            }
        }

        return count > 0 ? totalDist / count : 0f;
    }
    private void ScatterAgentsRandomly()
    {
        if (allUAVs == null || allUAVs.Count == 0)
        {
            Debug.LogWarning("[SwarmManager] Cannot scatter agents - allUAVs is null or empty");
            return;
        }

        // ✅ FIX: Use actual environment radius from PIEAS_UAV, not hardcoded 50f
        float environmentRadius = PIEAS_UAV.EnvironmentRadius;  // Should use configured value
        float envWidth = environmentRadius * 2f;  // Rectangle width
        float envLength = environmentRadius * 2f; // Rectangle length

        float minSeparation = 8f;     // Minimum distance between agents
        float minTargetDistance = 8f; // Minimum distance from targets
        float minSpawnHeight = 15f;
        float maxSpawnHeight = 35f;
        float margin = 2f;            // Keep agents slightly inside environment edges

        List<Vector3> spawnedPositions = new List<Vector3>();
        int successfulScatters = 0;
        int failedScatters = 0;

        foreach (var uav in allUAVs)
        {
            if (uav == null) continue;

            Vector3 validPosition = Vector3.zero;
            bool foundValidPosition = false;
            int maxAttempts = 100;

            for (int attempt = 0; attempt < maxAttempts; attempt++)
            {
                // Random rectangular spawn
                float x = UnityEngine.Random.Range(-envWidth / 2 + margin, envWidth / 2 - margin);
                float z = UnityEngine.Random.Range(-envLength / 2 + margin, envLength / 2 - margin);
                float y = UnityEngine.Random.Range(minSpawnHeight, maxSpawnHeight);

                Vector3 candidate = new Vector3(x, y, z);

                // Check separation from other agents
                bool tooCloseToAgent = spawnedPositions.Any(pos => Vector3.Distance(pos, candidate) < minSeparation);
                if (tooCloseToAgent) continue;

                // Check distance from all targets
                bool tooCloseToTarget = false;
                if (allTargets != null)
                {
                    foreach (var target in allTargets)
                    {
                        if (target == null) continue;
                        if (Vector3.Distance(candidate, target.position) < minTargetDistance)
                        {
                            tooCloseToTarget = true;
                            break;
                        }
                    }
                }
                if (tooCloseToTarget) continue;

                // Valid position found
                validPosition = candidate;
                foundValidPosition = true;
                break;
            }

            // Fallback deterministic grid placement
            if (!foundValidPosition)
            {
                failedScatters++;
                int rows = Mathf.CeilToInt(Mathf.Sqrt(allUAVs.Count));
                int cols = Mathf.CeilToInt(allUAVs.Count / (float)rows);

                int index = spawnedPositions.Count;
                int row = index / cols;
                int col = index % cols;

                float dx = (envWidth - 2 * margin) / (cols + 1);
                float dz = (envLength - 2 * margin) / (rows + 1);

                float x = -envWidth / 2 + dx * (col + 1);
                float z = -envLength / 2 + dz * (row + 1);
                float y = minSpawnHeight + (maxSpawnHeight - minSpawnHeight) * 0.5f;

                validPosition = new Vector3(x, y, z);

                if (failedScatters == 1)
                    Debug.LogWarning($"[SwarmManager] Could not find random position for {uav.name}, using fallback");
            }
            else
            {
                successfulScatters++;
            }

            // Apply position and random rotation
            uav.transform.position = validPosition;
            uav.transform.rotation = Quaternion.Euler(0, UnityEngine.Random.Range(0f, 360f), 0);
            spawnedPositions.Add(validPosition);

            // Reset physics
            Rigidbody rb = uav.GetComponent<Rigidbody>();
            if (rb != null)
            {
                rb.linearVelocity = Vector3.zero;
                rb.angularVelocity = Vector3.zero;
                rb.WakeUp();
            }
        }

        // Clear previous assignments
        uavTargetMap.Clear();
        foreach (var list in targetAssignments.Values)
            list.Clear();

        // Voronoi partitioning
        var voronoi = GetComponent<VoronoiTargetAssignment>();
        if (voronoi != null && voronoi.enableVoronoi)
        {
            voronoi.VoronoiPartitioning();
            Debug.Log("[SwarmManager] ✅ Voronoi triggered after scatter");
        }

        // Assign targets
        AssignInitialTargets();

        // Verify assignments
        int assigned = allUAVs.Count(u => u != null && u.CurrentTarget != null);
        //Debug.Log($"[SwarmManager] ✅ After scatter: {assigned}/{allUAVs.Count} agents have targets");

        if (assigned == 0)
        {
            Debug.LogError("[SwarmManager] ❌ NO AGENTS HAVE TARGETS! Forcing assignment...");
            for (int i = 0; i < allUAVs.Count; i++)
            {
                if (allUAVs[i] != null && allTargets.Count > 0)
                {
                    int targetIdx = i % allTargets.Count;
                    AssignUAVToTarget(allUAVs[i], targetIdx);
                }
            }
        }

        //Debug.Log($"[SwarmManager] Scatter complete. Successful: {successfulScatters}, Fallbacks: {failedScatters}");
    }


    public void UpdateDynamicTargetCapacities()
    {
        if (allTargets == null || allUAVs == null) return;

        int totalAgents = allUAVs.Count;
        int totalTargets = allTargets.Count;

        // Base capacity: Equal distribution
        int baseCapacity = Mathf.CeilToInt((float)totalAgents / totalTargets);

        // Initialize if needed
        if (targetCapacities == null || targetCapacities.Length != totalTargets)
        {
            targetCapacities = new int[totalTargets];
        }

        // Set dynamic capacities based on current needs
        for (int i = 0; i < totalTargets; i++)
        {
            // Option 1: Strict equal capacity
            targetCapacities[i] = baseCapacity;  // All targets get same capacity

            // Option 2: Allow +1 flexibility for leftover agents
            // int remainder = totalAgents % totalTargets;
            // targetCapacities[i] = baseCapacity + (i < remainder ? 1 : 0);
        }

        
    }

    // ═══════════════════════════════════════════════════════════
    // RADIUS ACCESSORS - For UAV Learner agents
    // ═══════════════════════════════════════════════════════════

    
    /// Returns the tight radius for individual UAV success detection (3m default)
    /// Used for: Mission completion, hold counter, success rewards
    
    public float GetAgentSuccessRadius()
    {
        return agentSuccessRadius;  // STATIC 6m — decoupled from hold_tolerance so success/coverage radius matches the no-curriculum baseline
        //return holdToleranceRadius;  // curriculum-controlled; defaults to 6f when curriculum absent
    }

    /// Returns the larger radius for Voronoi partitioning (12m default)
    /// Used for: Target assignment, coverage zones, load balancing
   
    public float GetVoronoiCoverageRadius()
    {
        return voronoiCoverageRadius;
    }

    /// <summary>
    /// Legacy accessor - returns success radius for backward compatibility
    /// </summary>
    public float GetTargetRadius()
    {
        return agentSuccessRadius;  // Return the success radius
    }
    public void EndSwarmEpisode()
    {
        if (episodeTerminated) return;
        episodeTerminated = true;

        Debug.Log($"[SwarmManager] 🛑 Swarm episode ending. Reason: {lastEpisodeEndReason}, Step: {swarmStepCounter}");
        LogTrainingMetrics();   // training metrics v2 (before agents reset and get re-assigned)

        if (Academy.IsInitialized)
        {
            Academy.Instance.StatsRecorder.Add("episode_end/reason_code", (float)lastEpisodeEndReason);
            Academy.Instance.StatsRecorder.Add("episode_end/is_success",   lastEpisodeEndReason == EpisodeEndReason.CollectiveSuccess ? 1f : 0f);
            Academy.Instance.StatsRecorder.Add("episode_end/is_timeout",   lastEpisodeEndReason == EpisodeEndReason.Timeout         ? 1f : 0f);
            Academy.Instance.StatsRecorder.Add("episode_end/is_fatal",     lastEpisodeEndReason == EpisodeEndReason.FatalCollision  ? 1f : 0f);
            Academy.Instance.StatsRecorder.Add("episode_end/is_allfailed", lastEpisodeEndReason == EpisodeEndReason.AllAgentsFailed ? 1f : 0f);
        
            Academy.Instance.StatsRecorder.Add("swarm/total_completed_peak", agentsCompletedHoldEver.Count);

            var st = Academy.Instance.StatsRecorder;
            st.Add("episode/collisions_obstacle",    epObstacleHits);
            st.Add("episode/collisions_target_ram",  epTargetRams);
            st.Add("episode/collisions_uav",         epUavTransit + epUavHolding);
            st.Add("episode/collisions_uav_transit", epUavTransit);
            st.Add("episode/collisions_uav_holding", epUavHolding);
            st.Add("episode/fatal_obstacle", epFatalObstacle);
            st.Add("episode/fatal_ram",      epFatalRam);
            st.Add("episode/arrivals", epArrivals);
            st.Add("episode/rams_per_arrival", epArrivals > 0 ? (float)epFatalRam / epArrivals : 0f);
            st.Add("episode/drones_lost", crashedUAVs.Count);
            st.Add("episode/collective_success_reached", collectiveSuccessAwarded ? 1f : 0f);

            if (episodeMinSeparation < float.MaxValue)
                Academy.Instance.StatsRecorder.Add("episode/min_separation", episodeMinSeparation); 
            // ---- per-policy completion, once per episode ----
            for (int p = 1; p <= 2; p++)
            {
                int done = 0, members = 0;
                foreach (var u in allUAVs)
                {
                    if (u == null || GetPolicyIndex(u) != p) continue;
                    members++;
                    if (agentsCompletedHoldEver.Contains(u)) done++;
                }
                if (members > 0)
                    Academy.Instance.StatsRecorder.Add($"policy{p}/episode_completion_rate", (float)done / members);
            }

            // ── End-of-episode snapshot (before agents reset and get re-assigned) ──
            int nT = allTargets.Count;
            int[] assignedPer = new int[nT], holdingPer = new int[nT];
            foreach (var u in allUAVs)
            {
                if (u == null) continue;
                int t = GetUAVTarget(u);
                if (t < 0 || t >= nT) continue;
                assignedPer[t]++;
                if (agentsInSuccessState.Contains(u)) holdingPer[t]++;
            }
            int coveredT = 0, minAssigned = int.MaxValue, minHolding = int.MaxValue;
            for (int i = 0; i < nT; i++)
            {
                if (holdingPer[i] > 0) coveredT++;
                minAssigned = Mathf.Min(minAssigned, assignedPer[i]);
                minHolding  = Mathf.Min(minHolding,  holdingPer[i]);
            }
            var es = Academy.Instance.StatsRecorder;
            es.Add("episode/final_coverage",            nT > 0 ? (float)coveredT / nT : 0f);
            es.Add("episode/final_load_balance",        GetLoadBalanceScore());
            es.Add("episode/final_min_target_load",     nT > 0 ? minAssigned : 0);
            es.Add("episode/final_min_target_holding",  nT > 0 ? minHolding  : 0);
                
        }
        // Capture end-of-episode values BEFORE agents reset (their OnEpisodeBegin re-runs Voronoi)
        episodeEndLoadBalance = GetLoadBalanceScore();
        // Per-target distribution of THIS episode (before agents reset / re-assign)
        LogTargetDistributionMetrics();
        // Let ML-Agents handle the reset by ending all agents
        foreach (var uav in allUAVs)
        {
            var agent = uav.GetComponent<Unity.MLAgents.Agent>();
            if (agent != null)
            {
                agent.EndEpisode();
            }
        }
        
        OnEpisodeEnd();
        
    }


    /// <summary>
    /// Place targets at controlled distances from the swarm centroid AND all individual agents.
    /// Handles both circular and elongated swarm shapes.
    /// </summary>
    private void RandomizeTargetPositionsAgentAware(Vector3 swarmCentroid, float swarmSpread)
    {
        if (allTargets == null || allTargets.Count == 0) return;

        float environmentRadius = PIEAS_UAV.EnvironmentRadius;
        float minTargetSeparation = 15f;
        float minTargetHeight = 6f;//5,9
        float maxTargetHeight = 12f;
     
        // Environment center (important if map ever shifts)
        Vector3 environmentCenter = Vector3.zero;

        // ✅ FIX: Use 80% of environment for targets (was 75%) to allow more dense spawns
        float maxTargetRadius = environmentRadius * 0.80f;
        // Apply curriculum spawn radius factor (only during training)
        if (Academy.IsInitialized)
        {
            float curriculumScale = Academy.Instance.EnvironmentParameters
                .GetWithDefault("spawn_radius_factor", 1.0f);
            maxTargetRadius *= curriculumScale;
        }

        // Clamp swarm centroid inside safe region
        Vector2 centroid2D = new Vector2(swarmCentroid.x, swarmCentroid.z);
        if (centroid2D.magnitude > environmentRadius * 0.7f)
        {
            centroid2D = centroid2D.normalized * environmentRadius * 0.7f;
            swarmCentroid.x = centroid2D.x;
            swarmCentroid.z = centroid2D.y;
        }

        // Distance scaling based on swarm spread
        float effectiveMinDist = minTargetDistanceFromAgents + swarmSpread * 0.5f;
        float effectiveMaxDist = maxTargetDistanceFromAgents + swarmSpread * 0.5f;

        
        // Stability clamp
        float maxReachable = environmentRadius * 0.6f;
        effectiveMinDist = Mathf.Min(effectiveMinDist, maxReachable);
        effectiveMaxDist = Mathf.Min(effectiveMaxDist, maxTargetRadius);

        effectiveMinDist = Mathf.Min(effectiveMinDist, effectiveMaxDist - 5f);

        float hardMinFromAnyAgent = minTargetDistanceFromAgents * 0.6f;

        List<Vector3> targetPositions = new List<Vector3>();

        float angleStep = 360f / allTargets.Count;
        float startAngle = UnityEngine.Random.Range(0f, 360f);
        float jitterStrength = 0.3f;

        for (int i = 0; i < allTargets.Count; i++)
        {
            Transform target = allTargets[i];
            if (target == null) continue;

            Vector3 validPosition = Vector3.zero;
            bool foundValid = false;
            int maxAttempts = 50;

            float baseAngle = startAngle + i * angleStep;
            baseAngle += UnityEngine.Random.Range(-angleStep * jitterStrength, angleStep * jitterStrength);
            float angleVariance = angleStep * 0.4f;

            for (int attempt = 0; attempt < maxAttempts; attempt++)
            {
                // ✅ FIX: Use BOX/RECTANGULAR spawning, NOT polar coordinates!
                // Environment is box-shaped, so circular spawning pushes to corners
                
                // Calculate spawn box around swarm centroid
                float spawnBoxHalfSize = (effectiveMinDist + effectiveMaxDist) / 2f;
                float spawnVariance = (effectiveMaxDist - effectiveMinDist) / 2f;
                
                // Random offset from swarm center in BOX pattern
                float offsetX = UnityEngine.Random.Range(-spawnBoxHalfSize - spawnVariance, spawnBoxHalfSize + spawnVariance);
                float offsetZ = UnityEngine.Random.Range(-spawnBoxHalfSize - spawnVariance, spawnBoxHalfSize + spawnVariance);
                
                // Ensure minimum distance from swarm center
                float distFromCenter = Mathf.Sqrt(offsetX * offsetX + offsetZ * offsetZ);
                if (distFromCenter < effectiveMinDist && distFromCenter > 0.1f)
                {
                    float scale = effectiveMinDist / distFromCenter;
                    offsetX *= scale;
                    offsetZ *= scale;
                }
                
                float x = swarmCentroid.x + offsetX;
                float z = swarmCentroid.z + offsetZ;
                float y = UnityEngine.Random.Range(minTargetHeight, maxTargetHeight);

                Vector3 candidate = new Vector3(x, y, z);

                // ✅ FIX: BOX bounds check, not radial!
                // Ensure target is within rectangular environment bounds
                float boxHalfWidth = environmentRadius;  // For 100x100, this is 50
                float boxHalfDepth = environmentRadius;
                
                // Clamp to box boundaries
                if (Mathf.Abs(candidate.x) > boxHalfWidth * 0.9f)  // 90% of box width
                {
                    candidate.x = Mathf.Sign(candidate.x) * boxHalfWidth * 0.9f;
                }
                if (Mathf.Abs(candidate.z) > boxHalfDepth * 0.9f)  // 90% of box depth
                {
                    candidate.z = Mathf.Sign(candidate.z) * boxHalfDepth * 0.9f;
                }

                // ========= Separation from targets =========
                bool tooCloseToTarget = false;
                foreach (var pos in targetPositions)
                {
                    if (Vector3.Distance(pos, candidate) < minTargetSeparation)
                    {
                        tooCloseToTarget = true;
                        break;
                    }
                }
                if (tooCloseToTarget) continue;

                // ========= Distance from agents =========
                bool tooCloseToAgent = false;
                foreach (var uav in allUAVs)
                {
                    if (uav == null) continue;

                    float distToAgent = Vector3.Distance(candidate, uav.transform.position);
                    if (distToAgent < hardMinFromAnyAgent)
                    {
                        tooCloseToAgent = true;
                        break;
                    }
                }
                if (tooCloseToAgent) continue;
                // ========= Clearance from obstacles/buildings =========
                if (Physics.CheckSphere(candidate, 4f, ObstacleMaskAll))
                {
                    continue;
                }

                validPosition = candidate;
                foundValid = true;
                break;
            }

            // ✅ FIX: Fallback using BOX coordinates
            if (!foundValid)
            {
                // Simple box-based fallback: spread targets evenly
                float fallbackBoxSize = Mathf.Min(effectiveMaxDist * 0.8f, environmentRadius * 0.6f);
                float angleForSpread = (360f / allTargets.Count) * i;
                float angleRad = angleForSpread * Mathf.Deg2Rad;
                
                // Use small circular pattern just for even distribution, but clamp to box
                float x = swarmCentroid.x + Mathf.Cos(angleRad) * fallbackBoxSize;
                float z = swarmCentroid.z + Mathf.Sin(angleRad) * fallbackBoxSize;
                
                // Clamp to box  boundaries
                x = Mathf.Clamp(x, -environmentRadius * 0.7f, environmentRadius * 0.7f);
                z = Mathf.Clamp(z, -environmentRadius * 0.7f, environmentRadius * 0.7f);
                
                /*validPosition = new Vector3(
                    x,
                    (minTargetHeight + maxTargetHeight) / 2f,
                    z
                );*/

                Vector3 fallbackPos = new Vector3(
                    x,
                    (minTargetHeight + maxTargetHeight) / 2f,
                    z
                );

                // Fallback previously skipped obstacle clearance. If it overlaps a building,
                // rotate around the centroid in 30° steps to find a clear spot.
                if (Physics.CheckSphere(fallbackPos, 4f, ObstacleMaskAll))
                {
                    for (int nudge = 1; nudge <= 11; nudge++)
                    {
                        float nudgeAngle = (angleForSpread + nudge * 30f) * Mathf.Deg2Rad;
                        float nx = Mathf.Clamp(swarmCentroid.x + Mathf.Cos(nudgeAngle) * fallbackBoxSize,
                                               -environmentRadius * 0.7f, environmentRadius * 0.7f);
                        float nz = Mathf.Clamp(swarmCentroid.z + Mathf.Sin(nudgeAngle) * fallbackBoxSize,
                                               -environmentRadius * 0.7f, environmentRadius * 0.7f);
                        Vector3 nudged = new Vector3(nx, fallbackPos.y, nz);
                        if (!Physics.CheckSphere(nudged, 4f, ObstacleMaskAll))
                        {
                            fallbackPos = nudged;
                            break;
                        }
                    }
                }

                validPosition = fallbackPos;

                //Debug.LogWarning($"[SwarmManager] Used fallback position for {target.name}");
            }

            target.position = validPosition;
            targetPositions.Add(validPosition);

            TargetPositionRandomizer randomizer = target.GetComponent<TargetPositionRandomizer>();
            if (randomizer != null)
            {
                randomizer.ResetPositionAndVelocity(validPosition);
            }
        }

        Debug.Log($"[SwarmManager] Placed {targetPositions.Count} targets (max radius: {maxTargetRadius:F1}m)");
    }

    /// <summary>
    /// Log the actual distances for debugging and verification
    /// </summary>
    private void LogAgentTargetDistances()
    {
        if (allUAVs == null || allTargets == null) return;

        float minDist = float.MaxValue;
        float maxDist = 0f;
        float totalDist = 0f;
        int count = 0;

        foreach (var uav in allUAVs)
        {
            if (uav == null) continue;

            foreach (var target in allTargets)
            {
                if (target == null) continue;

                float dist = Vector3.Distance(uav.transform.position, target.position);
                minDist = Mathf.Min(minDist, dist);
                maxDist = Mathf.Max(maxDist, dist);
                totalDist += dist;
                count++;
            }
        }

        float avgDist = count > 0 ? totalDist / count : 0f;

        //Debug.Log($"<color=yellow>[SwarmManager] Agent-Target Distances: " +
                  //$"Min={minDist:F1}m, Max={maxDist:F1}m, Avg={avgDist:F1}m</color>");

        // Log to TensorBoard if available
        if (Unity.MLAgents.Academy.IsInitialized)
        {
            var stats = Unity.MLAgents.Academy.Instance.StatsRecorder;
            stats.Add("spawn/min_agent_target_dist", minDist);
            stats.Add("spawn/max_agent_target_dist", maxDist);
            stats.Add("spawn/avg_agent_target_dist", avgDist);
        }
    }





    private void RandomizeTargetPositions()   //not agent aware   -now using as fall back
    {
        if (allTargets == null || allTargets.Count == 0)
        {
            Debug.LogWarning("[SwarmManager] Cannot randomize targets - allTargets is null or empty");
            return;
        }

        // ═══════════════════════════════════════════════════════════════
        // CONFIGURATION
        // ═══════════════════════════════════════════════════════════════
        float environmentWidth = 100f;   // Full width of rectangular environment
        float environmentDepth = 100f;   // Full depth of rectangular environment
        float minTargetSeparation = 20f; // Minimum distance between targets
        float minTargetHeight = 6f;     // Minimum altitude
        float maxTargetHeight = 12f;     // Maximum altitude

        float halfWidth = environmentWidth / 2f;
        float halfDepth = environmentDepth / 2f;

        List<Vector3> targetPositions = new List<Vector3>();

        foreach (var target in allTargets)
        {
            if (target == null) continue;

            Vector3 validPosition = Vector3.zero;
            bool foundValid = false;
            int maxAttempts = 50;

            for (int attempt = 0; attempt < maxAttempts; attempt++)
            {
                // ✅ DRASTICALLY REDUCED: Spawn targets in CENTER 40% only (was 70%)
                // For 50m environment: only spawn within ±20m from center
                float spawnRadius = halfWidth * 0.4f;  // 40% = 20m radius for 50m env
                
                float x = UnityEngine.Random.Range(-spawnRadius, spawnRadius);
                float z = UnityEngine.Random.Range(-spawnRadius, spawnRadius);

                float y = UnityEngine.Random.Range(minTargetHeight, maxTargetHeight);
                Vector3 candidate = new Vector3(x, y, z);

                // Check minimum separation
                bool tooClose = false;
                foreach (Vector3 existing in targetPositions)
                {
                    if (Vector3.Distance(candidate, existing) < minTargetSeparation)
                    {
                        tooClose = true;
                        break;
                    }
                }

                if (!tooClose)
                {
                    validPosition = candidate;
                    foundValid = true;
                    break;
                }
            }

            // Fallback if random attempts fail
            if (!foundValid)
            {
                float fallbackX = Mathf.Lerp(-halfWidth, halfWidth, (float)targetPositions.Count / allTargets.Count);
                float fallbackZ = Mathf.Lerp(-halfDepth, halfDepth, (float)targetPositions.Count / allTargets.Count);
                float fallbackY = (minTargetHeight + maxTargetHeight) / 2f;
                validPosition = new Vector3(fallbackX, fallbackY, fallbackZ);
                //Debug.LogWarning($"[SwarmManager] Could not find random position for {target.name}, using fallback");
            }

            // Apply position
            target.position = validPosition;
            targetPositions.Add(validPosition);

            // Reset target movement if it has TargetPositionRandomizer
            TargetPositionRandomizer randomizer = target.GetComponent<TargetPositionRandomizer>();
            if (randomizer != null)
            {
                randomizer.ResetPositionAndVelocity(validPosition);
            }
        }

        // Optional: log separation
        if (targetPositions.Count > 1)
        {
            float minDist = float.MaxValue;
            float maxDist = 0f;

            for (int i = 0; i < targetPositions.Count; i++)
            {
                for (int j = i + 1; j < targetPositions.Count; j++)
                {
                    float dist = Vector3.Distance(targetPositions[i], targetPositions[j]);
                    minDist = Mathf.Min(minDist, dist);
                    maxDist = Mathf.Max(maxDist, dist);
                }
            }

            Debug.Log($"[SwarmManager] Target separation: min={minDist:F1}m, max={maxDist:F1}m");
        }
    }
      




    public bool WasAgentSuccessfulLastEpisode(PIEAS_UAV agent)
    {
        if (agent == null) return false;
        return lastEpisodeSuccessfulAgents.Contains(agent);
    }



    public void ClearAgentSuccess(PIEAS_UAV agent)
    {
        if (agent == null) return;

        lock (successLock)
        {
            if (successfulAgents.Remove(agent))
            {
                // Skip grace period if duration is 0 (instant cleanup)
                if (reassignGraceDuration <= 0f)
                {
                    // Immediate cleanup without coroutine
                    CleanupAgentAssignment(agent);

                    if (debugMode)
                    {
                        //Debug.Log($"<color=yellow>[SwarmManager] {agent.name} success cleared (instant, no grace period).</color>");
                    }
                }
                else
                {
                    // Use grace period
                    gracePeriodStartTime[agent] = Time.time;

                    if (debugMode)
                    {
                        //Debug.Log($"<color=orange>[SwarmManager] {agent.name} is in Grace Period ({reassignGraceDuration}s) to recover target.</color>");
                    }

                    StartCoroutine(CheckGraceExpiration(agent));
                }
            }
        }
    }

    // Add this helper method after ClearAgentSuccess
    private void CleanupAgentAssignment(PIEAS_UAV agent)
    {
        if (uavTargetMap.TryGetValue(agent, out int targetIndex))
        {
            if (targetAssignments.TryGetValue(targetIndex, out var assignedList))
            {
                assignedList.Remove(agent);
            }
            uavTargetMap.Remove(agent);
            lastAssignmentTime.Remove(agent);
        }
        gracePeriodStartTime.Remove(agent);
    }
    private IEnumerator VerifySwarmHold(float endTime)
    {
        while (Time.time < endTime)
        {
            lock (successLock)
            {
                if (successfulAgents.Count / (float)allUAVs.Count < requiredFraction)
                {
                    yield break; // Not sustained — abort reset
                }
            }
            yield return null;
        }

        // Sustained success — now trigger reset
        ResetEpisode();
        Debug.Log("<color=green>[SwarmManager] Sustained Swarm Success! Resetting episode.</color>");
    }
    private IEnumerator CheckGraceExpiration(PIEAS_UAV agent)
    {
        int startEpisode = episodeCounter;   // ✅ Captured
        float startTime = Time.time;          // ✅ Captured

        // Wait for the full grace duration
        yield return new WaitForSeconds(reassignGraceDuration);

        // ═══════════════════════════════════════════════════════════
        // ✅ ADD THESE CHECKS - Validate coroutine is still relevant
        // ═══════════════════════════════════════════════════════════

        // CHECK 1: Episode changed - this coroutine is stale
        if (episodeCounter != startEpisode)
        {
            yield break;
        }

        // CHECK 2: Agent no longer in grace dictionary (was cleared on reset)
        if (!gracePeriodStartTime.ContainsKey(agent))
        {
            yield break;
        }

        // CHECK 3: Start time mismatch (agent re-entered grace in new context)
        if (Mathf.Abs(gracePeriodStartTime[agent] - startTime) > 0.1f)
        {
            yield break;
        }

        // ═══════════════════════════════════════════════════════════
        // All checks passed - proceed with expiration (your existing code)
        // ═══════════════════════════════════════════════════════════

        lock (successLock)
        {
            // Only clean up if the agent did NOT return to success during grace period
            if (!successfulAgents.Contains(agent))
            {
                // Fully remove assignment
                if (uavTargetMap.TryGetValue(agent, out int targetIndex))
                {
                    if (targetAssignments.TryGetValue(targetIndex, out var assignedList))
                    {
                        assignedList.Remove(agent);
                    }
                    uavTargetMap.Remove(agent);
                    lastAssignmentTime.Remove(agent);
                }
                // Clean grace tracking
                gracePeriodStartTime.Remove(agent);
                /*if (debugMode)
                {
                    Debug.Log($"<color=red>[SwarmManager] Grace period EXPIRED for {agent.name} — assignment fully cleared.</color>");
                }*/
            }
            else
            {
                // Agent recovered — just clean the timer
                gracePeriodStartTime.Remove(agent);
            }
        }
    }
   

    public int GetCoveredTargetCount()
    {
        if (allTargets == null || allUAVs == null) return 0;

        int coveredCount = 0;

        for (int i = 0; i < allTargets.Count; i++)
        {
            Transform target = allTargets[i];
            if (target == null) continue;

            // Check each UAV until we find one covering this target
            foreach (var uav in allUAVs)
            {
                if (uav == null || uav.UAV == null) continue;

                if (Vector3.Distance(uav.UAV.position, target.position) <= agentSuccessRadius)
                {
                    coveredCount++;
                    break;  // Found one, no need to check more UAVs for this target
                }
            }
        }

        return coveredCount;
    }


    public float GetTargetCoverageRadius()
    {
        return targetCoverageRadius;
    }
    /// <summary>
    /// Current number of UAVs assigned to this target
    /// </summary>
    public int GetTargetLoad(int targetIndex)
    {
        if (targetAssignments.TryGetValue(targetIndex, out var assignedList))
        {
            return assignedList.Count;
        }
        return 0;
    }

    /// <summary>
    /// Ideal / target number of UAVs for this target (desired load)
    /// </summary>
    public int GetIdealTargetLoad(int targetIndex)
    {
        if (targetIndex < 0 || targetIndex >= allTargets.Count)
        {
            return 1;
        }

        // Prefer stored capacities if available
        if (targetCapacities != null && targetIndex < targetCapacities.Length)
        {
            return targetCapacities[targetIndex];
        }

        // Fallback: even distribution
        if (allUAVs != null && allUAVs.Count > 0 && allTargets.Count > 0)
        {
            return Mathf.Max(1, allUAVs.Count / allTargets.Count);
        }

        return 1;
    }
    public void UpdateAgentStatus(PIEAS_UAV agent, bool isAtTarget, int holdCounter, float distanceToCurrentTarget, float targetReachRadius)
    {
        if (agent == null || episodeTerminated || isResetting)
            return;

        // Ensure dictionaries exist
        if (!agentGraceTimers.ContainsKey(agent))
            agentGraceTimers[agent] = -1f;  // -1 means not in grace

        if (!agentContinuousSuccessTime.ContainsKey(agent))
            agentContinuousSuccessTime[agent] = 0f;

        bool hasCompletedHoldEver = agentsCompletedHoldEver.Contains(agent);
        bool isSuccessful = agentsInSuccessState.Contains(agent);

        // ═══════════════════════════════════════════════════════════════
        // CASE 1: Agent is at target
        // ═══════════════════════════════════════════════════════════════
        //Debug.Log($"{agent.name} - isAtTarget = {isAtTarget} | dist = {distanceToCurrentTarget:F2} / radius = {targetReachRadius:F2} | holdCounter = {holdCounter}");
        if (isAtTarget)
        {
            agentsCurrentlyAtTarget.Add(agent);

            // If was in grace → cancel grace
            if (agentGraceTimers[agent] >= 0f)
            {
                agentGraceTimers[agent] = -1f;  // exit grace
            }

            // Check first-time hold completion
            if (holdCounter >= holdSteps && !hasCompletedHoldEver)
            {
                agentsCompletedHoldEver.Add(agent);
                agentsInSuccessState.Add(agent);
                agentContinuousSuccessTime[agent] = 0f;
                hasCompletedHoldEver = true;
                //Debug.Log($"<color=lime>[SwarmManager] {agent.name} COMPLETED HOLD (first time).</color>");
                //Debug.Log($"[DEBUG] {agent.name} ADDED TO SUCCESS LISTS | holdCounter = {holdCounter} | agentsInSuccessState.Count = {agentsInSuccessState.Count}");

                if (Academy.IsInitialized)
                {
                    Academy.Instance.StatsRecorder.Add("agent/completed_hold", 1f);
                    Academy.Instance.StatsRecorder.Add("swarm/total_completed", agentsCompletedHoldEver.Count);
                    /*int pc = GetPolicyIndex(agent);
                    if (pc > 0)
                    {
                        int done = 0, members = 0;
                        foreach (var u in allUAVs)
                        {
                            if (u == null || GetPolicyIndex(u) != pc) continue;
                            members++;
                            if (agentsCompletedHoldEver.Contains(u)) done++;
                        }
                        Academy.Instance.StatsRecorder.Add($"swarm/Policy{pc}_completed_holds", done);
                        Academy.Instance.StatsRecorder.Add($"swarm/Policy{pc}_completion_rate",members > 0 ? (float)done / members : 0f);
                    }*/
                }
            }

            // If already completed before, ensure success state is active
            if (hasCompletedHoldEver)
            {
                agentsInSuccessState.Add(agent);
                agentContinuousSuccessTime[agent] += Time.fixedDeltaTime;
            }
        }
        // ═══════════════════════════════════════════════════════════════
        // CASE 2: Agent is NOT at target
        // ═══════════════════════════════════════════════════════════════
        else
        {
            agentsCurrentlyAtTarget.Remove(agent);
            //agentsInSuccessState.Remove(agent);

            // Decay hold counter (slowly, to allow short drifts)
            if (agentHoldCounters.TryGetValue(agent, out int currentHold))
            {
                // Only decay if clearly outside (hysteresis)
                if (distanceToCurrentTarget > targetReachRadius * 1.15f)
                {
                    agentHoldCounters[agent] = Mathf.Max(0, currentHold - 1);
                    //Optional debug
                    // Debug.Log($"{agent.name} OUTSIDE → holdCounter decayed to {agentHoldCounters[agent]}");
                }
            }
            
            // Only care if agent had success before
            if (hasCompletedHoldEver)
            {
                // Start grace if not already started
                //if (agentGraceTimers[agent] < 0f)
                if (!agentGraceTimers.TryGetValue(agent, out float timer) || timer < 0f)
                {
                    agentGraceTimers[agent] = 0f;
                    //Debug.Log($"<color=yellow>[SwarmManager] {agent.name} left target. Grace started.</color>");
                }
                else
                {
                    agentGraceTimers[agent] += Time.fixedDeltaTime;
                }

                // Check if grace expired
                if (agentGraceTimers[agent] >= successGracePeriod)
                {
                    if (agentsInSuccessState.Contains(agent))
                    {
                        agentsInSuccessState.Remove(agent);
                        agentContinuousSuccessTime[agent] = 0f;

                        //Debug.Log($"<color=red>[SwarmManager] {agent.name} LOST SUCCESS (grace expired).</color>");

                        if (Academy.IsInitialized)
                        {
                            Academy.Instance.StatsRecorder.Add("agent/lost_success", 1f);
                        }
                    }
                }
            }
        }
    }


    

    public bool IsAgentCurrentlySuccessful(PIEAS_UAV agent)
    {
        return agent != null && agentsInSuccessState.Contains(agent);
    }

    /// <summary>
    /// Has this agent ever completed the hold requirement this episode?
    /// </summary>
    public bool HasAgentCompletedHold(PIEAS_UAV agent)
    {
        return agent != null && agentsCompletedHoldEver.Contains(agent);
    }

    /// <summary>
    /// Is this agent currently at their target?
    /// </summary>
    public bool IsAgentAtTarget(PIEAS_UAV agent)
    {
        return agent != null && agentsCurrentlyAtTarget.Contains(agent);
    }

    /// <summary>
    /// Is this agent in grace period? (left target but not yet lost success)
    /// </summary>
    public bool IsAgentInGracePeriod(PIEAS_UAV agent)
    {
        return agent != null && agentGraceTimers.ContainsKey(agent) &&
               agentGraceTimers[agent] < successGracePeriod;
    }

    /// <summary>
    /// Get how long agent has been continuously successful
    /// </summary>
    public float GetAgentContinuousSuccessTime(PIEAS_UAV agent)
    {
        if (agent != null && agentContinuousSuccessTime.TryGetValue(agent, out float time))
            return time;
        return 0f;
    }

    /// <summary>
    /// Get real-time count of currently successful agents
    /// </summary>
    public int GetCurrentlySuccessfulCount()
    {
        return agentsInSuccessState.Count;
    }

    /// <summary>
    /// Get real-time success rate
    /// </summary>
    public float GetRealtimeSuccessRate()
    {
        if (allUAVs == null || allUAVs.Count == 0) return 0f;
        return (float)agentsInSuccessState.Count / allUAVs.Count;
    }

    /// <summary>
    /// Get count of agents currently at their targets
    /// </summary>
    public int GetAgentsAtTargetCount()
    {
        return agentsCurrentlyAtTarget.Count;
    }

    // Call this in your RemoveUAV method or OnDestroy
    private Color GetTargetColor(int targetIndex)
    {
        //Color[] colors = { Color.red, Color.blue, Color.green, Color.yellow, Color.cyan };
        //return colors[targetIndex % colors.Length];
        return SwarmVisualDebug.TargetColor(targetIndex);
    }
    
    private int GetFatalThreshold()
    {
        // Survival-stabilization, not competence-gating.
        // Stay lenient while episodes are short (in SECONDS of duration), then tighten.
        if (episodesObserved < 100)
            return 18;

        float t = Mathf.Clamp01(recentMeanEpisodeDuration / 3.0f);  // ~3 seconds
        return Mathf.RoundToInt(Mathf.Lerp(18f, 6f, t));
    }
    
    
    public void NotifyFatalCollision(PIEAS_UAV_LEARNER agent, float penalty)
    {
        if (episodeEndingScheduled || episodeTerminated || isResetting) return;

        if (swarmStepCounter < fatalGraceSteps) return;   // ignore spawn-settling contacts in the first 1 s

        fatalCollisionsThisEpisode++;
        episodeEndingScheduled = true;
        lastEpisodeEndReason = EpisodeEndReason.FatalCollision;
        StartCoroutine(DelayedEpisodeEnd());
    }
    /*public void NotifyFatalCollision(PIEAS_UAV_LEARNER agent, float penalty)
    {
        if (episodeEndingScheduled) return;

        episodeEndingScheduled = true;

        // ✅ FIX: Set correct end reason
        lastEpisodeEndReason = EpisodeEndReason.FatalCollision;

        // Optional: log which agent caused termination
        Debug.Log($"[Swarm] Fatal collision by agent {agent.name}");

        StartCoroutine(DelayedEpisodeEnd());
    }*/

    // ════════════════════════════════════════════════════════════════════════════
    // OPTIONAL: Curriculum-aware spawning
    // ════════════════════════════════════════════════════════════════════════════

    /// <summary>
    /// Adjust spawn distances based on training progress (curriculum learning)
    /// </summary>
    public void UpdateSpawnDifficultyForCurriculum(float progress)
    {
        // progress: 0.0 = start of training, 1.0 = end of training

        // Early training: targets closer to agents
        // Late training: targets can be farther

        float easyMinDist = 15f; //10 3 15
        float easyMaxDist = 300f; //25 8 40

        float hardMinDist = 15f; //20
        float hardMaxDist = 30f; //30

        minTargetDistanceFromAgents = Mathf.Lerp(easyMinDist, hardMinDist, progress);
        maxTargetDistanceFromAgents = Mathf.Lerp(easyMaxDist, hardMaxDist, progress);

        //Debug.Log($"[Curriculum] Spawn difficulty updated: {minTargetDistanceFromAgents:F1}m - {maxTargetDistanceFromAgents:F1}m");
    }

    // ════════════════════════════════════════════════════════════════════════════
    // HELPER: Get spawn statistics for analysis
    // ════════════════════════════════════════════════════════════════════════════

    public struct SpawnStatistics
    {
        public float minAgentTargetDist;
        public float maxAgentTargetDist;
        public float avgAgentTargetDist;
        public float swarmSpread;
        public Vector3 swarmCentroid;
    }

    public SpawnStatistics GetCurrentSpawnStatistics()
    {
        SpawnStatistics stats = new SpawnStatistics();

        stats.swarmCentroid = CalculateSwarmCentroid();
        stats.swarmSpread = CalculateSwarmSpread(stats.swarmCentroid);

        stats.minAgentTargetDist = float.MaxValue;
        stats.maxAgentTargetDist = 0f;
        float totalDist = 0f;
        int count = 0;

        foreach (var uav in allUAVs)
        {
            if (uav == null) continue;
            foreach (var target in allTargets)
            {
                if (target == null) continue;
                float dist = Vector3.Distance(uav.transform.position, target.position);
                stats.minAgentTargetDist = Mathf.Min(stats.minAgentTargetDist, dist);
                stats.maxAgentTargetDist = Mathf.Max(stats.maxAgentTargetDist, dist);
                totalDist += dist;
                count++;
            }
        }

        stats.avgAgentTargetDist = count > 0 ? totalDist / count : 0f;

        return stats;
    }
    /// <summary>
    /// Validate that all spawned positions maintain minimum separation
    /// </summary>
    private void ValidateSpawnSeparation(List<Vector3> positions, float minSeparation)
    {
        if (positions == null || positions.Count < 2) return;

        int violations = 0;
        float minDistFound = float.MaxValue;

        for (int i = 0; i < positions.Count; i++)
        {
            for (int j = i + 1; j < positions.Count; j++)
            {
                float dist = Vector3.Distance(positions[i], positions[j]);
                minDistFound = Mathf.Min(minDistFound, dist);

                if (dist < minSeparation)
                {
                    violations++;
                }
            }
        }

        if (violations > 0)
        {
            Debug.LogWarning($"<color=orange>[SwarmManager] SEPARATION VIOLATIONS: {violations} pairs too close! " +
                            $"Min distance: {minDistFound:F1}m (required: {minSeparation}m)</color>");
        }
        else
        {
            //Debug.Log($"<color=green>[SwarmManager] All agents properly separated. Min distance: {minDistFound:F1}m</color>");
        }
    }

    /// <summary>
    /// Validate that agents are uniformly distributed (not clustered)
    /// </summary>
    private void ValidateSpatialDistribution(List<Vector3> positions, float maxRadius, int numRings)
    {
        if (positions == null || positions.Count == 0) return;

        float ringWidth = maxRadius / numRings;
        int[] agentsInRing = new int[numRings];

        // Count agents per ring
        foreach (var pos in positions)
        {
            float radius = new Vector2(pos.x, pos.z).magnitude;
            int ringIndex = Mathf.FloorToInt(radius / ringWidth);
            ringIndex = Mathf.Clamp(ringIndex, 0, numRings - 1);
            agentsInRing[ringIndex]++;
        }

        // Calculate expected vs actual
        float totalArea = Mathf.PI * maxRadius * maxRadius;

        string distribution = "";
        bool imbalanced = false;

        for (int ring = 0; ring < numRings; ring++)
        {
            float innerR = ring * ringWidth;
            float outerR = (ring + 1) * ringWidth;
            float ringArea = Mathf.PI * (outerR * outerR - innerR * innerR);
            float expectedRatio = ringArea / totalArea;
            float actualRatio = agentsInRing[ring] / (float)positions.Count;

            distribution += $"Ring{ring}:{agentsInRing[ring]} ";

            // Check for significant imbalance (>50% deviation)
            if (expectedRatio > 0.05f && Mathf.Abs(actualRatio - expectedRatio) > expectedRatio * 0.5f)
            {
                imbalanced = true;
            }
        }

        if (imbalanced)
        {
            Debug.LogWarning($"<color=orange>[SwarmManager] Spatial imbalance: {distribution}</color>");
        }
        else
        {
            //Debug.Log($"<color=green>[SwarmManager] Spatial distribution OK: {distribution}</color>");
        }
    }
    private int GetPolicyIndex(PIEAS_UAV uav)
    {
        var bp = uav.GetComponent<Unity.MLAgents.Policies.BehaviorParameters>();
        if (bp == null) return 0;
        if (bp.BehaviorName.StartsWith("DroneSwarm_Target1")) return 1;
        if (bp.BehaviorName.StartsWith("DroneSwarm_Target2")) return 2;
        return 0;
    }

    public void ReportArrival() 
    { 
        if (!episodeTerminated && !isResetting) 
    
            epArrivals++;
    
    }
    public void RegisterCrash(PIEAS_UAV uav)
    {
        if (uav == null || crashedUAVs.Contains(uav)) return;
        lock (successLock)
        {
            allUAVs.Remove(uav);
            crashedUAVs.Add(uav);
            CleanupAgentAssignment(uav);          // removes it from the target lists and uavTargetMap
            agentsInSuccessState.Remove(uav);
            agentsCurrentlyAtTarget.Remove(uav);
            successfulAgents.Remove(uav);
        }
    }

    private void RestoreCrashedUAVs()
    {
        foreach (var u in crashedUAVs)
        {
            if (u == null) continue;
            if (!allUAVs.Contains(u)) allUAVs.Add(u);
            var agent = u.GetComponent<Unity.MLAgents.Agent>();
            if (agent != null && !agent.enabled) agent.enabled = true;   // re-registers; its OnEpisodeBegin restores it
        }
        crashedUAVs.Clear();
    }

    private bool AnyPolicyLostTooMany()
    {
        int[] total = new int[3], lost = new int[3];
        foreach (var u in allUAVs)     { int p = GetPolicyIndex(u); if (p == 1 || p == 2) total[p]++; }
        foreach (var u in crashedUAVs) { int p = GetPolicyIndex(u); if (p == 1 || p == 2) { total[p]++; lost[p]++; } }
        for (int p = 1; p <= 2; p++)
            if (total[p] > 0 && lost[p] >= Mathf.CeilToInt(total[p] * maxLostFractionPerPolicy)) return true;
        return false;
    }
        // ═══════════════════════════════════════════════════════════════
    // TRAINING METRICS v2 — implementation
    // ═══════════════════════════════════════════════════════════════

    /// Called by the learner at each step of its target-selection logic.
    public void ReportGuidanceEvent(GuidanceEvent e)
    {
        if (episodeTerminated || isResetting) return;
        switch (e)
        {
            case GuidanceEvent.DecisionCall:         gmCalls++; break;
            case GuidanceEvent.BlockedByGuard:       gmBlocked++; break;
            case GuidanceEvent.OverrideFollow:       gmOverrideFollow++; break;
            case GuidanceEvent.OverrideSwitch:       gmOverrideSwitch++; break;
            case GuidanceEvent.PolicyProposal:       gmPolicyProposals++; break;
            case GuidanceEvent.PolicySwitchAccepted: gmPolicyAccepted++; break;
        }
    }

    /// Called by PIEAS_UAV every time a movement direction is chosen.
    public void ReportDirectionSource(bool weakActionFallback)
    {
        if (episodeTerminated || isResetting) return;
        fbSteps++;
        if (weakActionFallback) fbWeak++;
    }

    private void ResetTrainingMetrics()
    {
        tmStepCounter = 0; tmSnaps = 0;
        tmSumHeldCoverage = tmSumWithinRadius = tmSumLoadBalance = tmSumCompliance = 0f;
        tmComplianceSnaps = 0;
        tmConsecSuccess = 0; tmMaxConsecSuccess = 0;
        tmSustainedHit = false; tmTimeToSuccess = -1f;
        tmEpisodeStartTime = Time.time;
        tmMismatchRun.Clear(); tmMismatchRunSum = 0; tmMismatchRunCount = 0;
        gmCalls = gmBlocked = gmOverrideFollow = gmOverrideSwitch = gmPolicyProposals = gmPolicyAccepted = 0;
        fbSteps = 0; fbWeak = 0;
        tmMidEpisodeHardAssignments = 0;
    }

    private void SampleTrainingMetrics()
    {
        if (!logTrainingMetricsV2) return;
        if (++tmStepCounter < Mathf.Max(1, tmSnapshotEverySteps)) return;
        tmStepCounter = 0;
        if (tmSnaps == 0 && tmEpisodeStartTime <= 0f) tmEpisodeStartTime = Time.time;

        int nT = allTargets.Count, nU = 0;
        if (nT == 0) return;
        float R = GetAgentSuccessRadius();
        int[] pursuedPerTarget = new int[nT];
        int within = 0, aligned = 0, withRec = 0;

        foreach (var uav in allUAVs)
        {
            if (uav == null || uav.UAV == null) continue;
            var lr = uav as PIEAS_UAV_LEARNER ?? uav.GetComponent<PIEAS_UAV_LEARNER>();
            if (lr == null) continue;
            nU++;
            int ti = lr.CurrentTargetIndex;
            if (ti >= 0 && ti < nT)
            {
                pursuedPerTarget[ti]++;
                if (lr.CurrentTarget != null &&
                    Vector3.Distance(uav.UAV.position, lr.CurrentTarget.position) <= R) within++;
            }
            int rec = voronoiSystem != null ? voronoiSystem.GetVoronoiTargetForAgent(uav) : -1;
            if (rec >= 0 && ti >= 0)
            {
                withRec++;
                bool match = rec == ti;
                if (match) aligned++;
                int run = tmMismatchRun.TryGetValue(uav, out int r0) ? r0 : 0;
                if (!match) tmMismatchRun[uav] = run + 1;
                else if (run > 0) { tmMismatchRunSum += run; tmMismatchRunCount++; tmMismatchRun[uav] = 0; }
            }
        }
        if (nU == 0) return;

        // held coverage: targets with at least one UAV within the reach radius (positions only)
        int held = 0;
        for (int t = 0; t < nT; t++)
        {
            if (allTargets[t] == null) continue;
            foreach (var uav in allUAVs)
                if (uav != null && uav.UAV != null &&
                    Vector3.Distance(uav.UAV.position, allTargets[t].position) <= R) { held++; break; }
        }
        float heldCov = (float)held / nT;
        float withinFrac = (float)within / nU;

        // load balance over the targets actually pursued (same formula as the evaluation logger)
        float ideal = (float)nU / nT, dev = 0f;
        for (int t = 0; t < nT; t++) dev += Mathf.Abs(pursuedPerTarget[t] - ideal);
        float lb = ideal > 0f ? Mathf.Clamp01(1f - (dev / nT) / ideal) : 1f;

        tmSumHeldCoverage += heldCov; tmSumWithinRadius += withinFrac; tmSumLoadBalance += lb;
        if (withRec > 0) { tmSumCompliance += (float)aligned / withRec; tmComplianceSnaps++; }

        bool successNow = heldCov >= 1f - 1e-4f && withinFrac >= tmSuccessAgentFraction - 1e-4f;
        tmConsecSuccess = successNow ? tmConsecSuccess + 1 : 0;
        if (tmConsecSuccess > tmMaxConsecSuccess) tmMaxConsecSuccess = tmConsecSuccess;
        if (!tmSustainedHit && tmConsecSuccess >= tmSuccessSustainSnapshots)
        {
            tmSustainedHit = true;
            tmTimeToSuccess = Time.time - tmEpisodeStartTime;
        }
        tmSnaps++;
    }

    private void LogTrainingMetrics()
    {
        if (!logTrainingMetricsV2 || !Academy.IsInitialized || tmSnaps == 0) return;
        var s = Academy.Instance.StatsRecorder;
        float snapSec = Mathf.Max(1, tmSnapshotEverySteps) * Time.fixedDeltaTime;

        // close open mismatch runs
        foreach (var kv in tmMismatchRun) if (kv.Value > 0) { tmMismatchRunSum += kv.Value; tmMismatchRunCount++; }

        // Mission metrics (whole episode, from positions)
        s.Add("episode/sustained_success",    tmSustainedHit ? 1f : 0f);
        s.Add("episode/longest_sustained_s",  tmMaxConsecSuccess * snapSec);
        if (tmSustainedHit) s.Add("episode/time_to_success_s", tmTimeToSuccess);
        s.Add("episode/held_coverage",        tmSumHeldCoverage / tmSnaps);
        s.Add("episode/agents_within_radius", tmSumWithinRadius / tmSnaps);
        s.Add("episode/load_balance_pursued", tmSumLoadBalance / tmSnaps);
        if (tmComplianceSnaps > 0) s.Add("episode/voronoi_compliance", tmSumCompliance / tmComplianceSnaps);

        // How the recommendation is used
        int allowed = gmCalls - gmBlocked;
        if (gmCalls > 0)  s.Add("guidance/blocked_by_guards_rate", (float)gmBlocked / gmCalls);
        if (allowed > 0)
        {
            s.Add("guidance/override_follow_rate", (float)gmOverrideFollow / allowed);   // expected ~ alpha
            s.Add("guidance/override_switch_rate", (float)gmOverrideSwitch / allowed);   // override actually changed the target
        }
        if (gmPolicyProposals > 0)
            s.Add("guidance/policy_switch_accepted_rate", (float)gmPolicyAccepted / gmPolicyProposals);
        s.Add("guidance/policy_switch_proposals", gmPolicyProposals);
        s.Add("guidance/recommendation_mismatch_s",
              tmMismatchRunCount > 0 ? (float)tmMismatchRunSum / tmMismatchRunCount * snapSec : 0f);
        s.Add("dwv/midepisode_hard_assignments", tmMidEpisodeHardAssignments);   // expected 0 with the new scripts
        if (fbSteps > 0) s.Add("agent/fallback_rate", (float)fbWeak / fbSteps);
    }
    /*private void AssignDistinctStrategies()
    {
        var strategies = new[]
        {
            TargetPositionRandomizer.MovementStrategy.Crosser,
            TargetPositionRandomizer.MovementStrategy.Ringer,
            TargetPositionRandomizer.MovementStrategy.Centerer,
            TargetPositionRandomizer.MovementStrategy.Hunter
        };

        // Shuffle the list each episode
        var shuffled = strategies.OrderBy(x => UnityEngine.Random.value).ToArray();

        // Assign to all targets (cycles if more targets than strategies)
        var randomizers = FindObjectsOfType<TargetPositionRandomizer>();
        
        for (int i = 0; i < randomizers.Length; i++)
        {
            randomizers[i].SetStrategy(shuffled[i % shuffled.Length]);
        }
        
        Debug.Log($"[SwarmManager] Assigned {randomizers.Length} targets to strategies: " +
                string.Join(", ", randomizers.Select(r => $"{r.gameObject.name}={r.GetCurrentStrategy()}")));
    }*/

}