using System.Linq;
using System;
using UnityEngine;

using Unity.MLAgents;
using Unity.MLAgents.Sensors;
using Unity.MLAgents.Actuators;   // <- ActionSpec, IDiscreteActionMask
using Unity.MLAgents.Policies;    // <- BehaviorParameters (fallback)
using System.Collections.Generic; // Add this line!
using System.Collections.ObjectModel;



public class PIEAS_UAV_LEARNER : PIEAS_UAV
{
    public float totalStepReward = 0f;
    public float lastCompletedEpisodeReward = 0f;

    [SerializeField] private float ClusterRadius = 15f;
  

    [Header("Separation Reward Settings")]

    [SerializeField] private float minSafeDistance = 1.0f;


    [Header("Optimized Reward Settings")]

    [SerializeField] private bool useAdaptiveGaussian = true;   // Enable distance-adaptive Gaussian
    [SerializeField] private bool enableRewardDebug = true;   // Enable detailed reward logging


    [SerializeField] private IMUSensor imuSensor;

    [Header("Navigation Fallback Settings")]
    private bool enableGPSFallback;
    [SerializeField] private float gpsTimeoutThreshold = 2.0f; // Seconds without GPS before fallback
    [SerializeField] private float fallbackNavigationWeight = 0.8f; // Weight for fallback vs GPS navigation

    // === GPS/IMU DATA STORAGE ===
    private GPSData currentGPSData;
    private GPSData targetGPSData;
    private Vector3 currentIMUEuler;
    private Vector3 currentIMUAccel;
    private Vector3 currentIMUAngVel;

    // === BEARING CALCULATION VARIABLES ===
    private float targetBearing = 0f;        // GPS bearing to target (0-360°)
    private float currentHeading = 0f;       // Current UAV heading from IMU
    private float relativeBearing = 0f;      // Relative bearing (-180° to +180°)


    // === FALLBACK NAVIGATION ===
    private float lastGPSUpdateTime = 0f;
    private bool isGPSAvailable = false;
    private Vector3 lastKnownGPSPosition;
    private Vector3 fallbackTargetDirection;
    private float fallbackDistanceToTarget;

    // === CACHING ===
    private float cachedDistanceToTarget = float.MaxValue;
    private bool distanceCacheValid = false;
    private int lastCacheFrame = -1;

    // === STATE VALIDATION ===
    public bool isStateValid;
    private string lastValidationError = "";

    private float initialSpawnDistance = 0f;
    private float smoothedProgressReward = 0f;
    private bool ramContactActive = false;
    private int stepsSinceObstacleContact = 1000;
    private const int CONTACT_GAP_STEPS = 5;   // contact-free steps before a touch counts as a NEW contact

    // === CB-MARL 3-CHANNEL REWARD BRIDGE ===
    private float cbLatchedTargetReward = 0f;
    private float cbLatchedCollisionReward = 0f;
    private float cbLatchedFormationReward = 0f;

    [SerializeField] private bool enableBoundaryForces = true;

    
    public bool useSoftBoundaries = true;
    public float boundaryWarningDistance = 12f; // Start slowing down 5m from boundary  3,8
    public float boundaryCriticalDistance = 3f; // Emergency avoidance 2m from boundary,1
    public float boundaryRepulsionForce = 1.5f;//3

    private float boundaryRewardPenalty = 0f;
    private UnifiedBoundaryManager boundaryManager;

    //[Header("RL Target Selection")]
    public int CurrentTargetIndex = -1;
    private int PreviousTargetIndex = -1;
    //private float targetSwitchCooldown = 10.0f; // Prevent rapid switching  0.5  8.0
    private float lastTargetSwitchTime = 0f;
    private bool hasRequestedRLControl = false;
    private Transform lastTarget = null;

    [Header("Partial Observability Settings")]
    [SerializeField] private bool usePartialObservability = true;  // Toggle partial obs
    [SerializeField] private float targetSensorRange = 30f;        // Can only see targets within 30m
    [SerializeField] private float uavSensorRange = 20f;           // Can only see UAVs within 20m  
    [SerializeField] private float commRange = 25f;                // Communication range for swarm info

    // Memory for tracking last known positions (used when targets/UAVs out of range)
    private Dictionary<int, Vector3> lastKnownTargetPositions = new Dictionary<int, Vector3>();
    private Dictionary<PIEAS_UAV, Vector3> lastKnownUAVPositions = new Dictionary<PIEAS_UAV, Vector3>();
    private Dictionary<int, float> targetLastSeenTime = new Dictionary<int, float>();

    private float nearestTeammateRelAlt = 0f; 
    private float lastObstacleImpact = 0f;   // building-only, speed INTO the surface

    public float minUAVSeparation = 2.0f;   // meters
    [SerializeField] private float maxSeparationPenaltyPerStep = 2.0f; // caps per-step separation penalty magnitude (pre-normalization)
    //public float separationPenalty = -0.005f; // penalty per step if too close  -0.03

    private int progressPositiveCount = 0;
    private int progressZeroCount = 0;
    private int progressNegativeCount = 0;
    private float smoothedReward = 0f;

    private float shellRadius     = 4f;//4
    private float shellHalfWidth  = 2f;//1.5
    private float _minPairwiseAngle = 180f;

        // ── Crash handling: a rammed drone is out until the swarm resets ──
    public bool IsCrashed { get; private set; }
    private bool pendingCrash = false;      // set at the ram; executed after this step's reward is added
    private bool crashEndPending = false;   // makes the OnEpisodeBegin triggered by EndEpisode a no-op

    public override bool IsOutOfMission => IsCrashed;

    // Collision-based
    private bool hasCollidedThisStep = false;
    private bool hitObstacleThisStep = false;
    private bool justEscapedCollision = false;
    private int consecutiveCollisionSteps = 0;
    // Contact-duration histogram: how many completed contacts lasted 1,2,3,...,15+ frames
    private int[] contactDurationBuckets = new int[16];  // index 1..15, 15 = "15+"
    private int totalContactsEnded = 0;
    private long sumContactDuration = 0;
    // === Wall-normal alignment diagnostic ===
    // Positive dot = commanded ALONG outward contact normal (escaping); negative = into wall.
    // Verify Unity ContactPoint.normal sign once empirically; vel_dot_normal (world) anchors it.
    private Vector3 lastObstacleContactNormal = Vector3.zero;
    private bool haveObstacleContactNormal = false;
    private Vector3 prevRawActionForDecisionDetect = Vector3.zero;
    private double sumCmdDotNormalWorld = 0.0;
    private double sumCmdDotNormalLocal = 0.0;
    private double sumVelDotNormal = 0.0;
    private int alignSamples = 0;
    private double sumCmdDotNormalWorldAtDecision = 0.0;
    private int alignSamplesAtDecision = 0;
    private double sumTargetDotNormal = 0.0;
    
    private int stepsWhenEscaped = 0;
    private float lastCollisionImpact = 0f;
    

    // Velocity-based
    private int lowVelocitySteps = 0;
    private bool wasOnShell = false;
    private bool arrivalBonusAvailable = true;

    private const int MAX_STUCK_STEPS = 50;
    private const int MAX_LOW_VELOCITY_STEPS = 500;//200
    private const float STUCK_SPEED_THRESHOLD = 0.05f;//0.2

   //private const int FATAL_WARMUP_STEPS = 400000;  // during first 400k TRAINING steps, fatals penalize but don't end the episode

    private float previousDelta = 0f;
    private float safety = 0f;

    [Header("Context-Aware Proximity Settings")]
    [SerializeField] private float transitProximityPenalty = -0.0005f;    // ✅ REDUCED from -0.01 (was 10× too strong!)
    private float agentSeparationPenaltyScale = 0f;
    private float obstaclePenaltyScale = 0f;
    [SerializeField] private float wrongClusterPenalty = -0.03f;        // Penalty for wrong target
    [SerializeField] private float formationBonus = 0.08f;              // Bonus for good formation

    [SerializeField] float teammateSafeRadius = 2.0f;   // warn zone
    [SerializeField] float hardCollisionRadius = 1.0f;  // almost touching
    [SerializeField] LayerMask uavLayerMask;           // layer of UAV colliders
   
    [SerializeField] float separationImpulse = 0.3f;   // Reduced from 1.5f to prevent jitter

    [Header("Proximity & Separation")]
    [SerializeField] private bool enableSeparationImpulse = false;  // DISABLED by default - causes jitter
    [SerializeField] private float velocityDampingFactor = 0.95f;  // Increased from 0.85 (less aggressive damping)
    [SerializeField] private float angularDampingFactor = 0.90f;   // Increased from 0.80
    [SerializeField] private bool enableVelocitySmoothing = true;  // Toggle smoothing on/off
    
    // NEW: Avoidance smoothing to prevent jitter
    [SerializeField] private float avoidanceSmoothingFactor = 0.3f;  // 0.0-1.0: How fast avoidance changes
    private Vector3 smoothedAvoidanceForce = Vector3.zero;
    private Vector3 smoothedBoundaryForce = Vector3.zero;

    
    Rigidbody rb;                                       // will point to parent RB
    Transform rootT;                                    // cache parent transform

    //[SerializeField] float collisionPenalty = -0.1f;  //-0.8
    [SerializeField] bool enableCollisionEndEpisode = false;

    // Anti-spam (cooldown between penalties per agent)
    [SerializeField] float collisionCooldown = 0.1f;  //0.25
    float _lastCollisionTime = -999f;

    private float proxPenaltyAccum = 0f;
    private int proxSamples = 0;
    private float minDSeenThisWindow = 999f;
    // ===== OBSTACLE-SPECIFIC COLLISION TRACKING =====
    private int totalObstacleCollisionsThisEpisode = 0;
    private float totalObstaclePenaltyThisEpisode = 0f;
    private float totalSeparationPenaltyThisEpisode = 0f;  // sum of separation penalty applied this episode (<= 0)
    private int   separationPenaltyStepsThisEpisode = 0;   // steps on which a separation penalty was actually incurred
    private int collisionsWhileHolding = 0;
    private int collisionsWhileTransit = 0;


    // ===== INTER-AGENT COLLISION TRACKING (UAV-UAV, distinct from obstacle) =====
    // Rising-edge counting: a contact is counted ONCE when a pair FIRST enters
    // hardCollisionRadius, and not again until they separate beyond the exit radius.
    // This measures distinct APPROACH EVENTS, not time-spent-close, so a stable
    // hold formation does not inflate the count.
    private int interAgentCollisionsThisEpisode = 0;
    private int interAgentWhileHolding = 0;   // contact entered while this agent was holding at target
    private int interAgentWhileTransit = 0;   // contact entered while this agent was in transit
    // Pairs currently inside the radius (rising-edge state), keyed by the other agent's InstanceID.
    private readonly HashSet<int> _pairsInsideRadius = new HashSet<int>();
    [SerializeField] private float interAgentExitHysteresis = 0.5f; // meters added to exit radius to avoid flicker re-counts

    // ===== PATH-LENGTH TRACKING (per-agent trajectory distance this episode) =====
    private float pathLengthThisEpisode = 0f;
    private Vector3 _prevPathPos = Vector3.zero;
    private bool _havePrevPathPos = false;

    // ===== PATH-EFFICIENCY REFERENCE (snapshotted at target assignment) =====
    private float pathLengthSinceAssignment = 0f;   // distance walked since current target was assigned
    private Vector3 _assignmentAgentPos = Vector3.zero;
    private Vector3 _assignmentTargetPos = Vector3.zero;
    private bool _haveAssignmentRef = false;

    // ===== PUBLIC READ-ONLY GETTERS (for test-time CSV logging; no behavior change) =====
    /// <summary>Total distinct inter-agent contact events this agent registered this episode.</summary>
    public int InterAgentCollisions       => interAgentCollisionsThisEpisode;
    /// <summary>Contacts entered while HOLDING at target (clustering, not a safety failure).</summary>
    public int InterAgentCollisionsHolding => interAgentWhileHolding;
    /// <summary>Contacts entered while IN TRANSIT (the real safety signal).</summary>
    public int InterAgentCollisionsTransit => interAgentWhileTransit;
    /// <summary>This agent's total trajectory distance this episode (meters).</summary>
    public float PathLengthEpisode        => pathLengthThisEpisode;
    /// <summary>
    /// Path efficiency for the current assignment leg in [0,1] (1 = perfectly direct),
    /// or -1 if no valid assignment reference / not enough distance walked yet.
    /// </summary>
    public float PathEfficiency
    {
        get
        {
            if (!_haveAssignmentRef || pathLengthSinceAssignment <= 0.01f) return -1f;
            float ideal = Vector3.Distance(_assignmentAgentPos, _assignmentTargetPos);
            return Mathf.Clamp01(ideal / pathLengthSinceAssignment);
        }
    }

    private int invalidStateFrames = 0;
    private int validationFailFrames = 0;
    private int noTargetFrames = 0;

    const int MAX_TARGETS = 4; // set to your scenario’s max

    private const float PROGRESS_REFERENCE_DISTANCE = 40f;  // Fixed "North Pole"

    // Reuse across frames so other methods can read it
    private TargetObservationData[] _targetData = new TargetObservationData[MAX_TARGETS];

    [SerializeField] float targetCollisionPenalty = -0.05f;   // big penalty
    //[SerializeField] bool endEpisodeOnTargetHit = false;  // ✅ DISABLED: Allow hold training
    
    // ═══════════════════════════════════════════════════════════════
    // STUCK DETECTION & RECOVERY
    // ═══════════════════════════════════════════════════════════════
    [Header("Stuck Detection & Recovery")]
    [SerializeField] private float stuckSpeedThreshold = 0.1f;      // Speed below which agent is considered stuck
    [SerializeField] private int stuckFrameLimit = 50;              // ~1 second at 50 FPS
    [SerializeField] private int severeStuckLimit = 150;            // ~3 seconds at 50 FPS
    [SerializeField] private float mildStuckPenalty = -0.01f;       // Gentle reminder
    [SerializeField] private float moderateStuckPenalty = -0.02f;   // Stronger signal
    [SerializeField] private float severeStuckPenalty = -0.5f;      // Major failure
    
    private int stuckFrameCount = 0;
    private Vector3 lastPositionForStuckCheck = Vector3.zero;
    
    [Header("Collision Handling")]
    [SerializeField] private float obstacleCollisionPenalty = -0.5f;
    [SerializeField] private bool respawnOnObstacleCollision = false;  // ✅ CHANGED: Use recovery push, not respawn

    private LayerMask TargetLayer;

    // (optional) a safe accessor if you want to read it elsewhere
    private ReadOnlyCollection<TargetObservationData> _targetDataView;
    public IReadOnlyList<TargetObservationData> GetLastTargetData() => _targetDataView;


    private int hoverHoldCounter = 0;    // counts consecutive steps of swarm hovering
    //[SerializeField] private int requiredHoverSteps = 15; // how long they must hold  50

    public bool endedThisStep = false;

    private Queue<float> recentProgressDeltas = new Queue<float>();
    private const int ProgressWindowSize = 20; // Number of steps to average over
    private bool swarmRewardsEnabled = true;

    // For logging average absolute step reward
    private float rewardAccum = 0f;
    private int rewardSamples = 0;

    // === Declare running counters (per policy) ===
    private Dictionary<string, int> switchBeneficialCounts = new Dictionary<string, int>();
    private Dictionary<string, int> switchTotalCounts = new Dictionary<string, int>();


    // ✅ ADD THESE FIELDS (were referenced but not declared)
    [Header("Individual Success Settings")]
    [SerializeField] private float targetReachRadius = 5f;     // Distance to consider "reached"
    [SerializeField] public int individualHoldSteps = 5;     // Steps to hold at target
    [SerializeField] private float reachReward = 3.0f;        // /20 normalization = 0.75 PPO signal
    [SerializeField] private float holdRewardPerStep = 0.25f;  // Small reward while holding   0.15,0.30,0.5
    [SerializeField] private float buildingFatalImpact = 8.0f;  // >= this = crash (not 5; agents fly at 18) 

    private int maxStayRewardSteps = 10; // decay over 10 steps
    private int myHoldCounter = 0;           // ✅ ADDED: Counts consecutive steps at target
    private bool hasReportedSuccess = false; // ✅ ADDED: Prevents duplicate success reports
    public bool isAtTarget;

    [Header("Target Tracking")]
    //public bool hasReachedTarget = false;
    private int successCounter = 0;
    private float timeToReachTarget = 0f;
    private float targetReachTime = 0f;
    private float episodeStartTime = 0f;

    private int emergencyBonusSteps = 0;
    private float emergencyBonusPerStep = 0f;
    private float scheduledBonusPerStep = 0f;
    private int scheduledBonusSteps = 0;

    public int spreadSteps = 0;
    public float spreadAmount= 0f;

    [Header("Continuous Success Settings")]
    [SerializeField] private float successGracePeriod = 3f;    // Seconds before losing success
    [SerializeField] private float stayingRewardPerStep = 2.0f; // /2 normalization = 0.5→0.0 decaying PPO signal
    [SerializeField] private float leavingPenaltyPerStep = -0.015f; // Penalty for leaving after success
    [SerializeField] private float reenterBonus = 0.5f;          // Bonus for returning quickly

    public bool IsCurrentlyAtTarget() => sm?.IsAgentAtTarget(this) ?? false;  // Is agent currently inside the target radius?
    public bool IsCurrentlySuccessful() => sm?.IsAgentCurrentlySuccessful(this) ?? false; // Is agent currently in SUCCESS state? (at target + completed hold + not left)
    public bool HasCompletedHold() => sm?.HasAgentCompletedHold(this) ?? false; // Has agent ever completed the hold requirement this episode?
    public float GetContinuousSuccessTime() => sm?.GetAgentContinuousSuccessTime(this) ?? 0f;  // How long has agent maintained continuous success?

    private bool hasLostSuccessThisEpisode = false;

    [Header("Execution Mode")]
    [SerializeField] private bool useDecentralizedExecution = true; // Set by ExecutionModeManager
    //[SerializeField] private float targetSelectionCooldown = 1.0f;    // Prevent rapid switching in CTDE mode
    private float lastTargetSelectionTime = 0f;

    // Target selection action space (for CTDE mode)
    private int selectedTargetIndex = -1;

    [Header("Load Balance Caching")]
    private Dictionary<int, int> cachedTargetLoads;
    private float lastCacheUpdate = 0f;
    private const float CACHE_DURATION = 0.2f;

    [Header("Voronoi Guidance Settings")]
    [SerializeField] private float voronoiGuidanceWeight = 0.6f;  // ✅ REDUCED from 1.0 - light guidance, not hard constraint. Curriculum: 0.6 → 0.2 //0.9
    [SerializeField] private float voronoiCoverageRadius = 12f; // Read from SwarmManager, used for assignment decisions
                                                                // For COVERAGE check - medium
    [SerializeField] public float targetCoverageRadius = 6f;      // Target "covered" if agent within 8m

     // ── Reward-specification curriculum weights (pushed by SwarmManager) ──
    [SerializeField] private float progressWeight   =5.0f;  // curriculum: 5 -> 1
    [SerializeField] private float collectiveWeight = 1.0f;  // curriculum: 1 -> 4

    // === VORONOI SYSTEM REFERENCE ===
    private VoronoiTargetAssignment voronoiSystem;
   [SerializeField] private bool useHeuristicSwitchFilter = false;   // false = PPO decides

    private float lastDistanceToTarget = float.MaxValue;
    private float timeAwayFromTarget = 0f;
    private bool isWaitingForSwarmReset = false;

    //float successRewardScale = 20f;  // For success rewards
    float penaltyScale = 1f;         // For penalties (normal strength)
    float normalizedComponentScale = 1f;  // For distance/collision/boundary penalties

    private bool isJackpotClaimedThisEpisode = false;
    private float currentStepBoundaryPenalty = 0f;
    private float currentStepSelectionReward = 0f;
    private float currentStepErrorPenalty = 0f;
    //private Vector3 lastSuccessZonePosition = Vector3.zero;

    [Header("Target Switching Stability")]
    public float baseCooldown = 3.0f;  // overwritten each episode by curriculum via SetSwitchCooldown()
    public float minCooldown = 2.0f;    // overwritten each episode by curriculum
    public float maxCooldown = 10.0f;   // overwritten each episode by curriculum

    public float switchThresholdEnter = 0.15f;  // ✅ REDUCED to 0.15 - reward-based (no longer high barrier)
    public float switchThresholdExit = 0.12f; // easier to stay

    public float EMA_ALPHA = 0.15f;
    private int stepsSinceLeftTarget = 0;

    private bool hasCompletedHoldEver = false;
    [SerializeField] private bool voronoiForceFollow = false;   // false = recommendation only

    //float lastTargetSelectionTime = -999f;
    float currentCooldown;
    float lastSwitchScore = 0f;  // ✅ Track last switch score for logging in OnActionReceived

    float emaDistanceToCurrent = float.NaN;
    Dictionary<int, float> emaLoadPerTarget = new Dictionary<int, float>();

    bool receivedSwarmJackpot = false;

    // ═══════════════════════════════════════════════════════════════
    // MIGRATION TRACKING & EMA REWARD SMOOTHING
    // ═══════════════════════════════════════════════════════════════
    [HideInInspector] public string previousBehaviorName;
    [HideInInspector] public int migrationEpisode = -1;

    // EMA reward tracking (smoothed over episodes)
    private float emaReward = 0f;
    private bool emaInitialized = false;
    
    /// <summary>
    /// Get exponential moving average of rewards (smoothed)
    /// </summary>
    public float GetEMAReward()
    {
        return emaInitialized ? emaReward : 0f;
    }

    /// <summary>
    /// Update EMA with new episode reward
    /// Call this at episode start with previous episode's result
    /// </summary>
    public void UpdateEMAReward(float episodeReward)
    {
        if (!emaInitialized)
        {
            emaReward = episodeReward;
            emaInitialized = true;
        }
        else
        {
            // Exponential smoothing: new = α * current + (1-α) * previous
            // Uses existing EMA_ALPHA field (0.15f)
            emaReward = EMA_ALPHA * episodeReward + (1f - EMA_ALPHA) * emaReward;
        }
    }

    /// <summary>
    /// Reset EMA after migration (agent joins new policy)
    /// </summary>
    public void ResetEMAReward()
    {
        emaInitialized = false;
        emaReward = 0f;
    }

    enum SafetyViolationType
    {
        None,
        UAVProximity,
        Obstacle,
        Boundary,
        Collision
    }
    SafetyViolationType currentSafetyViolation = SafetyViolationType.None;
    
    [Header("Normalized Distance Settings")]
    [SerializeField] private bool useNormalizedDistanceRewards = true;
    [SerializeField] private float referenceSpawnDistance = 30f;  // Expected average spawn distance

    // Episode-specific normalization
    private float initialDistanceToTarget = 30f;      // Distance at episode start
    private float normalizedPreviousDistance = 0f;   // Previous distance (normalized)
    private bool initialDistanceRecorded = false;

    public override void Initialize()
    {
        base.Initialize();

        // ────────────────────────── STEP 1: NULL-SAFETY SETUP (BEFORE try) ──────────────────────────
        // Set UAV reference
        if (UAV == null)
        {
            UAV = transform;  // most common case
            if (UAV == null)
            {
                Debug.LogError($"{name}: UAV Transform could not be set!");
            }
            else
            {
                Debug.Log($"{name}: UAV reference set to {UAV.name}");
            }
        }

        // Initialize dictionaries (prevent null in HandleDecentralizedTargetSelection)
        if (cachedTargetLoads == null)
            cachedTargetLoads = new Dictionary<int, int>();

        if (emaLoadPerTarget == null)
            emaLoadPerTarget = new Dictionary<int, float>();

        // Set default cooldown
        if (currentCooldown <= 0f)
            currentCooldown = baseCooldown;

        try
        {
            rootT = transform.root; // the PIEAS_UAV object

            rb = GetComponent<Rigidbody>() ?? GetComponentInParent<Rigidbody>();// safer Rigidbody lookup

            if (rb == null) Debug.LogWarning($"{name}: parent Rigidbody not found.");

            // Find and initialize sensors if not assigned
            if (imuSensor == null)
                imuSensor = GetComponent<IMUSensor>();

            // === CRITICAL: Cache Voronoi system reference ===
            if (sm != null)
            {
                // ✅ Access Voronoi THROUGH SwarmManager (not GetComponent)
                voronoiSystem = sm.GetVoronoiSystem();

                if (voronoiSystem == null)
                {
                    Debug.LogWarning($"{name}: VoronoiSystem not available from SwarmManager");
                }

                // Get all radii from SwarmManager
                targetReachRadius = sm.GetAgentSuccessRadius();  //Get individual success radius (tight zone)
                targetCoverageRadius = sm.GetTargetCoverageRadius();  //Get target coverage radius (medium zone - 8m)
                voronoiCoverageRadius = sm.GetVoronoiCoverageRadius();//Get Voronoi coverage radius (large zone - 12m)

                // Validation (optional)
                if (voronoiCoverageRadius <= targetReachRadius)
                {
                    Debug.LogWarning($"{name}: Voronoi radius ({voronoiCoverageRadius}m) should be > success radius ({targetReachRadius}m)!");
                }
            }
           

            // Validate critical components
            if (!ValidateInitialization())
            {
                Debug.LogError($"{name}: Critical initialization failure - {lastValidationError}");
                return;
            }

            // Subscribe to sensor events with null checks
            if (imuSensor != null)
            {
                imuSensor.OnIMUDataUpdated.AddListener(OnIMUDataReceived);
                //Debug.Log($"{name}: IMU sensor connected successfully");
            }
            else
            {
                Debug.LogWarning($"{name}: IMU sensor not found, using fallback navigation only");
            }

            if (gpsSensor != null)
            {
                gpsSensor.OnGPSDataUpdated.AddListener(OnGPSDataReceived);
                //Debug.Log($"{name}: GPS sensor connected successfully");
            }
            else
            {
                Debug.LogWarning($"{name}: GPS sensor not found, using direct vector navigation");
                enableGPSFallback = true; // Force fallback mode
            }
            currentCooldown = baseCooldown;
            // Initialize fallback systems
            InitializeFallbackNavigation();
            InitializeBoundaryManager();
            _targetDataView = Array.AsReadOnly(_targetData);
            if (_targetData == null || _targetData.Length != MAX_TARGETS)
                _targetData = new TargetObservationData[MAX_TARGETS];

            _targetDataView = Array.AsReadOnly(_targetData);

            //Debug.Log($"{name}: GPS/IMU integration initialized with fallback support");
        }
        catch (System.Exception e)
        {
            Debug.LogError($"{name}: Exception during initialization: {e.Message}");
            enableGPSFallback = true; // Enable fallback on any initialization error
        }
    }
    private bool ValidateInitialization()
    {
        // Critical component checks
        if (UAV == null)
        {
            lastValidationError = "UAV transform is null";
            return false;
        }

        // Validate serialized fields
        if (ClusterRadius <= 0)
        {
            ClusterRadius = 15f;
            Debug.LogWarning($"{name}: Invalid ClusterRadius, reset to default");
        }

        if (minSafeDistance <= 0)
        {
            minSafeDistance = 1.0f;
            Debug.LogWarning($"{name}: Invalid minSafeDistance, reset to default");
        }

        return true;
    }

    private void InitializeFallbackNavigation()
    {
        lastGPSUpdateTime = Time.time;
        isGPSAvailable = false;
        lastKnownGPSPosition = UAV != null ? UAV.position : Vector3.zero;
        fallbackTargetDirection = Vector3.forward;
        fallbackDistanceToTarget = float.MaxValue;
    }

    private bool ValidateRuntimeStateOptimized()
    {
        // Core component validation
        if (UAV == null)
        {
            lastValidationError = "UAV transform became null";
            return false;
        }

        // SwarmManager validation (critical for multi-agent coordination)
        if (sm == null)
        {
            lastValidationError = "SwarmManager  is null";
            return false;
        }

        // Validate swarm agents list
        if (sm.allUAVs == null)
        {
            lastValidationError = "SwarmManager.allUAVs list is null";
            return false;
        }

        // Only validate, don't assign (assignment is handled by SwarmManager)
        if (!HasOptimizedAssignment && CurrentTarget == null)
        {
            if (DebugMode)
            {
                Debug.LogWarning($"{name}: No optimized assignment found during runtime validation");
            }
        }
        // Validate that the assigned target still exists and is valid
        if (CurrentTarget == null)
        {
            lastValidationError = "CurrentTarget assignment failed";
            return false;
        }
        // Sensor array validation for obstacle avoidance
        //if (Stage3 && (SensorDirections == null || SensorDirections.Length == 0))
        if (SensorDirections == null || SensorDirections.Length == 0)
        {
            lastValidationError = "SensorDirections array is null or empty in Stage3";
            return false;
        }

        return true;

    }
    private void InitializeBoundaryManager()
    {
        boundaryManager = new UnifiedBoundaryManager(
            envRadius: PIEAS_UAV.EnvironmentRadius,
            warningDist: boundaryWarningDistance,
            criticalDist: boundaryCriticalDistance,
            repForce: boundaryRepulsionForce,
            softBoundaries: useSoftBoundaries,
            repulsiveForces: enableBoundaryForces
        );
    }

    

    // ===== CONSISTENT TARGET REFERENCE =====
    private Transform GetActiveTarget()
    {
        ;
        return CurrentTarget;// Simple - always use currentTarget which is managed by bootstrap/RL logic
    }

    public override void OnEpisodeBegin()
    {
        try
        {
                       
            base.OnEpisodeBegin();
            // Validate reward before caching
            if (float.IsNaN(totalStepReward) || float.IsInfinity(totalStepReward))
            {
                Debug.LogWarning($"{name}: Invalid totalStepReward detected: {totalStepReward}");
                totalStepReward = 0f;
            }
            
            lastCompletedEpisodeReward = totalStepReward;

            // The EndEpisode() inside ExecuteCrash triggers this immediately: stay out, do nothing else
            if (crashEndPending) { crashEndPending = false; return; }

            // Re-enabled at the swarm reset: bring the drone back
            if (IsCrashed) RestoreFromCrash();
            
            // ✅ UPDATE EMA with previous episode's reward at start of new episode
            UpdateEMAReward(lastCompletedEpisodeReward);
            
            totalStepReward = 0f;
            smoothedReward = 0f;

            invalidStateFrames = 0;
            validationFailFrames = 0;
            noTargetFrames = 0;

            // Collision
            hasCollidedThisStep = false;
            hitObstacleThisStep = false;
            justEscapedCollision = false;
            consecutiveCollisionSteps = 0;
            stepsWhenEscaped = 0;
            lastCollisionImpact = 0f;
            lastObstacleImpact = 0f;

            System.Array.Clear(contactDurationBuckets, 0, contactDurationBuckets.Length);
            totalContactsEnded = 0;
            sumContactDuration = 0;

            lastObstacleContactNormal = Vector3.zero;
            haveObstacleContactNormal = false;
            prevRawActionForDecisionDetect = Vector3.zero;
            sumCmdDotNormalWorld = 0.0;
            sumCmdDotNormalLocal = 0.0;
            sumVelDotNormal = 0.0;
            alignSamples = 0;
            sumCmdDotNormalWorldAtDecision = 0.0;
            alignSamplesAtDecision = 0;
            sumTargetDotNormal = 0.0;

            // Velocity
            lowVelocitySteps = 0;
            ramContactActive = false;
            wasOnShell = false;
            arrivalBonusAvailable = true;
            stepsSinceObstacleContact = 1000;
            cbLatchedTargetReward = 0f;
            cbLatchedCollisionReward = 0f;
            cbLatchedFormationReward = 0f;

            // ===== RESET COLLISION PENALTY ACCUMULATORS =====
            proxPenaltyAccum = 0f;
            proxSamples = 0;
            minDSeenThisWindow = float.PositiveInfinity;

            // ===== RESET OBSTACLE COLLISION TRACKING =====
            totalObstacleCollisionsThisEpisode = 0;
            totalObstaclePenaltyThisEpisode = 0f;
            totalSeparationPenaltyThisEpisode = 0f;
            separationPenaltyStepsThisEpisode = 0;
            collisionsWhileHolding = 0;
            collisionsWhileTransit = 0;

            // ===== RESET INTER-AGENT + PATH TRACKING =====
            interAgentCollisionsThisEpisode = 0;
            interAgentWhileHolding = 0;
            interAgentWhileTransit = 0;
            _pairsInsideRadius.Clear();
            pathLengthThisEpisode = 0f;
            pathLengthSinceAssignment = 0f;
            _havePrevPathPos = false;   // first step re-seeds _prevPathPos, so spawn teleport isn't counted
            _haveAssignmentRef = false;

            
            // Force Voronoi assignment FIRST (preferred method)
            // ────────────────────────────────────────────────
            bool assignedByVoronoi = false;

            if (sm != null && sm.voronoiSystem != null)
            {
                // Step 1: Run Voronoi partitioning to compute assignments
                sm.voronoiSystem.VoronoiPartitioning();
                
                // Step 2: Retrieve the assigned target for THIS agent
                int voronoiTargetIndex = sm.voronoiSystem.GetVoronoiTargetForAgent(this);
                
                if (voronoiTargetIndex >= 0 && voronoiTargetIndex < sm.GetTargetCount())
                {
                    Transform voronoiTarget = sm.GetTargetByIndex(voronoiTargetIndex);
                    if (voronoiTarget != null)
                    {
                        SetCurrentTarget(voronoiTarget);
                        CurrentTargetIndex = voronoiTargetIndex;
                        sm.UpdateUAVTargetTracking(this, voronoiTargetIndex);
                        assignedByVoronoi = true;
                        
                        
                    }
                }

                // After partitioning, check if we got assigned
                if (CurrentTarget != null && CurrentTargetIndex >= 0)
                {
                    //Debug.Log($"{name}: Episode begin → Voronoi assigned target {CurrentTargetIndex}");
                }
                else
                {
                    Debug.LogWarning($"{name}: Voronoi ran but did not assign a target (returned {voronoiTargetIndex})");
                }
            }
            else
            {
                Debug.LogWarning($"{name}: Cannot run Voronoi at episode begin - sm or voronoiSystem is null");
            }

            // ═══════════════════════════════════════════════════════════════
            // FALLBACK: If Voronoi didn't assign a target, assign smartly
            // Choose nearest target that isn't overloaded
            // ═══════════════════════════════════════════════════════════════
            if (CurrentTarget == null && sm != null && sm.GetTargetCount() > 0)
            {
                Debug.LogWarning($"{name}: Voronoi failed to assign - using smart nearest fallback");
                
                int idealLoad = Mathf.CeilToInt(sm.allUAVs.Count / (float)sm.GetTargetCount());
                Transform bestTarget = null;
                int bestTargetIndex = -1;
                float bestScore = float.MaxValue;
                
                for (int i = 0; i < sm.GetTargetCount(); i++)
                {
                    Transform target = sm.GetTargetByIndex(i);
                    if (target == null) continue;
                    
                    // Get current load for this target
                    int currentLoad = sm.GetUAVCountForTarget(i);
                    
                    // Skip if overloaded (unless all targets are overloaded)
                    if (currentLoad >= idealLoad * 1.5f && bestTarget != null)
                        continue;
                    
                    // Calculate distance
                    float distance = Vector3.Distance(UAV.position, target.position);
                    
                    // Score: prioritize distance, but penalize overloaded targets
                    float loadPenalty = currentLoad > idealLoad ? (currentLoad - idealLoad) * 10f : 0f;
                    float score = distance + loadPenalty;
                    
                    if (score < bestScore)
                    {
                        bestScore = score;
                        bestTarget = target;
                        bestTargetIndex = i;
                    }
                }
                
                if (bestTarget != null)
                {
                    SetCurrentTarget(bestTarget);
                    CurrentTargetIndex = bestTargetIndex;
                    sm.UpdateUAVTargetTracking(this, bestTargetIndex);
                    lastTargetSelectionTime = Time.time - baseCooldown - 1f;
                    
                    Debug.Log($"{name}: Fallback assigned nearest non-overloaded target {bestTargetIndex} " +
                              $"(dist: {Vector3.Distance(UAV.position, bestTarget.position):F1}m, " +
                              $"load: {sm.GetUAVCountForTarget(bestTargetIndex)}/{idealLoad})");
                }
                else
                {
                    Debug.LogError($"{name}: CRITICAL - Smart fallback failed to find any valid target");
                }
            }

           

            // 3. DISTANCE INITIALIZATION (Avoiding the Denominator Trap)
            
            if (CurrentTarget != null && UAV != null)
            {
                // 1. Capture the true physical distance for delta calculations
                float actualDistance = Vector3.Distance(UAV.position, CurrentTarget.position);
                previousDistance = actualDistance;

                initialSpawnDistance = actualDistance;  // Store spawn distance
                smoothedProgressReward = 0f;  // Reset EMA

                // 2. Compute Spawn Difficulty for TensorBoard analysis
                // This does NOT affect the reward math, only your analytics
                float spawnDifficulty = actualDistance / PROGRESS_REFERENCE_DISTANCE;
                Academy.Instance.StatsRecorder.Add("spawn/difficulty_ratio", spawnDifficulty);

                // Debug log to verify the "Denominator Trap" is avoided
                /*if (enableRewardDebug)
                {
                    Debug.Log($"[{name}] Episode Start: Dist={actualDistance:F1}m, Ratio={spawnDifficulty:F2}");
                }*/
            }

            emaDistanceToCurrent = float.NaN;
            // cachedTargetLoads?.Clear();
            // emaLoadPerTarget?.Clear();
            episodeStartTime = Time.time;
            endedThisStep = false;
            ResetSuccessCounter();

            // Reset state validation first
            isStateValid = false;
            lastValidationError = "";
            hasRequestedRLControl = false;

            hasReachedTarget = false;
            timeToReachTarget = 0f;
            targetReachTime = 0f;
            episodeStartTime = Time.time;
            isWaitingForSwarmReset = false;

            receivedSwarmJackpot = false;
            // Reset individual success tracking
            myHoldCounter = 0;
            hasReportedSuccess = false;
            stepsSinceLeftTarget = 0;
            hasCompletedHoldEver = false;  // or hasCompletedHoldEver

            // ADD THIS DEBUG
            Academy.Instance.StatsRecorder.Add("agent/individual_success", 0f);
            //Debug.Log($"{name}: Episode begin - success flags reset");

            
            // ✅ ADD THIS: Reset velocity tracking
            lastDistanceToTarget = float.MaxValue;  // Reset for new episode

         
            // === CRITICAL: Ensure SwarmManager exists ===
            if (sm == null)
            {
                Debug.LogError($"{name}: SwarmManager is null!");
                EndEpisodeWithLog("swarmmanager_null");
                return;
            }
            
           
            // Clear lingering success if previous episode was terminated
            if (sm.episodeTerminated)
                sm.ClearAgentSuccess(this);
            // === CRITICAL: Refresh Voronoi reference if null ===
            if (voronoiSystem == null && sm != null)
                voronoiSystem = sm.GetComponent<VoronoiTargetAssignment>()
                                ?? FindObjectOfType<VoronoiTargetAssignment>();

            if (voronoiSystem == null)
                Debug.LogWarning($"{name}: Voronoi system not found – will rely on SwarmManager assignment.");

            // ═══════════════════════════════════════════════════════════
            // MODE-DEPENDENT INITIALIZATION
            // ═══════════════════════════════════════════════════════════

            if (useDecentralizedExecution)
            {
                // ───────────────────────────────────────────────────────
                // CTDE MODE: Start with Voronoi assignment, fallback to nearest
                // ───────────────────────────────────────────────────────

                if (sm.GetTargetCount() > 0)
                {
                    int initialIdx = -1;

                    // ✅ Query Voronoi assignment (SwarmManager/first agent already calculated)
                    if (voronoiSystem != null && voronoiSystem.enableVoronoi)
                    {
                        initialIdx = voronoiSystem.GetVoronoiTargetForAgent(this);
                        
                        if (initialIdx >= 0 && initialIdx < sm.GetTargetCount())
                        {
                            //Debug.Log($"<color=cyan>[{name}] CTDE: Using Voronoi initial assignment → Target {initialIdx}</color>");
                        }
                        else
                        {
                            initialIdx = -1; // Invalid assignment
                            Debug.LogWarning($"<color=yellow>[{name}] CTDE: Voronoi returned invalid index ({initialIdx})</color>");
                        }
                    }
                    else
                    {
                        Debug.LogWarning($"<color=yellow>[{name}] CTDE: Voronoi system unavailable (null={voronoiSystem == null}, enabled={voronoiSystem?.enableVoronoi})</color>");
                    }

                    // ✅ Fallback to nearest if Voronoi assignment unavailable
                    if (initialIdx < 0)
                    {
                        initialIdx = FindNearestTargetIndex();
                        //Debug.Log($"<color=orange>[{name}] CTDE: Fallback to nearest target → Target {initialIdx}</color>");
                    }

                    // Apply assignment
                    if (initialIdx >= 0)
                    {
                        Transform initialTarget = sm.GetTargetByIndex(initialIdx);

                        if (initialTarget != null)
                        {
                            SetCurrentTarget(initialTarget);
                            CurrentTargetIndex = initialIdx;

                            // Inform SwarmManager
                            sm.UpdateUAVTarget(this, initialIdx);

                            // Reset cooldown for immediate selection
                            lastTargetSelectionTime = 0f;

                            //Debug.Log($"{name}: [CTDE] Initial target: {initialIdx} at {initialTarget.position}");
                        }
                        else
                        {
                            Debug.LogError($"{name}: [CTDE] Initial target {initialIdx} is null!");
                            //EndEpisodeWithLog("ctde_initial_target_null");
                            return;
                        }
                    }
                    else
                    {
                        Debug.LogError($"{name}: [CTDE] Could not find any valid target!");
                        //EndEpisodeWithLog("ctde_no_valid_target");
                        return;
                    }
                }
                else
                {
                    Debug.LogError($"{name}: [CTDE] No targets available!");
                    //EndEpisodeWithLog("ctde_no_targets");
                    return;
                }
            }
            else
            {
                // ───────────────────────────────────────────────────────
                // CTCE MODE: Query Voronoi assignment (don't recalculate)
                // ───────────────────────────────────────────────────────

                // ✅ Query assignment (SwarmManager already called VoronoiPartitioning())
                int assignedIdx = sm.GetUAVTarget(this);

                if (assignedIdx >= 0 && assignedIdx < sm.GetTargetCount())
                {
                    CurrentTargetIndex = assignedIdx;
                    Transform assignedTarget = sm.GetTargetByIndex(assignedIdx);

                    if (assignedTarget != null)
                    {
                        SetCurrentTarget(assignedTarget);
                        
                        // ✅ ADD: Update SwarmManager tracking
                        sm.UpdateUAVTarget(this, assignedIdx);
                        
                        //Debug.Log($"{name}: [CTCE] Target assigned by Voronoi: {assignedIdx}");
                    }
                    else
                    {
                        Debug.LogError($"{name}: [CTCE] Assigned target {assignedIdx} is null!");
                        EndEpisodeWithLog("ctce_target_null");
                        return;
                    }
                }
                else
                {
                    // ───────────────────────────────────────────────────
                    // FALLBACK: No valid Voronoi assignment
                    // ───────────────────────────────────────────────────

                    Debug.LogWarning($"{name}: [CTCE] No Voronoi assignment, using fallback");

                    if (sm.GetTargetCount() > 0)
                    {
                        int nearestIdx = FindNearestTargetIndex();
                        if (nearestIdx >= 0)
                        {
                            Transform fallbackTarget = sm.GetTargetByIndex(nearestIdx);

                            if (fallbackTarget != null)
                            {
                                sm.AssignUAVToTarget(this, nearestIdx);
                                CurrentTargetIndex = nearestIdx;
                                SetCurrentTarget(fallbackTarget);
                                Debug.Log($"{name}: [CTCE] Fallback assignment to target {nearestIdx}");
                            }
                            else
                            {
                                Debug.LogError($"{name}: [CTCE] Fallback target is null!");
                                EndEpisodeWithLog("ctce_fallback_target_null");
                                return;
                            }
                        }
                        else
                        {
                            Debug.LogError($"{name}: [CTCE] Fallback assignment failed!");
                            EndEpisodeWithLog("ctce_no_valid_targets");
                            return;
                        }
                    }
                    else
                    {
                        Debug.LogError($"{name}: [CTCE] No targets available in scene!");
                        EndEpisodeWithLog("ctce_no_targets");
                        return;
                    }
                }
            }

            // ═══════════════════════════════════════════════════════════
            // FINAL VALIDATION (runs for both modes)
            // ═══════════════════════════════════════════════════════════

            // Validate UAV
            if (UAV == null)
            {
                Debug.LogError($"{name}: UAV is null!");
                EndEpisodeWithLog("uav_null");
                return;
            }

            // Validate CurrentTarget was set
            if (CurrentTarget == null)
            {
                Debug.LogError($"{name}: CurrentTarget is null after assignment!");
                //EndEpisodeWithLog("current_target_null");
                return;
            }

            // Position validation
            //Vector3 safePosition = UAV.position;
            //UAV.position = safePosition;

            // ═══════════════════════════════════════════════════════════
            // PROXIMITY SPAWN CURRICULUM
            // ═══════════════════════════════════════════════════════════
            if (RandomizeInitialPosition)
            {
                // Determine curriculum factor (0.0 to 1.0)
                float spawnFactor = (Academy.IsInitialized && Academy.Instance.EnvironmentParameters != null)
                    ? Academy.Instance.EnvironmentParameters.GetWithDefault("spawn_factor", -1f)
                    : -1f;

                // Fallback: Use ML-Agents CompletedEpisodes property (per-agent counter)
                if (spawnFactor < 0f)
                {
                    spawnFactor = Mathf.Clamp01((float)CompletedEpisodes / 400f); // 400 episodes per agent
                }

                float minRadius = 4.0f;
                float maxRadius = EnvironmentRadius * 0.8f;   // FIXED full range

                bool usedFallback;
                Vector3 safeSpawnPos = GetClearanceValidatedSpawnPos(CurrentTarget.position, minRadius, maxRadius, out usedFallback);

                UAV.position = safeSpawnPos;
                UAV.rotation = Quaternion.Euler(0f, UnityEngine.Random.Range(0f, 360f), 0f);

                initialSpawnDistance = Vector3.Distance(UAV.position, CurrentTarget.position);

                var agentRb = UAV.GetComponent<Rigidbody>();
                if (agentRb != null)
                {
                    agentRb.linearVelocity = Vector3.zero;
                    agentRb.angularVelocity = Vector3.zero;
                }

                // Telemetry: Log fallback rate & true 3D Euclidean distance
                if (Academy.IsInitialized)
                {
                    var stats = Academy.Instance.StatsRecorder;
                    stats.Add("spawn/fallback_rate", usedFallback ? 1f : 0f);
                    stats.Add("spawn/actual_3d_distance", Vector3.Distance(UAV.position, CurrentTarget.position));
                }
            }
            else
            {
                Vector3 safePosition = UAV.position;
                UAV.position = safePosition;
            }




            // Initialize timing
            lastTargetSwitchTime = Time.time;

            // Initialize navigation systems
            InitializeFallbackNavigation();
            ResetProgressTracking();
            // Initialize thrashing tracker to avoid false penalty on first step
            PreviousTargetIndex = CurrentTargetIndex;
            // Mark state as valid
            isStateValid = true;
            if (CurrentTarget != null && UAV != null)
            {
                initialDistanceToTarget = Vector3.Distance(UAV.position, CurrentTarget.position);
                initialDistanceToTarget = Mathf.Max(initialDistanceToTarget, 10f); // Prevent division issues
            }


        }
        catch (System.Exception e)
        {
            Debug.LogError($"{name}: Exception in OnEpisodeBegin: {e.Message}\n{e.StackTrace}");
            isStateValid = false;
            endedThisStep = true;
            EndEpisodeWithLog("exception_in_episode_begin");
        }
    }

    public void SetProgressWeight(float w)
    {
        progressWeight = Mathf.Clamp(w, 0.5f, 6f);   // floor 0.5: never fully kill approach
    }
    public void SetCollectiveWeight(float w)
    {
        collectiveWeight = Mathf.Clamp(w, 0.5f, 6f);
    }

    public void SetVoronoiGuidanceWeight(float w)
    {
        voronoiGuidanceWeight = Mathf.Clamp(w, 0f, 1.5f);
    }
    public void SetIndividualHoldSteps(int steps)
    {
        individualHoldSteps = Mathf.Clamp(steps, 1, 30);
    }
    public void SetAgentSeparationPenaltyScale(float scale)
    {
        agentSeparationPenaltyScale = Mathf.Clamp01(scale);
    }

    /// <summary>
    /// Fix 1: computes this step's inter-agent separation penalty (&lt;= 0). Scans teammates;
    /// for any within minUAVSeparation, adds a penalty that grows as they get closer, scaled by
    /// agentSeparationPenaltyScale (the YAML separation_penalty_scale, 0..1). Returns 0 when the
    /// scale is 0 or no teammate is too close. This is the reward that was MISSING — the scale
    /// variable was previously set but never consumed anywhere.
    /// </summary>
    private float ComputeSeparationPenalty()
    {
        if (agentSeparationPenaltyScale <= 0f) return 0f;
        if (sm == null || sm.allUAVs == null || UAV == null) return 0f;

        float penalty = 0f;
        foreach (var other in sm.allUAVs)
        {
            if (other == null || other == this || other.UAV == null) continue;

            float dist = Vector3.Distance(UAV.position, other.UAV.position);
            if (dist < minUAVSeparation && dist > 0.01f)
            {
                float closeness = 1f - (dist / minUAVSeparation); // 0 at minSep, 1 at contact
                penalty += closeness;
            }
        }

        float raw = -penalty * agentSeparationPenaltyScale;
        return Mathf.Max(raw, -maxSeparationPenaltyPerStep); // bound so a cluster can't dominate
    }
    public void SetObstaclePenaltyScale(float scale)
    {
        obstaclePenaltyScale = Mathf.Clamp01(scale);
    }
    public void SetSwitchCooldown(float baseCD, float minCD, float maxCD)
    {
        baseCooldown = Mathf.Max(0.5f, baseCD);
        minCooldown  = Mathf.Max(0.5f, minCD);
        maxCooldown  = Mathf.Max(baseCD, maxCD);
    }
    private void LogSwarmConfiguration()
    {
        if (sm?.allUAVs == null) return;

        try
        {
            int totalAgents = sm.allUAVs.Count;
            int totalTargets = sm.GetTargetCount();

            //Debug.Log($"=== SWARM CONFIGURATION ===");
            //Debug.Log($"Total UAVs in Swarm: {totalAgents}");
            //Debug.Log($"Total Targets: {totalTargets}");

            if (totalTargets > 0)
            {
                Debug.Log($"UAVs per Target (ideal): {(float)totalAgents / totalTargets:F1}");
            }

            // Check current target assignments with null safety
            var targetCounts = new Dictionary<Transform, int>();
            foreach (var agent in sm.allUAVs)
            {
                if (agent?.CurrentTarget != null)
                {
                    if (!targetCounts.ContainsKey(agent.CurrentTarget))//currentTarget 
                        targetCounts[agent.CurrentTarget] = 0;
                    targetCounts[agent.CurrentTarget]++;
                }
            }

            Debug.Log("Current Target Assignments:");
            int targetIndex = 0;
            foreach (var kvp in targetCounts)
            {
                Debug.Log($"  Target {targetIndex}: {kvp.Value} UAVs assigned");
                targetIndex++;
            }
        }
        catch (System.Exception e)
        {
            Debug.LogWarning($"{name}: Error logging swarm configuration: {e.Message}");
        }
    }
    /*private float CalculateProgressReward()
    {
        if (CurrentTarget == null || UAV == null) return 0f;

        float distance = Vector3.Distance(UAV.position, CurrentTarget.position);
        float distDelta = previousDistance - distance;

        // ✅ FIX: Use actual spawn distance (stored in OnEpisodeBegin)
        float spawnDist = Mathf.Max(initialSpawnDistance, 10f);  // Add this field
        float normalizedDelta = distDelta / spawnDist;

        // ✅ FIX: Exponential scaling → stronger signal when close
        //float proximityScale = Mathf.Exp(-distance / 15f);  // 15m decay
        //float distReward = normalizedDelta * 2.0f * (1f + proximityScale);

        // Improved scaling: baseline + exponential near + long-range incentive
        float proximityScale = 0.35f + 0.65f * Mathf.Exp(-distance / 20f);  // min 0.35, stronger near
        float longRangeBonus = Mathf.Clamp01(1f - distance / 70f) * 0.35f;   // extra when very far
        float scale = proximityScale + longRangeBonus;

        float distReward = normalizedDelta * 2.2f * scale;  // slightly higher base

        // ✅ FIX: Velocity alignment (only reward forward motion)
        if (rb != null && rb.linearVelocity.magnitude > 0.1f)
        {
            Vector3 toTarget = (CurrentTarget.position - UAV.position).normalized;
            float alignment = Vector3.Dot(rb.linearVelocity.normalized, toTarget);
            //distReward += Mathf.Max(0, alignment * 0.15f);  // 0 to +0.15
            float speedNorm = Mathf.Clamp01(rb.linearVelocity.magnitude / 10f);
            distReward += Mathf.Max(0f, alignment * 0.3f * speedNorm);  // up to +0.3 when fast & aligned
            //distReward += Mathf.Max(0f, alignment * 0.3f);  // up to +0.3 when fast & aligned
        }

        // ✅ FIX: Smooth with exponential moving average
        smoothedProgressReward = 0.6f * smoothedProgressReward + 0.4f * distReward;

        previousDistance = distance;
        return Mathf.Clamp(smoothedProgressReward, -0.45f, 0.8f);  // Asymmetric: reward > penalty
    }*/
    private float CalculateProgressReward()
    {
        if (CurrentTarget == null || UAV == null) return 0f;

        float distance = Vector3.Distance(UAV.position, CurrentTarget.position);
        float spawnDist = Mathf.Max(initialSpawnDistance, 10f);

        // ── POTENTIAL-BASED progress (Ng et al.): reward is a function of STATE (closeness),
        //    not of distance-change. Oscillation nets zero; every metre inward pays permanently.
        //    closeness = 1 at the target, 0 at spawn distance, clamped.
        //float closeness = Mathf.Clamp01(1f - distance / spawnDist);

        // Reward reducing distance-to-SHELL, not distance-to-centroid. Zero once inside the shell band.
        float distToShell = Mathf.Max(0f, Vector3.Distance(UAV.position, CurrentTarget.position) - shellRadius);
        float closeness = Mathf.Clamp01(1f - distToShell / Mathf.Max(spawnDist - shellRadius, 1f));

        // Optional convergence-sharpening: reward rises faster as they get very close,
        // so holding tight beats loitering at mid-range. Exponent >1 = steeper near target.
        float shaped = Mathf.Pow(closeness, 1.5f);

        float distReward = shaped;   // in [0,1]; weighting by progressWeight happens at the call site (L3384)

        // Velocity alignment KEPT but de-fanged: small, and only meaningful while still far.
        // Gated by (1 - closeness) so it vanishes near the target — it's an approach nudge,
        // not a hovering/farming income once they've arrived.
        if (rb != null && rb.linearVelocity.magnitude > 0.1f)
        {
            Vector3 toTarget = (CurrentTarget.position - UAV.position).normalized;
            float alignment = Vector3.Dot(rb.linearVelocity.normalized, toTarget);
            float farGate = 1f - closeness;                       // ~1 when far, ~0 at target
            distReward += Mathf.Max(0f, alignment * 0.1f * farGate);
        }

        // Smooth with the existing EMA field (reset logic at L805/L5982 stays valid).
        smoothedProgressReward = 0.6f * smoothedProgressReward + 0.4f * distReward;

        previousDistance = distance;   // keep updated: other code (L1348 etc.) reads this.

        // Symmetric clamp — NO asymmetry. There is no inward-banking exploit to exploit.
        return Mathf.Clamp(smoothedProgressReward, 0f, 1f);
    }

    private float CalculateAngularSeparationReward()
    {
        if (CurrentTarget == null || sm == null) return 0f;
        Vector3 myDir = (transform.position - CurrentTarget.position);
        if (myDir.sqrMagnitude < 0.01f) return 0f;
        myDir.Normalize();

        float minAngleDeg = 180f;
        foreach (var mate in sm.allUAVs)
        {
            if (mate == this || mate == null || mate.CurrentTarget != CurrentTarget) continue; // same-target teammates only
            Vector3 mateDir = (mate.UAV.position - CurrentTarget.position);
            if (mateDir.sqrMagnitude < 0.01f) continue;
            float ang = Vector3.Angle(myDir, mateDir.normalized);
            if (ang < minAngleDeg) minAngleDeg = ang;
        }
        if (minAngleDeg >= 180f) return 0f; // no same-target teammate

        // Reward grows with angular gap to nearest teammate; saturates at the ideal
        // tetrahedral angle (~109.5°) so they don't fight to over-separate.
        float ideal = 109.5f;
        _minPairwiseAngle = minAngleDeg; // for logging
        // Gate by shell proximity: angular spread ONLY pays when near the shell.
        // Prevents farming the angle reward by dispersing far from the target.
        float dist = Vector3.Distance(transform.position, CurrentTarget.position);
        float shellErr = Mathf.Abs(dist - shellRadius);
        float shellGate = Mathf.Clamp01(1f - shellErr / (shellHalfWidth * 6f));  // 1 on shell, 0 by ~4.5m off
        return 0.18f * Mathf.Clamp01(minAngleDeg / ideal) * shellGate;
    }
    /// <summary>
    /// Get distance to nearest teammate
    /// </summary>
    private float GetNearestTeammateDistance()
    {
        float nearest = float.MaxValue;
        if (sm == null) return nearest;
        
        foreach (var uav in sm.allUAVs)
        {
            if (uav == this || uav.UAV == null) continue;
            float d = Vector3.Distance(UAV.position, uav.UAV.position);
            if (d < nearest) nearest = d;
        }
        return nearest;
    }

    /// <summary>
    /// Calculate smart avoidance force based on distance to target
    /// Weaker during transit, stronger near target
    /// </summary>
    /// <summary>
    /// Calculate avoidance force - ANTI-JITTER VERSION
    /// Uses smooth falloff, reduced strength, and weighted averaging
    /// </summary>
    private Vector3 CalculateSmartAvoidanceForce(float distanceToTarget)
    {
        Vector3 avoidanceForce = Vector3.zero;
        if (sm == null || rb == null) return avoidanceForce;
        
        // Reduced strength based on proximity to target
        float avoidanceStrength;
        float avoidanceRadius;
        
        if (distanceToTarget < targetReachRadius)
        {
            // AT TARGET: Moderate avoidance (reduced from 0.4)
            avoidanceStrength = 0.2f;
            avoidanceRadius = minUAVSeparation * 2f;  // Reduced from 2.5
        }
        else if (distanceToTarget < targetReachRadius * 2f)
        {
            // APPROACHING: Light avoidance (reduced from 0.25)
            avoidanceStrength = 0.12f;
            avoidanceRadius = minUAVSeparation * 1.5f;  // Reduced from 2
        }
        else
        {
            // TRANSIT: Minimal avoidance (reduced from 0.15)
            avoidanceStrength = 0.08f;
            avoidanceRadius = hardCollisionRadius * 1.2f;  // Reduced from 1.5
        }
        
        Vector3 totalRepulsion = Vector3.zero;
        float totalWeight = 0f;
        
        foreach (var uav in sm.allUAVs)
        {
            if (uav == this || uav.UAV == null) continue;
            
            Vector3 toOther = uav.UAV.position - UAV.position;
            float dist = toOther.magnitude;
            
            if (dist < avoidanceRadius && dist > 0.1f)
            {
                // SMOOTH cubic falloff (gentler than quadratic)
                float t = 1f - Mathf.Clamp01(dist / avoidanceRadius);
                float falloff = t * t * t;  // Cubic - very gentle at edges
                
                Vector3 repulsion = -toOther.normalized * falloff;
                totalRepulsion += repulsion;
                totalWeight += falloff;
            }
        }
        
        // Weighted average (not sum - prevents amplification)
        if (totalWeight > 0.01f)
        {
            avoidanceForce = (totalRepulsion / totalWeight) * avoidanceStrength;
        }
        
        // Strict clamp (reduced from 0.3 and 0.15)
        float maxForce = (distanceToTarget < targetReachRadius) ? 0.15f : 0.08f;
        if (avoidanceForce.magnitude > maxForce)
        {
            avoidanceForce = avoidanceForce.normalized * maxForce;
        }
        
        return avoidanceForce;
    }

       


    private float GetRecentProgressAverage()
    {
        if (recentProgressDeltas.Count == 0) return 0f;
        float sum = 0f;
        foreach (float d in recentProgressDeltas)
            sum += d;
        return sum / recentProgressDeltas.Count;
    }


    private float GetCachedDistanceToTarget()
    {
        try
        {
            if (!distanceCacheValid || lastCacheFrame != Time.frameCount)
            {

                Transform activeTarget = GetActiveTarget();
                if (activeTarget != null && UAV != null)
                {
                    cachedDistanceToTarget = Vector3.Distance(UAV.position, activeTarget.position);

                    // Safely update base class field if it exists
                    if (HasField("currentDistanceToTarget"))
                    {
                        currentDistanceToTarget = cachedDistanceToTarget;
                    }
                }
                else
                {
                    cachedDistanceToTarget = float.MaxValue;
                }

                distanceCacheValid = true;
                lastCacheFrame = Time.frameCount;
            }

            return cachedDistanceToTarget;
        }
        catch (System.Exception e)
        {
            Debug.LogWarning($"{name}: Error getting cached distance: {e.Message}");
            return float.MaxValue;
        }
    }

    // Call this at the beginning of OnActionReceived to invalidate cache for the new step
    protected override void InvalidateDistanceCache()
    {
        distanceCacheValid = false;
        cachedDistanceToTarget = 0f;
        base.InvalidateDistanceCache();
    }

    protected override void UpdatePreviousDistance()
    {
        if (endedThisStep) return;                 // don’t overwrite after a terminal

        Transform activeTarget = GetActiveTarget(); // ✅ Consistent reference
        if (activeTarget != null && UAV != null)
        {
            previousDistance = Vector3.Distance(UAV.position, CurrentTarget.position);//previousDistanceToTarget, currentTarget.position
            //Debug.Log($"{name} updated distance to {currentTarget.name}: {previousDistanceToTarget}");
        }
        else
        {   // Set to a safe default when target is not assigned yet
            previousDistance = PIEAS_UAV.EnvironmentRadius; //previousDistanceToTarget
            Debug.Log($"{name} no target assigned yet, setting previousDistance to EnvironmentRadius");
        }

        // Keep a reference for the “target switched?” check next step
        lastTarget = CurrentTarget; //currentTarget
    }


    /*private float CalculateInterSwarmSeparationReward()
    {
        if (sm== null || CurrentTarget == null || UAV == null) return 0f;

        try
        {
            // Get agents on different targets (other swarms)
            var otherallUAVs = sm.allUAVs
                .Where(a => a != null && a != this && a.CurrentTarget != CurrentTarget &&
                           a.CurrentTarget != null && a.UAV != null)
                .ToList();

            if (otherallUAVs.Count == 0) return 0f;

            float separationReward = 0f;
            
            float minDistance = float.MaxValue;

            foreach (var otherAgent in otherallUAVs)
            {
                float distance = Vector3.Distance(UAV.position, otherAgent.UAV.position);
                if (distance < minDistance) minDistance = distance;
            }   

            // Ideal separation between different swarms
            float idealSeparation = ClusterRadius * 1.2f;
            

            if (minDistance >= idealSeparation)
            {
                // Good separation between swarms
                separationReward += 0.05f;
            }
            else if (minDistance >= ClusterRadius * 0.8f)
            {
                // Acceptable separation
                //float quality = (distance - minSeparation) / (idealSeparation - minSeparation);
                separationReward += 0.02f;
            }
            else
            {
                // Too close to other swarm - penalty
                float proximity = 1f - (minDistance / ClusterRadius * 0.8f);
                separationReward -= 0.1f* proximity;
            }


            return separationReward;
        }
        catch (System.Exception e)
        {
            Debug.LogWarning($"{name}: Error calculating inter-swarm separation reward: {e.Message}");
            return 0f;
        }
    }*/

    private float CalculateGPSBearingReward()
    {
        Transform activeTarget = GetActiveTarget(); // ✅ Consistent reference
        if (activeTarget == null)
            return 0f;

        // Use fallback navigation if GPS is unavailable
        if (!isGPSAvailable || !currentGPSData.isValid)
        {
            return CalculateFallbackBearingReward();
        }

        try
        {
            float absoluteError = Mathf.Abs(relativeBearing); // 0..180
            float cosError = Mathf.Cos(absoluteError * Mathf.Deg2Rad); // +1 facing, -1 away
            float distanceToTarget = GetCachedDistanceToTarget();

            // Optional distance gating
            if (distanceToTarget < targetReachRadius * 2f)
                return 0f;

            if (float.IsInfinity(distanceToTarget) || float.IsNaN(distanceToTarget))
                return CalculateFallbackBearingReward();

            // Distance-adaptive tolerance
            float precisionFactor = Mathf.Clamp01(100f / Mathf.Max(distanceToTarget, 10f));
            float toleranceBase = Mathf.Lerp(15f, 5f, precisionFactor); // 15° far, 5° close

            // Alignment-based reward
            float bearingReward = 0f;

            if (absoluteError <= toleranceBase * 0.5f) // Excellent alignment
            {
                bearingReward = 1.0f;
            }
            else if (absoluteError <= toleranceBase) // Good alignment
            {
                float normalizedError = (absoluteError - toleranceBase * 0.5f) / (toleranceBase * 0.5f);
                bearingReward = Mathf.Lerp(1.0f, 0.6f, normalizedError);
            }
            else if (absoluteError <= toleranceBase * 2f) // Acceptable
            {
                float normalizedError = (absoluteError - toleranceBase) / toleranceBase;
                bearingReward = Mathf.Lerp(0.6f, 0.2f, normalizedError);
            }
            else if (absoluteError <= 90f) // Poor alignment
            {
                float normalizedError = (absoluteError - toleranceBase * 2f) / (90f - toleranceBase * 2f);
                bearingReward = Mathf.Lerp(0.2f, -0.3f, normalizedError);
            }
            else // Very poor (facing away)
            {
                bearingReward = -0.5f - (absoluteError - 90f) / 90f * 0.5f; // -0.5 to -1.0
            }

            // Accuracy-aware scaling
            float accuracyFactor = Mathf.Clamp01((20f - currentGPSData.horizontalAccuracy) / 17f);
            bearingReward *= (0.5f + 0.5f * accuracyFactor);

            // Add cosine signal as subtle navigation hint
            float cosineSignal = Mathf.Clamp(cosError * accuracyFactor, -0.01f, +0.01f);
            bearingReward += cosineSignal;

            return Mathf.Clamp(bearingReward, -1f, 1f);
        }
        catch (System.Exception e)
        {
            Debug.LogWarning($"{name}: Error calculating GPS bearing reward: {e.Message}");
            return CalculateFallbackBearingReward();
        }
    }



    /*private float CalculateGPSBearingReward()
    {
        Transform activeTarget = GetActiveTarget(); // ✅ Consistent reference
        if (activeTarget == null)
            return 0f;
        // Use fallback navigation if GPS is unavailable
        if (!isGPSAvailable || !currentGPSData.isValid)
        {
            return CalculateFallbackBearingReward();
        }

        try
        {

            // Use relative bearing for reward calculation
            float absoluteError = Mathf.Abs(relativeBearing);
            float distanceToTarget = GetCachedDistanceToTarget();
            float cosError = Mathf.Cos(absoluteError * Mathf.Deg2Rad); // +1 facing, -1 away

            if (distance < targetReachRadius * 2f)
                return 0f;

            if (float.IsInfinity(distanceToTarget) || float.IsNaN(distanceToTarget))
                return CalculateFallbackBearingReward();

            // Distance-adaptive precision requirements
            float precisionFactor = Mathf.Clamp01(100f / Mathf.Max(distanceToTarget, 10f));
            float toleranceBase = Mathf.Lerp(15f, 5f, precisionFactor); // 15° far, 5° close

            // Calculate bearing alignment reward
            float bearingReward = 0f;

            if (absoluteError <= toleranceBase * 0.5f) // Excellent alignment
            {
                bearingReward = 1.0f;
            }
            else if (absoluteError <= toleranceBase) // Good alignment
            {
                float normalizedError = (absoluteError - toleranceBase * 0.5f) / (toleranceBase * 0.5f);
                bearingReward = Mathf.Lerp(1.0f, 0.6f, normalizedError);
            }
            else if (absoluteError <= toleranceBase * 2f) // Acceptable
            {
                float normalizedError = (absoluteError - toleranceBase) / toleranceBase;
                bearingReward = Mathf.Lerp(0.6f, 0.2f, normalizedError);
            }
            else if (absoluteError <= 90f) // Poor alignment
            {
                float normalizedError = (absoluteError - toleranceBase * 2f) / (90f - toleranceBase * 2f);
                bearingReward = Mathf.Lerp(0.2f, -0.3f, normalizedError);
            }
            else // Very poor (facing away)
            {
                bearingReward = -0.5f - (absoluteError - 90f) / 90f * 0.5f; // -0.5 to -1.0

            }
            float accuracyFactor = Mathf.Clamp01((20f - currentGPSData.horizontalAccuracy) / 17f);
            bearingReward *= (0.5f + 0.5f * accuracyFactor);

            return Mathf.Clamp(bearingReward, -0.01f, 0f);//Mathf.Clamp(bearingReward, -1f, 1f)
            
        }

        catch (System.Exception e)
        {
            Debug.LogWarning($"{name}: Error calculating GPS bearing reward: {e.Message}");
            return CalculateFallbackBearingReward();
        }
    }*/
    private float CalculateObstacleAvoidance()
    {
        if (UAV == null || SensorDirections == null) return 0f;
        if (SensorDirections == null || SensorDirections.Length == 0) return 0f;

        try
        {
            float[] sensorData = GetSensorData(SensorRange);
            if (sensorData == null || sensorData.Length == 0) return 0f;
            if (sensorData.Length != SensorDirections.Length) return 0f;

            // Find minimum obstacle distance
            float minObstacleDistance = float.MaxValue;
            int obstacleCount = 0;

            for (int i = 0; i < sensorData.Length; i++)
            {
                if (sensorData[i] > 0.01f)
                {
                    float obstacleDistance = SensorRange * (1f - sensorData[i]);
                    minObstacleDistance = Mathf.Min(minObstacleDistance, obstacleDistance);
                    obstacleCount++;
                }
            }

            // ✅ No obstacles = neutral (don't reward open space!)
            if (obstacleCount == 0) return 0f;

            // ✅ Safe distance = neutral
            if (minObstacleDistance >= UAVSize * 1.2f) return 0f;

            // ✅ Danger zone = penalty
            float proximity = 1f - (minObstacleDistance / (UAVSize * 1.2f));
            float penalty = -0.08f * proximity;

            // ═══════════════════════════════════════════════════════════════
            // ✅ CONTEXT AWARE: Reduce penalty if moving toward target
            // ═══════════════════════════════════════════════════════════════

            if (CurrentTarget != null && rb != null && rb.linearVelocity.magnitude > 0.1f)
            {
                Vector3 toTarget = (CurrentTarget.position - UAV.position).normalized;
                float alignment = Vector3.Dot(rb.linearVelocity.normalized, toTarget);

                if (alignment > 0.3f)
                {
                    penalty *= 0.4f;  // Reduce but do not remove
                }
            }

            return Mathf.Clamp(penalty, -0.2f, 0f);
        }
        catch (System.Exception e)
        {
            Debug.LogWarning($"{name}: Obstacle calculation failed - {e.Message}");
            return 0f;
        }
    }


    // Optimized obstacle avoidance reward
    /*private float CalculateObstacleAvoidance()
    {
        //if (!Stage3 || UAV == null || SensorDirections == null) return 0f;
        if (UAV == null || SensorDirections == null) return 0f;
        // Enhanced null safety for sensor arrays
        if (SensorDirections == null || SensorDirections.Length == 0)
        {
            Debug.LogWarning($"{name}: SensorDirections array is null or empty in Stage3");
            return 0f;
        }

        try
        {
            float[] sensorData = GetSensorData(SensorRange);
            if (sensorData == null || sensorData.Length == 0)
            {
                Debug.LogWarning($"{name}: GetSensorData returned null or empty array");
                return 0f;
            }

            // Ensure sensor data matches sensor directions
            if (sensorData.Length != SensorDirections.Length)
            {
                Debug.LogWarning($"{name}: Sensor data length mismatch: {sensorData.Length} vs {SensorDirections.Length}");
                return 0f;
            }


            // Calculate minimum obstacle distance
            float minObstacleDistance = float.MaxValue;
            float avgObstacleProximity = 0f;
            int obstacleCount = 0;

            for (int i = 0; i < sensorData.Length; i++)
            {
                if (sensorData[i] > 0.01f) // Obstacle detected
                {
                    float obstacleDistance = SensorRange * (1f - sensorData[i]);
                    minObstacleDistance = Mathf.Min(minObstacleDistance, obstacleDistance);
                    avgObstacleProximity += sensorData[i];
                    obstacleCount++;
                }
            }

            if (obstacleCount == 0) return 0.15f; // Small reward for clear space

            avgObstacleProximity /= obstacleCount;

            // Reward for maintaining safe distance from obstacles
            float safeDistanceReward = 0f;
            
            // RELAXED THRESHOLDS:
            // UAVSize is likely ~1.0. 
            // Old: >3.0 (Safe), >2.0 (OK), >1.5 (Neutral), <1.5 (Danger)
            // New: >2.5 (Safe), >1.5 (OK), >1.2 (Neutral), <1.2 (Danger)
            
            if (minObstacleDistance > UAVSize * 2.5f) 
            {
                safeDistanceReward = 0.15f; // Very safe
            }
            else if (minObstacleDistance > UAVSize * 1.5f)  
            {
                safeDistanceReward = 0.08f;  // Safe
            }
            else if (minObstacleDistance > UAVSize * 1.2f) 
            {
                safeDistanceReward = 0.0f;  // Caution (neutral) - closer allowed
            }
            else  // <1.2m (Collision imminent)
            {
                // Danger zone
                float proximity = 1f - (minObstacleDistance / (UAVSize * 1.2f));
                safeDistanceReward = -0.1f * proximity; 
            }

            // Penalty for high average proximity (surrounded by obstacles)
            float obstacleProximityPenalty = -avgObstacleProximity * 0.05f;

            return Mathf.Clamp(safeDistanceReward + obstacleProximityPenalty, -0.1f, 0.15f);
        }
        catch (System.Exception e)
        {
            Debug.LogWarning($"{name}: Obstacle avoidance calculation failed - {e.Message}");
            return 0f;
        }
    }*/


    public override void CollectObservations(VectorSensor sensor)
    {
        var behaviorParams = GetComponent<Unity.MLAgents.Policies.BehaviorParameters>();

        // Prevent empty observations after episode end — stops "0 observations" warnings
        if (Academy.Instance.IsCommunicatorOn && !gameObject.activeInHierarchy)
        {
           
            
            if (behaviorParams != null)
            {
                int totalSize = behaviorParams.BrainParameters.VectorObservationSize;
                for (int i = 0; i < totalSize; i++)
                    sensor.AddObservation(0f);
            }
            return;

        }
                
        base.CollectObservations(sensor);
        
                
        //int expectedObservations = behaviorParams.BrainParameters.VectorObservationSize;

        const int CHILD_OBSERVATIONS = 80; // Updated: 72 + 8 directional obstacle obs  86 ,87,76
        // Safety check: if SwarmManager or target is missing
        if (sm == null || CurrentTarget == null || UAV == null)
        
        {
            //for (int i = 0; i < 69; i++)
            for (int i = 0; i < CHILD_OBSERVATIONS; i++)
            {
                sensor.AddObservation(0f);
                
            }
            return;
        }

        // Get mode from ExecutionModeManager (or use local flag)
        bool isCTDE = useDecentralizedExecution;

        // ═══════════════════════════════════════════════════════════════
        // SECTION 1: LOCAL OBSERVATIONS (30 obs) - Always Active
        // ═══════════════════════════════════════════════════════════════
        // These are agent-centric, available in both training AND deployment

        Vector3 toTarget = CurrentTarget.position - UAV.position;
        float distanceToTarget = toTarget.magnitude;
        Vector3 directionToTarget = distanceToTarget > 0.01f ? toTarget.normalized : Vector3.zero;


        // 1. Direction to MY assigned target (3 values) - THE KEY OBSERVATION!
        sensor.AddObservation(directionToTarget);  // x, y, z normalized

        // 2. Distance to MY assigned target (1 value)
        sensor.AddObservation(Mathf.Clamp01(distanceToTarget / EnvironmentRadius));  // normalized 0-1

        // ═══════════════════════════════════════════════════════════════
        // ✅ ADD THIS: Alignment observation (how well am I facing target?)
        // ═══════════════════════════════════════════════════════════════
        float alignment = Vector3.Dot(UAV.forward, directionToTarget);
        sensor.AddObservation(alignment);  // Range: -1 (facing away) to +1 (facing target)

        // Also useful: Velocity alignment (am I MOVING toward target?)
        if (rb != null && rb.linearVelocity.magnitude > 0.1f)
        {
            float velocityAlignment = Vector3.Dot(rb.linearVelocity.normalized, directionToTarget);
            sensor.AddObservation(velocityAlignment);  // Range: -1 to +1
        }
        else
        {
            sensor.AddObservation(0f);
        }

        // === ALTITUDE OBSERVATIONS ===

        // 1. Agent's altitude (normalized to max)
        float myAltitude = UAV.position.y / maxAltitude;
        sensor.AddObservation(myAltitude);

        // 2. Target's altitude (normalized to max)
        float targetAltitude = CurrentTarget.position.y / maxAltitude;
        sensor.AddObservation(targetAltitude);

        // 3. Altitude difference
        float altitudeDiff = (CurrentTarget.position.y - UAV.position.y) / maxAltitude;
        sensor.AddObservation(Mathf.Clamp(altitudeDiff, -1f, 1f));

        // 4. Distance from preferred altitude
        float altitudeFromIdeal = Mathf.Abs(UAV.position.y - preferredAltitude) / maxAltitude;
        sensor.AddObservation(altitudeFromIdeal);

        // === TARGET SENSOR DATA (GPS/IMU from MovingTargetWithSensors) ===
        var sensorTarget = CurrentTarget.GetComponent<MovingTargetWithSensors>();
        if (sensorTarget != null)
        {
            // Target has sensors - use GPS/IMU data for realistic tracking
            GPSData targetGPS = sensorTarget.GetTargetGPSData();
            // Vector3 targetVelocity = sensorTarget.GetTargetVelocity();
            // Onboard target sensing: velocity only when the target is within my sensor range
            bool targetSensed = !usePartialObservability || distanceToTarget <= targetSensorRange;
            Vector3 targetVelocity = targetSensed ? sensorTarget.GetTargetVelocity() : Vector3.zero;
            // ✅ NEW: Get target destination
            Vector3 targetDestination = sensorTarget.GetTargetDestination();
            

            if (targetGPS.isValid)
            {
                // Add target GPS coordinates as observations
                //sensor.AddObservation((float)targetGPS.latitude / 90f);   // Normalize latitude
                //sensor.AddObservation((float)targetGPS.longitude / 180f); // Normalize longitude
                
                // Target GPS as a local offset in meters, normalized (same 2 slots as lat/lon)
                Vector3 tgtLocal = GPSCoordinates.GPSToUnityPosition(
                    targetGPS.latitude, targetGPS.longitude, targetGPS.altitude, gpsSensor.OriginGPS);
                sensor.AddObservation(tgtLocal.x / EnvironmentRadius);
                sensor.AddObservation(tgtLocal.z / EnvironmentRadius);

                sensor.AddObservation(targetGPS.horizontalAccuracy / 20f); // Accuracy
                sensor.AddObservation(1f); // GPS valid flag
            }
            else
            {
                // GPS invalid - pad with zeros
                sensor.AddObservation(0f);
                sensor.AddObservation(0f);
                sensor.AddObservation(0f);
                sensor.AddObservation(0f);
            }

            // Add target velocity observations (helps predict movement) -normalized
            
            sensor.AddObservation(Mathf.Clamp(targetVelocity.x / 10f, -1f, 1f));
            sensor.AddObservation(Mathf.Clamp(targetVelocity.y / 10f, -1f, 1f));
            sensor.AddObservation(Mathf.Clamp(targetVelocity.z / 10f, -1f, 1f));

            // sensor.AddObservation(1f); // ✅ ADDED: Sensor available flag  // Obs 10
             sensor.AddObservation(targetSensed ? 1f : 0f); // 1 = target within onboard sensor range

            //TARGET RELATIVE VELOCITY   -normalized
            // Vector3 relativeVelocity = targetVelocity - rb.linearVelocity;
             Vector3 relativeVelocity = targetSensed ? targetVelocity - rb.linearVelocity : Vector3.zero;
            sensor.AddObservation(Mathf.Clamp(relativeVelocity.x / 10f, -1f, 1f));
            sensor.AddObservation(Mathf.Clamp(relativeVelocity.y / 10f, -1f, 1f));
            sensor.AddObservation(Mathf.Clamp(relativeVelocity.z / 10f, -1f, 1f));

            // AGENT Relative velocity (closing speed)
            //Vector3 relativeVelocity = targetVelocity - rb.linearVelocity;
            float closingSpeed = Vector3.Dot(relativeVelocity, directionToTarget);
            sensor.AddObservation(Mathf.Clamp(closingSpeed / velocidadMax, -1f, 1f));  // Obs 14

            // ============================================================================
            // ✅ NEW: TARGET DESTINATION OBSERVATIONS (4 new observations)
            // ============================================================================
            /*Vector3 relativeDestination = targetDestination - UAV.position;
            sensor.AddObservation(relativeDestination.normalized);  // Direction (3 values: x, y, z)
            sensor.AddObservation(relativeDestination.magnitude / PIEAS_UAV.EnvironmentRadius);  // Distance (1 value)*/

            // ============================================================================
            // PREDICTED TARGET POSITION (constant-velocity, 4 obs) — replaces destination
            // ============================================================================
            const float predictionHorizon = 3f;   // seconds ahead
            Vector3 predicted = CurrentTarget.position + targetVelocity * predictionHorizon;
            Vector3 relativePrediction = predicted - UAV.position;
            sensor.AddObservation(relativePrediction.normalized);                                // Direction (3)
            sensor.AddObservation(relativePrediction.magnitude / PIEAS_UAV.EnvironmentRadius);   // Distance (1)



        }
        else
        {   // Target doesn't have sensors - pad with zeros 
            for (int i = 0; i < 16; i++) sensor.AddObservation(0f);   //12
        }

        // --- 1.3 AGENT SUCCESS STATE (4 obs) ---
        isAtTarget = distanceToTarget < targetReachRadius;
        bool hasCompletedHold = sm.HasAgentCompletedHold(this);
        bool isInGrace = sm.IsAgentInGracePeriod(this);

        sensor.AddObservation(isAtTarget ? 1f : 0f);  // Obs 15
        sensor.AddObservation(hasCompletedHold ? 1f : 0f);  // Obs 16
        sensor.AddObservation(isInGrace ? 1f : 0f);  // Obs 17
        sensor.AddObservation(Mathf.Clamp01(myHoldCounter / (float)individualHoldSteps));  // Obs 18

        // --- 1.6 OBSTACLE AWARENESS (3 obs) ---
        float minObstacleDist = 1f;
        float avgObstacleDist = 1f;
        float obstacleDirection = 0f;

        

        if (SensorDirections != null && SensorDirections.Length > 0)
        {
            float[] sensorData = GetSensorData(SensorRange);
            if (sensorData != null && sensorData.Length > 0)
            {
                minObstacleDist = 1f - sensorData.Max();
                avgObstacleDist = 1f - sensorData.Average();

                // Find direction of nearest obstacle
                int maxIdx = System.Array.IndexOf(sensorData, sensorData.Max());
                if (maxIdx >= 0 && maxIdx < SensorDirections.Length)
                {
                    obstacleDirection = maxIdx / (float)SensorDirections.Length;
                }
            }
        }

        sensor.AddObservation(Mathf.Clamp01(minObstacleDist));  // Obs 28
        sensor.AddObservation(Mathf.Clamp01(avgObstacleDist));  // Obs 29
        sensor.AddObservation(Mathf.Clamp01(obstacleDirection));  // Obs 30

        // ═══════════════════════════════════════════════════════════════
        // ✅ NEW: DIRECTIONAL OBSTACLE OBSERVATIONS (8 obs)   changes to 16
        // Replaces weak aggregate system with per-direction awareness
        // Enables agents to "see" escape routes when trapped
        // ═══════════════════════════════════════════════════════════════
        
        const int NUM_OBSTACLE_RAYS = 24;                 // was 8
        const float OBSTACLE_RAY_RANGE = 15f;             // was 10f
        float rayAngleStep = 360f / NUM_OBSTACLE_RAYS;    // 15°

        for (int i = 0; i < NUM_OBSTACLE_RAYS; i++)
        {
            float angle = i * rayAngleStep;
            Vector3 dir = Quaternion.Euler(0, angle, 0) * Vector3.forward;
            Vector3 worldDir = UAV.TransformDirection(dir);

            RaycastHit hit;
            float obstacleDistance;
            if (Physics.Raycast(UAV.position, worldDir, out hit, OBSTACLE_RAY_RANGE, ObstacleLayer))
                obstacleDistance = hit.distance / OBSTACLE_RAY_RANGE;   // normalized 0-1
            else
                obstacleDistance = 1f;

            sensor.AddObservation(obstacleDistance);
        }
        
        /*for (int i = 0; i < 8; i++)
        {
            float angle = i * 45f; // 0°, 45°, 90°, 135°, 180°, 225°, 270°, 315°
            Vector3 dir = Quaternion.Euler(0, angle, 0) * Vector3.forward;
            
            // Transform to world space
            Vector3 worldDir = UAV.TransformDirection(dir);
            
            RaycastHit hit;
            float obstacleDistance;
            
            if (Physics.Raycast(UAV.position, worldDir, out hit, 10f, ObstacleLayer))
            {
                obstacleDistance = hit.distance / 10f; // Normalized to [0, 1]
            }
            else
            {
                obstacleDistance = 1f; // Clear path
            }
            
            sensor.AddObservation(obstacleDistance); // Obs 31-38
        }*/

        // === LOCAL SWARM COORDINATION OBSERVATIONS === LOCAL NEIGHBORHOOD

        /*var nearbyUAVs = sm.allUAVs
            .Where(u => u != null && u != this && u.UAV != null)
            .Where(u => Vector3.Distance(UAV.position, u.UAV.position) <= uavSensorRange)
            .ToList();*/
        var nearbyUAVs = sm.allUAVs
        .Where(u => u != null &&
                    u != this &&
                    u.UAV != null &&
                    Vector3.Distance(UAV.position, u.UAV.position) <= uavSensorRange)
        .ToList();

        //float avgTeammateDistance = CalculateAverageTeammateDistance() / PIEAS_UAV.EnvironmentRadius;
        int nearbyCount = nearbyUAVs.Count;
        float avgTeammateDistance = 0f;
        float minTeammateDistance = 1f;
        Vector3 avgDirectionToTeammates = Vector3.zero;
        nearestTeammateRelAlt = 0f;

        if (nearbyCount > 0)
        {
            avgTeammateDistance = nearbyUAVs.Average(u =>
                Vector3.Distance(UAV.position, u.UAV.position))
                / PIEAS_UAV.EnvironmentRadius;

            minTeammateDistance = nearbyUAVs.Min(u =>
                Vector3.Distance(UAV.position, u.UAV.position))
                / PIEAS_UAV.EnvironmentRadius;

            foreach (var uav in nearbyUAVs)
            {
                avgDirectionToTeammates +=
                    (uav.UAV.position - UAV.position).normalized;
            }

            avgDirectionToTeammates =
                avgDirectionToTeammates.normalized;

            // Find nearest teammate assigned to the SAME target
            var nearestMate = nearbyUAVs
                .Where(u =>
                {
                    if (u == null || u.UAV == null)
                        return false;

                    var learner = u.GetComponent<PIEAS_UAV_LEARNER>();

                    return learner != null &&
                        learner.CurrentTargetIndex == CurrentTargetIndex;
                })
                .OrderBy(u =>
                    Vector3.Distance(UAV.position, u.UAV.position))
                .FirstOrDefault();

            // Signed relative altitude
            // + = I am above the nearest same-target teammate
            // - = I am below
            // 0 = no same-target teammate nearby
            if (nearestMate != null)
            {
                nearestTeammateRelAlt = Mathf.Clamp(
                    (UAV.position.y - nearestMate.UAV.position.y)
                    / maxAltitude,
                    -1f,
                    1f);
            }
        }
        else
        {
            avgTeammateDistance = 0f;
            minTeammateDistance = 0f;
            avgDirectionToTeammates = Vector3.zero;
            nearestTeammateRelAlt = 0f;
        }

        /*if (nearbyCount > 0)
        {
            avgTeammateDistance = nearbyUAVs.Average(u =>
                Vector3.Distance(UAV.position, u.UAV.position)) / PIEAS_UAV.EnvironmentRadius;
            minTeammateDistance = nearbyUAVs.Min(u =>
                Vector3.Distance(UAV.position, u.UAV.position)) / PIEAS_UAV.EnvironmentRadius;

            foreach (var uav in nearbyUAVs)
            {
                avgDirectionToTeammates += (uav.UAV.position - UAV.position).normalized;
            }
            avgDirectionToTeammates = avgDirectionToTeammates.normalized;

            // Nearest teammate by 3D distance = the likely collision partner during holding.
            var nearestMate = nearbyUAVs
                .OrderBy(u => Vector3.Distance(UAV.position, u.UAV.position))
                .First();
            // Signed: + = I am above nearest teammate, - = I am below. Normalized by band, clamped.
            nearestTeammateRelAlt = Mathf.Clamp(
                (UAV.position.y - nearestMate.UAV.position.y) / maxAltitude, -1f, 1f);
        }*/
        sensor.AddObservation(Mathf.Clamp01(nearbyCount / 5f));  // Obs 22
        sensor.AddObservation(Mathf.Clamp01(avgTeammateDistance));  // Obs 23
        sensor.AddObservation(Mathf.Clamp01(minTeammateDistance));  // Obs 24
        sensor.AddObservation(avgDirectionToTeammates.x);  // Obs 25
        sensor.AddObservation(avgDirectionToTeammates.y);  // Obs 26
        sensor.AddObservation(avgDirectionToTeammates.z);  // Obs 27
        sensor.AddObservation(nearestTeammateRelAlt);       // Obs 28 — signed rel altitude of nearest teammate
        // ═══════════════════════════════════════════════════════════════
        // SECTION 2: GLOBAL OBSERVATIONS (15 obs) - Training Aid
        // ═══════════════════════════════════════════════════════════════
        // These help during CENTRALIZED TRAINING (both CTDE and CTCE)
        // For pure decentralized deployment, set isTrainingMode = false

        bool isTrainingMode = true;  // Set FALSE for deployment without global info
        //bool isTraining = Academy.Instance.IsCommunicatorOn;
        
        // --- 2.1 SWARM COVERAGE STATE (5 obs) ---
        /*float coverageEntropy = isTrainingMode ? sm.GetCoverageEntropy() : 0f;
        float loadBalance = isTrainingMode ? sm.GetLoadBalanceScore() : 0f;
        float avgProgress = isTrainingMode ? sm.GetAverageProgressToTargets() : 0f;
        int emptyTargets = isTrainingMode ? sm.GetEmptyTargetCountSafe() : 0;
        float coverageRatio = isTrainingMode ?
            1f - (float)emptyTargets / Mathf.Max(1, sm.GetTargetCount()) : 0f;

        sensor.AddObservation(Mathf.Clamp01(coverageEntropy));  // Obs 31
        sensor.AddObservation(Mathf.Clamp01(loadBalance));  // Obs 32
        sensor.AddObservation(Mathf.Clamp01(avgProgress));  // Obs 33
        sensor.AddObservation(Mathf.Clamp01(coverageRatio));  // Obs 34
        sensor.AddObservation(Mathf.Clamp01(emptyTargets / (float)sm.GetTargetCount()));  // Obs 35

        // --- 2.2 SWARM SUCCESS STATE (4 obs) ---
        float swarmSuccessRate = isTrainingMode ?
            (float)sm.GetSuccessfulAgentCount() / Mathf.Max(1, sm.allUAVs.Count) : 0f;
        float swarmHoldProgress = isTrainingMode ?
            Mathf.Clamp01(sm.swarmholdCounter / sm.holdSteps) : 0f;
        int agentsAtTarget = isTrainingMode ? sm.GetAgentsAtTargetCount() : 0;
        float atTargetRatio = isTrainingMode ?
            (float)agentsAtTarget / Mathf.Max(1, sm.allUAVs.Count) : 0f;

        sensor.AddObservation(Mathf.Clamp01(swarmSuccessRate));  // Obs 36
        sensor.AddObservation(swarmHoldProgress);  // Obs 37
        sensor.AddObservation(Mathf.Clamp01(atTargetRatio));  // Obs 38
        sensor.AddObservation(sm.collectiveSuccessAwarded ? 1f : 0f);  // Obs 39

        // --- 2.3 MY TARGET LOAD (3 obs) ---
        int myTargetLoad = isTrainingMode ? sm.GetUAVCountForTarget(CurrentTargetIndex) : 0;
        int idealLoad = Mathf.CeilToInt(sm.allUAVs.Count / (float)Mathf.Max(1, sm.GetTargetCount()));
        float loadRatio = isTrainingMode ? myTargetLoad / (float)Mathf.Max(1, idealLoad) : 0f;
        bool isOverloaded = myTargetLoad > idealLoad;
        bool isUnderloaded = myTargetLoad < idealLoad;

        sensor.AddObservation(Mathf.Clamp01(loadRatio));  // Obs 40
        sensor.AddObservation(isOverloaded ? 1f : 0f);  // Obs 41
        sensor.AddObservation(isUnderloaded ? 1f : 0f);  // Obs 42

        // --- 2.4 TIME/EPISODE STATE (3 obs) ---
        float episodeProgress = isTrainingMode ?
            Mathf.Clamp01(sm.swarmStepCounter / (float)sm.swarmEpisodeLength) : 0f;
        float timeSinceStart = isTrainingMode ?
            Mathf.Clamp01((Time.time - sm.episodeStartTime) / 60f) : 0f;  // Normalized to 60s
        float timeSinceSwitch = Mathf.Clamp01((Time.time - lastTargetSwitchTime) / 10f);

        sensor.AddObservation(episodeProgress);  // Obs 43
        sensor.AddObservation(timeSinceStart);  // Obs 44
        sensor.AddObservation(timeSinceSwitch);  // Obs 45*/

        // ═══════════════════════════════════════════════════════════════
        // SECTION 3: VORONOI GUIDANCE (12 obs) - CTDE Enhancement
        // ═══════════════════════════════════════════════════════════════
        // Active in CTDE mode to guide decentralized target selection
        // Zeroed in CTCE mode (centralized assignment, no guidance needed)

        /*if (isCTDE && voronoiSystem != null)
        {
            int voronoiTarget = voronoiSystem.GetVoronoiTargetForAgent(this);
            int currentTarget = CurrentTargetIndex;

            // --- 3.1 VORONOI RECOMMENDATION (4 obs) ---
            bool voronoiAgreesWithCurrent = (voronoiTarget == currentTarget);
            bool voronoiSuggestingSwitch = (voronoiTarget >= 0 && voronoiTarget != currentTarget);

            sensor.AddObservation(voronoiAgreesWithCurrent ? 1f : 0f);  // Obs 46
            sensor.AddObservation(voronoiSuggestingSwitch ? 1f : 0f);  // Obs 47
            sensor.AddObservation(Mathf.Clamp01(voronoiTarget / (float)Mathf.Max(1, sm.GetTargetCount())));  // Obs 48
            sensor.AddObservation(Mathf.Clamp01(currentTarget / (float)Mathf.Max(1, sm.GetTargetCount())));  // Obs 49

            // --- 3.2 VORONOI TARGET DETAILS (5 obs) ---
            if (voronoiTarget >= 0 && voronoiTarget < sm.GetTargetCount())
            {
                Transform voronoiTargetTransform = sm.GetTargetByIndex(voronoiTarget);
                if (voronoiTargetTransform != null)
                {
                    // Distance to Voronoi target
                    float distToVoronoi = Vector3.Distance(UAV.position, voronoiTargetTransform.position);
                    sensor.AddObservation(Mathf.Clamp01(distToVoronoi / PIEAS_UAV.EnvironmentRadius));  // Obs 50

                    // Direction to Voronoi target
                    Vector3 dirToVoronoi = (voronoiTargetTransform.position - UAV.position).normalized;
                    sensor.AddObservation(dirToVoronoi.x);  // Obs 51
                    sensor.AddObservation(dirToVoronoi.y);  // Obs 52
                    sensor.AddObservation(dirToVoronoi.z);  // Obs 53

                    // Load on Voronoi target
                    int voronoiLoad = sm.GetUAVCountForTarget(voronoiTarget);
                    sensor.AddObservation(Mathf.Clamp01(voronoiLoad / (float)Mathf.Max(1, idealLoad)));  // Obs 54
                }
                else
                {
                    for (int i = 0; i < 5; i++) sensor.AddObservation(0f);  // Obs 50-54
                }
            }
            else
            {
                for (int i = 0; i < 5; i++) sensor.AddObservation(0f);  // Obs 50-54
            }

            // --- 3.3 SWITCH BENEFIT (3 obs) ---
            float switchBenefit = 0f;
            float distanceImprovement = 0f;
            float loadImprovement = 0f;

            if (voronoiSuggestingSwitch && voronoiTarget >= 0)
            {
                Transform suggestedTarget = sm.GetTargetByIndex(voronoiTarget);
                if (suggestedTarget != null)
                {
                    float currentDist = Vector3.Distance(UAV.position, CurrentTarget.position);
                    float suggestedDist = Vector3.Distance(UAV.position, suggestedTarget.position);
                    distanceImprovement = (currentDist - suggestedDist) / PIEAS_UAV.EnvironmentRadius;

                    int currentLoad = sm.GetUAVCountForTarget(currentTarget);
                    int suggestedLoad = sm.GetUAVCountForTarget(voronoiTarget);
                    loadImprovement = (currentLoad - suggestedLoad) / (float)Mathf.Max(1, idealLoad);

                    switchBenefit = Mathf.Clamp01((distanceImprovement + loadImprovement) / 2f);
                }
            }

            sensor.AddObservation(Mathf.Clamp(distanceImprovement, -1f, 1f));  // Obs 55
            sensor.AddObservation(Mathf.Clamp(loadImprovement, -1f, 1f));  // Obs 56
            sensor.AddObservation(Mathf.Clamp01(switchBenefit));  // Obs 57
        }
        else
        {
            // CTCE mode - zero Voronoi guidance (12 obs)
            for (int i = 0; i < 12; i++) sensor.AddObservation(0f);  // Obs 46-57
        }*/

        // ═══════════════════════════════════════════════════════════════
        // SECTION 4: TARGET SELECTION SUPPORT (12 obs) - CTDE Action Aid
        // ═══════════════════════════════════════════════════════════════
        // Observations to help agent's discrete target selection action
        // Only active in CTDE mode

        /*if (isCTDE)
        {
            int targetCount = sm.GetTargetCount();
            int maxTargetsToObserve = 4;  // Support up to 4 targets

            for (int t = 0; t < maxTargetsToObserve; t++)
            {
                if (t < targetCount)
                {
                    Transform target = sm.GetTargetByIndex(t);
                    if (target != null)
                    {
                        // Distance to this target (normalized)
                        float dist = Vector3.Distance(UAV.position, target.position);
                        sensor.AddObservation(Mathf.Clamp01(dist / PIEAS_UAV.EnvironmentRadius));

                        // Load on this target (normalized)
                        int load = sm.GetUAVCountForTarget(t);
                        int idealLoad = Mathf.CeilToInt(sm.allUAVs.Count / (float)Mathf.Max(1, sm.GetTargetCount()));
                        sensor.AddObservation(Mathf.Clamp01(load / (float)Mathf.Max(1, idealLoad * 2)));

                        // Is this my current target?
                        sensor.AddObservation(t == CurrentTargetIndex ? 1f : 0f);
                    }
                    else
                    {
                        sensor.AddObservation(1f);  // Max distance
                        sensor.AddObservation(0f);  // No load
                        sensor.AddObservation(0f);  // Not current
                    }
                }
                else
                {
                    // Padding for missing targets
                    sensor.AddObservation(1f);  // Max distance
                    sensor.AddObservation(0f);  // No load
                    sensor.AddObservation(0f);  // Not current
                }
            }
            // Total: 4 targets × 3 obs = 12 obs (Obs 58-69)
        }
        else
        {
            // CTCE mode - zero target selection obs (12 obs)
            for (int i = 0; i < 12; i++) sensor.AddObservation(0f);  // Obs 58-69
        }*/
        if (isCTDE)
        {
            int targetCount = sm.GetTargetCount();
            int maxTargetsToObserve = 4;
          //int voroRec = voronoiSystem != null ? voronoiSystem.GetVoronoiTargetForAgent(this) : -1;

            for (int t = 0; t < maxTargetsToObserve; t++)
            {
                Transform target = (t < targetCount) ? sm.GetTargetByIndex(t) : null;
                if (target != null)
                {
                    float dist = Vector3.Distance(UAV.position, target.position);
                    sensor.AddObservation(Mathf.Clamp01(dist / PIEAS_UAV.EnvironmentRadius));   // distance

                    int load = sm.GetUAVCountForTarget(t);
                    int idealLoad = Mathf.CeilToInt(sm.allUAVs.Count / (float)Mathf.Max(1, targetCount));
                    sensor.AddObservation(Mathf.Clamp01(load / (float)Mathf.Max(1, idealLoad * 2))); // load

                    if (t == 0)
                    {
                        sensor.AddObservation(Mathf.Clamp01((CurrentTargetIndex + 1) / (float)Mathf.Max(1, maxTargetsToObserve)));
                    }
                    //sor.AddObservation(t == voroRec ? 1f : 0f);   
                    sensor.AddObservation(0f);                                  // DWV not observed (training-only teacher)

                }
                else
                {
                    sensor.AddObservation(1f);  // max distance
                    sensor.AddObservation(0f);  // no load
                    if (t == 0)
                    {
                        sensor.AddObservation(0f);
                    }
                    sensor.AddObservation(0f);  // not recommended
                }
            }
            // Total: 13 target selection obs + 3 CB-MARL reward bridge slots = 16 obs (slots 266..281)
        }
        else
        {
            for (int i = 0; i < 13; i++) sensor.AddObservation(0f);
        }

        // CB-MARL Step 2/3 Bridge: Pack [R_target, R_collision, R_formation] into slots [279, 280, 281]
        // (masked out to 0.0 inside VectorInput before Actor/Critic normalization and ONNX export).
        sensor.AddObservation(cbLatchedTargetReward);
        sensor.AddObservation(cbLatchedCollisionReward);
        sensor.AddObservation(cbLatchedFormationReward);
        cbLatchedTargetReward = 0f;
        cbLatchedCollisionReward = 0f;
        cbLatchedFormationReward = 0f;
        
        
    }


    // Helper struct to cache target calculations
    public struct TargetObservationData
    {
        public float distance;
        public float bearing;
        public int agentsOnTarget;
        public float teamSizeRatio;
        public bool isValid;
    }

    private void AddTargetSelectionObservations(VectorSensor sensor)   //full observation
    {
        if (sm == null || sm.allTargets == null) return;

        int maxTargets = 4; // Match your MAX_TARGETS

        for (int i = 0; i < maxTargets; i++)
        {
            if (i < sm.allTargets.Count && sm.allTargets[i] != null)
            {
                Transform target = sm.allTargets[i];

                // 1. Relative position to this target (3 values)
                Vector3 relPos = (target.position - UAV.position) / EnvironmentRadius;
                sensor.AddObservation(relPos);

                // 2. Distance to target (1 value)
                float dist = Vector3.Distance(UAV.position, target.position);
                sensor.AddObservation(dist / EnvironmentRadius);

                // 3. Number of agents already assigned to this target (1 value)
                int assignedCount = sm.GetUAVCountForTarget(target);
                int capacity = sm.GetTargetCapacity(i);
                sensor.AddObservation(assignedCount / (float)Mathf.Max(capacity, 1));

                // 4. Is this my current target? (1 value)
                sensor.AddObservation(CurrentTarget == target ? 1f : 0f);

                // Total: 6 observations per target
            }
            else
            {
                // Padding for inactive targets
                sensor.AddObservation(Vector3.zero);    // position
                sensor.AddObservation(0f);              // distance
                sensor.AddObservation(0f);              // assigned count
                sensor.AddObservation(0f);              // is current
            }
        }
        
    }

    

    public static float CalculateBoundaryPenalty(Vector3 position,Vector3 velocity,float environmentRadius,float warningDistance,Vector3 targetPosition = default)
    {
        if (environmentRadius <= 0f) return 0f;

        float distFromCenter = new Vector2(position.x, position.z).magnitude;
        float distFromBoundary = environmentRadius - distFromCenter;

        // ═══════════════════════════════════════════════════════════════
        // SAFE ZONE
        // ═══════════════════════════════════════════════════════════════
        if (distFromBoundary > warningDistance)
        {
            return 0f;
        }

        // ═══════════════════════════════════════════════════════════════
        // WARNING ZONE
        // ═══════════════════════════════════════════════════════════════
        if (distFromBoundary > 0f)
        {
            float t = 1f - (distFromBoundary / warningDistance);  // 0 → 1 as we approach edge
            float basePenalty = -0.012f;

            // ✅ FIX: Check velocity magnitude before using normalized
            if (velocity.sqrMagnitude > 0.01f)
            {
                Vector3 radialDir = -new Vector3(position.x, 0f, position.z).normalized;
                float radialVel = Vector3.Dot(velocity, radialDir);

                if (radialVel > 0.05f)
                {
                    basePenalty *= 0.5f;  // Moving toward center = less penalty
                }
                // ✅ OPTIONAL: Increase penalty if moving TOWARD boundary
                else if (radialVel < -0.1f)
                {
                    basePenalty *= 1.5f;  // Moving toward boundary = more penalty
                }
            }

            // Target-aware forgiveness
            if (targetPosition != default)
            {
                float distToTarget = Vector3.Distance(position, targetPosition);
                float targetDistFromCenter = new Vector2(targetPosition.x, targetPosition.z).magnitude;

                // Forgive more if target pulls us toward boundary
                if (targetDistFromCenter > environmentRadius * 0.75f ||
                    distToTarget < distFromCenter * 0.6f)
                {
                    basePenalty *= 0.35f;  // 65% reduction
                }
            }

            return basePenalty * t * t;  // Quadratic
        }

        // ═══════════════════════════════════════════════════════════════
        // OUT OF BOUNDS - Strong penalty
        // ═══════════════════════════════════════════════════════════════
        return -0.075f;
    }

    

    // Counts how many teammates (excluding self) are near a target

    private int CountTeammatesNearTarget(Transform target, float radius)
    {
        if (sm == null || target == null || UAV == null) return 0;

        int count = 0;
        foreach (var uav in sm.allUAVs)
        {
            if (uav == null || uav == this || uav.UAV == null) continue;

            float dist = Vector3.Distance(uav.UAV.position, target.position);
            if (dist < radius)
                count++;
        }
        return count;
    }

    // Logs switch statistics periodically
   
    private void LogSwitchStats(string policyName, int total, int beneficial, int harmful, int stay)
    {
        if (!Academy.IsInitialized) return;

        var stats = Academy.Instance.StatsRecorder;

        float efficiency = (total > 0) ? (float)beneficial / total : 0f;

        stats.Add($"switch/{policyName}/total", total);
        stats.Add($"switch/{policyName}/beneficial", beneficial);
        stats.Add($"switch/{policyName}/harmful", harmful);
        stats.Add($"switch/{policyName}/efficiency", efficiency);

        // Console logging (can be disabled after debugging)
        if (enableRewardDebug && StepCount % 1000 == 0)
        {
            Debug.Log($"[{policyName}] Switches: {total} | Beneficial: {beneficial} | Efficiency: {efficiency:P0}");
        }
    }

    SafetyViolationType EvaluateSafetyViolationThisStep(bool boundaryViolated,bool proximityViolated,bool obstacleViolated,bool collision )
    {
        // HIGHEST PRIORITY FIRST

        if (collision)
            return SafetyViolationType.Collision;

        if (boundaryViolated)
            return SafetyViolationType.Boundary;

        if (obstacleViolated)
            return SafetyViolationType.Obstacle;

        if (proximityViolated)
            return SafetyViolationType.UAVProximity;

        return SafetyViolationType.None;
    }

    // In PIEAS_UAV_LEARNER.cs - Update CalculatePerpendicularAvoidance

    /*public Vector3 CalculatePerpendicularAvoidance()
    {
        if (UAV == null || CurrentTarget == null || sm == null)
            return Vector3.zero;

        Vector3 avoidance = Vector3.zero;
        Vector3 toTarget = (CurrentTarget.position - UAV.position).normalized;
        
        // Pre-calculate perpendicular axes
        Vector3 right = Vector3.Cross(Vector3.up, toTarget).normalized;
        Vector3 up = Vector3.up;

        foreach (var teammate in sm.allUAVs)
        {
            if (teammate == null || teammate == this || teammate.UAV == null)
                continue;

            Vector3 toTeammate = teammate.UAV.position - UAV.position;
            float dist = toTeammate.magnitude;

            if (dist < minUAVSeparation * 2.5f && dist > 0.1f)
            {
                // ═══════════════════════════════════════════════════════════════
                // STEP 1: Project onto perpendicular plane
                // This preserves forward progress toward target
                // ═══════════════════════════════════════════════════════════════
                Vector3 pushDir = -toTeammate.normalized;
                pushDir = Vector3.ProjectOnPlane(pushDir, toTarget);

                // ═══════════════════════════════════════════════════════════════
                // STEP 2: Asymmetric side selection (BREAKS DEADLOCK)
                // If projection is too small, use consistent side based on ID
                // ═══════════════════════════════════════════════════════════════
                if (pushDir.sqrMagnitude < 0.01f)
                {
                    // Teammate is directly ahead/behind - projection failed
                    // Use instance ID for consistent dodge direction
                    float sideBias = (GetInstanceID() < teammate.GetInstanceID()) ? 1f : -1f;
                    pushDir = right * sideBias;
                }
                else
                {
                    pushDir = pushDir.normalized;
                    
                    // OPTIONAL: Bias toward consistent side to prevent oscillation
                    float currentSide = Vector3.Dot(pushDir, right);
                    float preferredSide = (GetInstanceID() < teammate.GetInstanceID()) ? 1f : -1f;
                    
                    // If we're barely on one side, nudge toward preferred side
                    if (Mathf.Abs(currentSide) < 0.3f)
                    {
                        pushDir = (pushDir + right * preferredSide * 0.3f).normalized;
                    }
                }

                // ═══════════════════════════════════════════════════════════════
                // STEP 3: Vertical separation for extra deadlock breaking
                // ═══════════════════════════════════════════════════════════════
                if (dist < minUAVSeparation * 1.5f)
                {
                    float verticalBias = (GetInstanceID() < teammate.GetInstanceID()) ? 0.25f : -0.25f;
                    pushDir = (pushDir + up * verticalBias).normalized;
                }

                // ═══════════════════════════════════════════════════════════════
                // STEP 4: Calculate strength (stronger when closer)
                // ═══════════════════════════════════════════════════════════════
                float strength = Mathf.Lerp(0.6f, 0f, dist / (minUAVSeparation * 2.5f));
                
                // Extra strength if very close
                if (dist < minUAVSeparation)
                {
                    strength *= 2f;
                }

                avoidance += pushDir * strength;
            }
        }

        // Convert to local space
        return UAV.InverseTransformDirection(avoidance);
    }*/
    /// <summary>
    /// MOVEMENT FUNCTION: Physical collision avoidance
    /// Returns direction to blend into movement
    /// </summary>
    public Vector3 CalculatePerpendicularAvoidance()
    {
        if (UAV == null || CurrentTarget == null || sm == null)
            return Vector3.zero;

        Vector3 avoidance = Vector3.zero;
        Vector3 toTarget = (CurrentTarget.position - UAV.position).normalized;
        Vector3 right = Vector3.Cross(Vector3.up, toTarget).normalized;
        Vector3 up = Vector3.up;

        foreach (var teammate in sm.allUAVs)
        {
            if (teammate == null || teammate == this || teammate.UAV == null)
                continue;

            var teammateLearner = teammate.GetComponent<PIEAS_UAV_LEARNER>();

            Vector3 toTeammate = teammate.UAV.position - UAV.position;
            float dist = toTeammate.magnitude;

            if (dist < minUAVSeparation * 2.5f && dist > 0.1f)
            {
                // ASYMMETRIC: Only yield if I should
                if (teammateLearner != null && !ShouldIYield(teammate, teammateLearner))
                {
                    continue;  // I have priority, let them move
                }

                // Project avoidance perpendicular to target direction
                Vector3 pushDir = -toTeammate.normalized;
                pushDir = Vector3.ProjectOnPlane(pushDir, toTarget);

                if (pushDir.sqrMagnitude < 0.01f)
                {
                    // Use consistent side based on ID
                    float sideBias = (GetInstanceID() < teammate.GetInstanceID()) ? 1f : -1f;
                    pushDir = right * sideBias;
                }
                else
                {
                    pushDir = pushDir.normalized;

                    // Nudge toward preferred side
                    float currentSide = Vector3.Dot(pushDir, right);
                    float preferredSide = (GetInstanceID() < teammate.GetInstanceID()) ? 1f : -1f;

                    if (Mathf.Abs(currentSide) < 0.3f)
                    {
                        pushDir = (pushDir + right * preferredSide * 0.3f).normalized;
                    }
                }

                // Vertical separation
                if (dist < minUAVSeparation * 1.5f)
                {
                    float verticalBias = (GetInstanceID() < teammate.GetInstanceID()) ? 0.25f : -0.25f;
                    pushDir = (pushDir + up * verticalBias).normalized;
                }

                // Strength based on distance
                float strength = Mathf.Lerp(0.4f, 0f, dist / (minUAVSeparation * 2.5f));
                if (dist < minUAVSeparation)
                    strength *= 1.5f;

                avoidance += pushDir * strength;
            }
        }

        // SMOOTH to prevent jitter
        smoothedAvoidanceForce = Vector3.Lerp(smoothedAvoidanceForce, avoidance, 0.2f);

        return UAV.InverseTransformDirection(smoothedAvoidanceForce);
    }

        /// <summary>
    /// Accumulates this agent's traveled distance and counts NEW inter-agent (UAV-UAV)
    /// contacts. Pair-deduplicated (lower InstanceID owns the count) and cooldown-gated
    /// so a sustained contact isn't re-counted every physics step. Obstacle collisions
    /// are handled separately (totalObstacleCollisionsThisEpisode); this is UAV-UAV only.
    /// </summary>
    private void TrackPathAndInterAgentCollisions()
    {
        if (UAV == null) return;

        // --- Path length: sum per-step displacement (skip the spawn/teleport frame) ---
        if (_havePrevPathPos)
        {
            float stepDist = Vector3.Distance(UAV.position, _prevPathPos);
            pathLengthThisEpisode += stepDist;
            if (_haveAssignmentRef)
                pathLengthSinceAssignment += stepDist;   // distance walked on the current assignment leg
        }
        _prevPathPos = UAV.position;
        _havePrevPathPos = true;

        // --- Inter-agent collisions (rising-edge): count only from the lower-ID agent of each pair ---
        if (sm == null || sm.allUAVs == null) return;
        int myId = GetInstanceID();
        float exitRadius = hardCollisionRadius + interAgentExitHysteresis;

        foreach (var other in sm.allUAVs)
        {
            if (other == null || other == this || other.UAV == null) continue;
            int otherId = other.GetInstanceID();
            if (myId > otherId) continue;  // the other agent owns this pair's count

            float dist = Vector3.Distance(UAV.position, other.UAV.position);
            bool wasInside = _pairsInsideRadius.Contains(otherId);

            if (!wasInside && dist <= hardCollisionRadius)
            {
                // RISING EDGE: pair just entered contact range -> count one distinct event.
                _pairsInsideRadius.Add(otherId);
                interAgentCollisionsThisEpisode++;
                
                if (isAtTarget) { interAgentWhileHolding++; sm?.ReportCollision(SwarmManager.CollisionKind.UavHolding); }
                else            { interAgentWhileTransit++; sm?.ReportCollision(SwarmManager.CollisionKind.UavTransit); }
            }
            else if (wasInside && dist > exitRadius)
            {
                // Separated beyond exit radius -> re-arm so a genuine later re-approach counts again.
                _pairsInsideRadius.Remove(otherId);
            }
        }
    }
    // Action mask: when the switch guards would block, only "stay on current target" is allowed.
    // The policy then learns target selection only from decisions that actually take effect.
    public override void WriteDiscreteActionMask(IDiscreteActionMask actionMask)
    {
        if (sm == null || CurrentTarget == null) return;

        int targetCount = sm.GetTargetCount();
        const int branchSize = 4;   // size of discrete branch 0 (target choice) in Behavior Parameters
        int cur = CurrentTargetIndex;
        if (cur < 0 || cur >= branchSize) return;   // never mask everything

        bool locked =
            GetCachedDistanceToTarget() < targetReachRadius * 1.2f ||          // same guards as the switch code
            (myHoldCounter > 0 && myHoldCounter < individualHoldSteps) ||
            (Time.time - lastTargetSelectionTime < currentCooldown);

        for (int t = 0; t < branchSize; t++)
        {
            if (t == cur) continue;                            // current target always allowed
            if (locked || t >= targetCount)
                actionMask.SetActionEnabled(0, t, false);
        }
    }
    private Vector3 movement;
    private int targetAction;

    // Main reward calculation with proper scaling and budgeting
    public override void OnActionReceived(ActionBuffers actionBuffers)
    {
        if (sm != null && CurrentTarget != null && sm.GetTargetIndex(CurrentTarget) != CurrentTargetIndex)
            Debug.LogWarning($"{name}: index desync! Transform→{sm.GetTargetIndex(CurrentTarget)}, index={CurrentTargetIndex}");
        // ═══════════════════════════════════════════════════════════════
        // SAFETY: Individual agent timeout (fallback only)// Primary timeout handled by SwarmManager (swarmEpisodeLength=3000)
        // This prevents stuck agents from running forever if SwarmManager fails
        // ═══════════════════════════════════════════════════════════════
        if (StepCount >= 3500)  // 20% longer than SwarmManager timeout
        {
            Debug.LogWarning($"{name}: Individual timeout at {StepCount} steps (SwarmManager may have failed)");
            //AddReward(-0.5f);  // Timeout penalty
            EndEpisodeWithLog("individual_timeout_fallback");
            return;
        }
        
       

        // Check #1: Episode already ended
        if (endedThisStep)
        {
            return;  // This is OK - episode is ending anyway
        }

        // Check #2: Invalid state - TRY TO RECOVER
        if (!isStateValid)
        {
            invalidStateFrames++;

            if (invalidStateFrames > 10)  // Give 10 frames to recover
            {
                Debug.LogWarning($"{name}: Invalid state for {invalidStateFrames} frames - ending episode");
                EndEpisodeWithLog("invalid_state_timeout");
                return;
            }

            // Try to recover
            TryRecoverState();
            return;
        }
        else
        {
            invalidStateFrames = 0;  // Reset counter when valid
        }

        TrackPathAndInterAgentCollisions();   // <-- add here: step is valid, will be processed

        // Check #3: SwarmManager missing - CRITICAL, must end
        if (sm == null)
        {
            Debug.LogError($"{name}: SwarmManager is NULL - ending episode");
            EndEpisodeWithLog("swarmmanager_null");
            return;
        }

        // Check #4: Runtime validation
        bool ok = ValidateRuntimeStateOptimized();
        if (!ok)
        {
            validationFailFrames++;

            if (validationFailFrames > 5)
            {
                Debug.LogWarning($"{name}: Validation failed for {validationFailFrames} frames - ending episode");
                EndEpisodeWithLog("validation_timeout");
                return;
            }

        }
        else
        {
            validationFailFrames = 0;
        }

        // Check #5: No target - TRY TO ASSIGN ONE
        if (CurrentTarget == null)
        {
            noTargetFrames++;

            if (noTargetFrames > 20)
            {
                Debug.LogWarning($"{name}: No target for {noTargetFrames} frames - ending episode");
                EndEpisodeWithLog("no_target_timeout");
                return;
            }

            // Try to get a fallback target
            if (sm != null && sm.GetTargetCount() > 0)
            {
                Transform fallback = sm.GetTargetByIndex(0);
                if (fallback != null)
                {
                    SetCurrentTarget(fallback);
                    CurrentTargetIndex = 0;
                    Debug.Log($"{name}: Assigned fallback target");
                }
            }

            // Still no target? Apply random movement to prevent freezing
            if (CurrentTarget == null)
            {
                Debug.LogWarning($"{name}: No target - ending episode");
                //EndEpisode();
                return;
            }
        }
        else
        {
            noTargetFrames = 0;
        }



        //totalStepReward = 0f;// Reset step reward
        float finalStepReward = 0f;// Reset step reward

        var rewardComponents = new Dictionary<string, (float value, float weight)>();

        try
        {
            
            
            InvalidateDistanceCache();// IMPORTANT: Invalidate distance cache at start of each step

            UpdateSensorDataSafe();            // Update sensor data with error handling

            // ═══════════════════════════════════════════════════════════════
            // MODE-DEPENDENT TARGET ASSIGNMENT
            // ═══════════════════════════════════════════════════════════════

            int targetAction = actionBuffers.DiscreteActions[0];
            // Store them if needed
            int lastTargetAction = targetAction;
            if (useDecentralizedExecution)
            {
                // CTDE MODE: Agent selects its own target via RL action
                HandleDecentralizedTargetSelection(targetAction, rewardComponents);
                
                // ✅ Log switch metrics AFTER decision is made
                if (Unity.MLAgents.Academy.IsInitialized)
                {
                    //Unity.MLAgents.Academy.Instance.StatsRecorder.Add("ctde/target_index", CurrentTargetIndex);
                }
            }
            else
            {
                // CTCE MODE: Trust centralized assignment (Voronoi/SwarmManager)
                HandleCentralizedTargetAssignment();
            }
          

            // ═══════════════════════════════════════════════════════════════
            // GET RAW ACTION FROM PPO - NO SPEED CONTROL
            // ═══════════════════════════════════════════════════════════════
            Vector3 rawAction = new Vector3(
                actionBuffers.ContinuousActions[0],
                actionBuffers.ContinuousActions[1],
                actionBuffers.ContinuousActions[2]
            );
            
            
            // ✅ DEBUG: Log action magnitude to diagnose movement issues
            if (DebugMode && StepCount % 100 == 0)
            {
                float actionMag = rawAction.magnitude;
                string status = actionMag < 0.01f ? "TINY" : actionMag < 0.1f ? "WEAK" : actionMag < 0.5f ? "MODERATE" : "STRONG";
                Debug.Log($"[{name}] PPO Action: mag={actionMag:F3} ({status}) | Dir={rawAction.ToString("F2")} | Target dist={Vector3.Distance(UAV.position, CurrentTarget.position):F1}m");
            }

            // ═══════════════════════════════════════════════════════════════
            // ✅ SIMPLIFIED: Pass raw PPO actions directly to movement
            // ═══════════════════════════════════════════════════════════════
            float[] scaledActions = new float[3];
            
            // NO SPEED MULTIPLIER - use raw actions as-is
            scaledActions[0] = rawAction.x;
            scaledActions[1] = rawAction.y;
            scaledActions[2] = rawAction.z;

            // Apply movement with raw actions
            base.HandleMovement(new ActionSegment<float>(scaledActions));

            // --- COLLISION-BASED STUCK ---
            bool collisionDuringDecision = hasCollidedThisStep;
            bool obstacleHit = hitObstacleThisStep;
            hasCollidedThisStep = false;
            hitObstacleThisStep = false;
            bool newObstacleEvent = obstacleHit && stepsSinceObstacleContact >= CONTACT_GAP_STEPS;
            if (obstacleHit)
            {
                stepsSinceObstacleContact = 0;
            }
            else
            {
                stepsSinceObstacleContact++;
                lastObstacleImpact = 0f;   // no building contact anymore → clear building impact
            }

            if (collisionDuringDecision)
            {
                consecutiveCollisionSteps++;

                //float stuckFactor = Mathf.Clamp01(consecutiveCollisionSteps / 30f);
                //float impactFactor = Mathf.Clamp01(lastCollisionImpact / 5f);
                //float penalty = Mathf.Lerp(-0.10f, -0.40f, stuckFactor * impactFactor);
                //if (obstacleHit && consecutiveCollisionSteps == 1 && lastCollisionImpact >= buildingFatalImpact)

                float impactFactor = Mathf.Clamp01(lastCollisionImpact / 5f);
                // stuckFactor removed: MAX_STUCK_STEPS still uses consecutiveCollisionSteps directly.
                const float OBSTACLE_CONTACT_PENALTY_FLOOR = -0.60f;   // hard cap: never a spiral -0.20
                //float penalty = Mathf.Lerp(-0.02f, -0.10f, impactFactor);
                float penalty = Mathf.Lerp(-0.20f, -0.50f, impactFactor);
                if (obstacleHit)
                {
                    // Scale obstacle penalty with how stuck the agent is, so repeated
                    // building contact hurts progressively and gives a learning gradient.
                    
                    //float obstacleSeverity = Mathf.Lerp(0.20f, 0.60f, stuckFactor);// change from 0.40 to 0.20
                    //penalty -= obstacleSeverity;

                    // Small FLAT (impact-scaled, NOT stuck-scaled) obstacle nudge.
                    penalty -= Mathf.Lerp(0.03f, 0.10f, impactFactor);
                    penalty = Mathf.Max(penalty, OBSTACLE_CONTACT_PENALTY_FLOOR);  // hard floor ~-0.20

                    // ===== WALL-NORMAL ALIGNMENT DIAGNOSTIC =====
                    if (haveObstacleContactNormal && rawAction.sqrMagnitude > 1e-8f)
                    {
                        Vector3 n = lastObstacleContactNormal;
                        Vector3 cmd = rawAction.normalized;
                        float dotWorld = Vector3.Dot(cmd, n);
                        float dotLocal = Vector3.Dot(cmd, UAV.InverseTransformDirection(n));
                        sumCmdDotNormalWorld += dotWorld;
                        sumCmdDotNormalLocal += dotLocal;
                        if (rb != null && rb.linearVelocity.sqrMagnitude > 1e-6f)
                            sumVelDotNormal += Vector3.Dot(rb.linearVelocity.normalized, n);
                        alignSamples++;

                        if ((rawAction - prevRawActionForDecisionDetect).sqrMagnitude > 1e-6f)
                        {
                            sumCmdDotNormalWorldAtDecision += dotWorld;
                            alignSamplesAtDecision++;
                        }
                        prevRawActionForDecisionDetect = rawAction;

                        if (CurrentTarget != null)
                        {
                            Vector3 toTarget = (CurrentTarget.position - UAV.position);
                            if (toTarget.sqrMagnitude > 1e-6f)
                                sumTargetDotNormal += Vector3.Dot(toTarget.normalized, n);
                        }
                    }

                    // ===== TRACK OBSTACLE COLLISIONS =====
                    //if (consecutiveCollisionSteps == 1)
                    if (newObstacleEvent)
                    {
                        totalObstacleCollisionsThisEpisode++;  // Count new obstacle collision event
                        //totalObstacleCollisionsThisEpisode++;  // Count new obstacle collision event
                        sm?.ReportCollision(SwarmManager.CollisionKind.Obstacle);
                        // Phase-tag: was the agent holding at its target, or in transit, when it hit?
                        bool holdingNow = (CurrentTarget != null) &&
                            (Vector3.Distance(UAV.position, CurrentTarget.position) < targetReachRadius);
                        if (holdingNow)
                            collisionsWhileHolding++;
                        else
                            collisionsWhileTransit++;
                    }
                    totalObstaclePenaltyThisEpisode += penalty;

                    // HARD STRIKE (nested): only the severe ones route to the fatal budget
                    // Only severe impacts route to the shared fatal budget. StepCount>10 skips
                    // spawn-settling contacts so episodes don't die instantly on reset.
                                      

                    // ===== STEP 3: HARD STRIKE = CRASH =====
                    // Fast building impact routes to the shared fatal budget, like the target-ram.
                    // Penalty applied via rewardComponents (NOT AddReward) so it isn't double-counted.
                    //if (lastCollisionImpact >= buildingFatalImpact)
                    //if (StepCount > 10 && consecutiveCollisionSteps == 1 && lastCollisionImpact >= buildingFatalImpact)
                    if (StepCount > 10 && newObstacleEvent && lastObstacleImpact >= buildingFatalImpact)
                    {
                        rewardComponents["building_crash"] = (-1.0f, 1.0f);
                        if (sm != null)
                        {
                            sm.ReportCollision(SwarmManager.CollisionKind.FatalObstacle);
                            sm.NotifyFatalCollision(this, -1.0f);
                        }
                                               
                        // During warmup, penalize but DON'T end the episode (prevents early-crash truncation / bad basin)
                        /*if (sm != null && (Academy.Instance == null || Academy.Instance.TotalStepCount >= FATAL_WARMUP_STEPS))
                        {
                            sm.NotifyFatalCollision(this, -1.0f);
                        }*/
                    }
                }
                /*if (obstacleHit)
                {
                    penalty -= 0.10f;

                    // ===== TRACK OBSTACLE COLLISIONS =====
                    if (consecutiveCollisionSteps == 1)
                    {
                        totalObstacleCollisionsThisEpisode++;  // Count new obstacle collision event
                    }
                    totalObstaclePenaltyThisEpisode += penalty;
                }*/

                rewardComponents["collision_penalty"] = (penalty, 1.5f);//0.5
                // ===== FIX: Accumulate for stats =====
                proxPenaltyAccum += penalty;
                proxSamples++;

              
                
                if (consecutiveCollisionSteps % MAX_STUCK_STEPS == 0)
                {
                    rewardComponents["collision_stuck_end"] = (-1.0f, 1.0f);
                }
            }
            else
            {
                             
                consecutiveCollisionSteps = 0;
                lastCollisionImpact = 0f;
                
            }

            // Escape bonus
            if (justEscapedCollision)
            {
                float escapeBonus = Mathf.Lerp(0.05f, 0.15f, stepsWhenEscaped / 30f);
                rewardComponents["escape_bonus"] = (escapeBonus, 1.0f);
                justEscapedCollision = false;
                stepsWhenEscaped = 0;
            }

            // --- VELOCITY-BASED STUCK ---
            float distanceToCurrentTarget = GetCachedDistanceToTarget();// Use cached distance calculation everywhere
            bool isLowVelocity = rb != null && rb.linearVelocity.magnitude < STUCK_SPEED_THRESHOLD;
            // Sync curriculum-controlled radius every step so mid-episode curriculum changes take effect immediately
            targetReachRadius = sm?.GetAgentSuccessRadius() ?? targetReachRadius;
            //bool isAtTarget = distanceToCurrentTarget < targetReachRadius;
            shellRadius    = sm?.GetShellRadius()    ?? shellRadius;
            shellHalfWidth = sm?.GetShellHalfWidth() ?? shellHalfWidth;
            bool isAtTarget = Mathf.Abs(distanceToCurrentTarget - shellRadius) < shellHalfWidth;  // "on shell" = holding
            
            bool notAtTarget = !isAtTarget;  // Don't penalize if holding at target

            if (isLowVelocity && notAtTarget)
            {
                lowVelocitySteps++;

                float velocityStuckFactor = Mathf.Clamp01(lowVelocitySteps / 50f);
                float velocityPenalty = -0.01f * velocityStuckFactor;

                rewardComponents["low_velocity_penalty"] = (velocityPenalty, 1.0f);

                if (lowVelocitySteps >= MAX_LOW_VELOCITY_STEPS)
                {
                    rewardComponents["velocity_stuck_end"] = (-0.5f, 1.0f);
                    //EndEpisode();
                    lowVelocitySteps = 0;            // penalize, but keep the drone in the swarm episode
                    return;
                }
            }
            else
            {
                lowVelocitySteps = Mathf.Max(0, lowVelocitySteps - 2);
            }

            // === TERMINAL CONDITIONS ===
            InvalidateDistanceCache();
            
            int targetIdx = GetCurrentTargetIndex();
            if (sm == null || targetIdx < 0) return;  // ✅ Safety check


            //ApplyBoundaryPhysics();

            
            // Increment or decay hold counter locally
            if (isAtTarget)
            {
                myHoldCounter++;
                myHoldCounter = Mathf.Min(myHoldCounter, sm.holdSteps * 4);  // max e.g. 40 if holdSteps=10
                // Reset the "steps outside" counter
                stepsSinceLeftTarget = 0;
            }
            else
            {
                stepsSinceLeftTarget++;

                if (stepsSinceLeftTarget <= 2)
                {
                    // Grace period: UAV just left target but holdCounter stays
                    // Logs will show this clearly
                }
                else
                {
                    /// Decay faster when outside
                    int decayAmount = 1;
                    // Faster decay when farther outside
                    //float extraDecayFactor = Mathf.Clamp01((distanceToCurrentTarget - targetReachRadius) / targetReachRadius);
                    //decayAmount += Mathf.RoundToInt(extraDecayFactor * 3f);  // up to +3 when far

                    myHoldCounter = Mathf.Max(0, myHoldCounter - decayAmount);

                    // Hard reset if clearly outside for longer time
                    //if (distanceToCurrentTarget > targetReachRadius * 2f && stepsSinceLeftTarget > 15)
                    if (Mathf.Abs(distanceToCurrentTarget - shellRadius) > shellHalfWidth * 2f && stepsSinceLeftTarget > 15)
                    {
                        myHoldCounter = 0;
                        arrivalBonusAvailable = true;   // ← new: a fresh approach may earn the bonus again
                        //Debug.Log($"{name} CLEARLY OUTSIDE (dist={distanceToCurrentTarget:F2}, steps={stepsSinceLeftTarget}) → holdCounter FULL RESET to 0");
                    }
                    // Optional debug
                    // Debug.Log($"{name} - Outside: dist={distanceToCurrentTarget:F2}, stepsOut={stepsSinceLeftTarget}, holdCounter → {myHoldCounter}");
                }
            }

            // One-time arrival bonus: higher the slower the drone closes in when entering the shell
            if (isAtTarget && !wasOnShell && arrivalBonusAvailable && CurrentTarget != null && rb != null)
            {
                Vector3 arrivalTargetVel = Vector3.zero;
                var arrivalSensor = CurrentTarget.GetComponent<MovingTargetWithSensors>();
                if (arrivalSensor != null) arrivalTargetVel = arrivalSensor.GetTargetVelocity();

                Vector3 arrivalDir = (CurrentTarget.position - UAV.position).normalized;
                float arrivalClosing = Mathf.Max(0f, Vector3.Dot(rb.linearVelocity - arrivalTargetVel, arrivalDir));
                float arrivalQuality = Mathf.Clamp01(1f - arrivalClosing / 4f);   // 1 = ~0 closing speed, 0 = ≥ 4 m/s

                rewardComponents["approach_arrival"] = (arrivalQuality * 3.0f, 1.0f);
                arrivalBonusAvailable = false;
                sm?.ReportArrival(); 
            }
            wasOnShell = isAtTarget;
            // Then call SwarmManager update
            sm.UpdateAgentStatus(this, isAtTarget, myHoldCounter, distanceToCurrentTarget, targetReachRadius);
            
            // ========================================
            // Logging for Debug
            // ========================================

            string targetStatus;

            if (isAtTarget)
                targetStatus = "At Target";
            else if (stepsSinceLeftTarget <= 3)
                targetStatus = $"Near Target (grace, stepsOutside={stepsSinceLeftTarget})";
            else
                targetStatus = $"Outside Target (dist={distanceToCurrentTarget:F2}m)";

            //Debug.Log($"[DEBUG] UAV ({gameObject.name}) Step {StepCount}: Status={targetStatus}, holdCounter={myHoldCounter}");

            // ═══════════════════════════════════════════════════════════════
            // QUERY STATUS FROM SWARM MANAGER
            // ═══════════════════════════════════════════════════════════════
            
            //sm.UpdateAgentStatus(this, isAtTarget, myHoldCounter, GetCachedDistanceToTarget(), targetReachRadius);
            // Query current status
            bool hasCompletedHold = sm.HasAgentCompletedHold(this);           
            bool isCurrentlySuccessful = sm.IsAgentCurrentlySuccessful(this); 
            bool isInGracePeriod = sm.IsAgentInGracePeriod(this);             
            float continuousSuccessTime = sm.GetAgentContinuousSuccessTime(this);

            // --- REWARD: Staying at target after completing hold ---
            if (isAtTarget)
            {
                if (!hasCompletedHold)
                {
                    // PHASE 1: Building hold counter (encourage staying)
                    float commitRatio = Mathf.Clamp01(myHoldCounter / (float)individualHoldSteps);
                    float buildingReward = Mathf.Lerp(0.05f, 0.50f, commitRatio);
                    rewardComponents["building_hold"] = (buildingReward, 1.0f);
                }
                else
                {
                    
                    // Staying must out-earn re-approaching, or the policy cycles off-target.
                    // Flat, meaningful reward that does NOT decay to zero, and >= the building-hold ceiling.
                    float stayingReward = 0.55f;   // slightly above building_hold max (0.50) so holding beats rebuilding
                    rewardComponents["staying_at_target"] = (stayingReward, 1.0f);
                    // PHASE 2: Already completed (encourage continued presence)
                    
                    //float stayingReward = Mathf.Lerp(0.05f, 0.0f, Mathf.Clamp01(continuousSuccessTime / maxStayRewardSteps)); //with decay
                    //rewardComponents["staying_at_target"] = (stayingReward, 1.0f);

                }
            }

            // --- REWARD: First-time hold completion (one-time) ---
           
            if (hasCompletedHold && !hasReportedSuccess && sm.IsSwarmHoldingEligible)
            {
                hasReportedSuccess = true;
                successCounter++;
                //one time
                float completionBonus = reachReward;  
                rewardComponents["completion"] = (completionBonus, 1.0f);
                //Debug.Log($"<color=lime>{name} COMPLETED HOLD! Bonus: {completionBonus}</color>");
      
            }
            //swarm's overall hold performance
            // Adjust 0.05f as needed (0.03–0.12 range usually good)
            float globalCoordReward = sm.harmonicHoldFraction * 0.05f;
            //rewardComponents["global_sync"] = (globalCoordReward, 1.0f);
            rewardComponents["global_sync"] = (globalCoordReward, collectiveWeight);

            if (Academy.IsInitialized)
            {
                Academy.Instance.StatsRecorder.Add("swarm/harmonic_hold_fraction", sm.harmonicHoldFraction);
                Academy.Instance.StatsRecorder.Add("reward/global_sync", globalCoordReward);
            }
            // ═══════════════════════════════════════════════════════════════
            // LEAVING TARGET PENALTIES (Mutually Exclusive)
            // ═══════════════════════════════════════════════════════════════ve)
            if (!isAtTarget && myHoldCounter > 0)
            {
                if (hasCompletedHold)
                {
                    if (isInGracePeriod)
                    {
                        rewardComponents["grace_warning"] = (-0.004f, 1.0f);
                    }
                    else
                    {
                        // Completed agent abandoned target after grace — this is the behavior
                        // that collapses coverage. Penalize it meaningfully.
                        rewardComponents["abandoned_after_complete"] = (-0.05f, 1.0f);
                    }
                }
                else if (stepsSinceLeftTarget > 4)
                {
                    float progress = myHoldCounter / (float)individualHoldSteps;
                    float penalty = -Mathf.Lerp(0.006f, 0.03f, progress);
                    rewardComponents["abandon_penalty"] = (penalty, 1.0f);
                }
            }

            // Re-acquire bonus
            if (isAtTarget && hasLostSuccessThisEpisode)
            {
                rewardComponents["re_acquired"] = (0.08f, 1.0f);  // Returned to target
                hasLostSuccessThisEpisode = false;
            }


            if (useDecentralizedExecution && CurrentTarget != null)
            {
                float targetQuality = CalculateTargetQualityReward();
                if (Mathf.Abs(targetQuality) > 0.001f)
                {
                    rewardComponents["target_quality"] = (targetQuality, 1.0f);
                }
            }

            // ═══════════════════════════════════════════════════════════════
            // ALL REWARD CALCULATIONS CONSOLIDATED HERE
            // ═══════════════════════════════════════════════════════════════
            
            //  safety Physics boundaries
            //ApplyBoundaryPhysics();
            
            // PROXIMITY REWARD (teammate separation - inlined to avoid duplicate calls)
            float contextProximityReward = CalculateContextAwareProximityReward(); 
            if (Mathf.Abs(contextProximityReward) > 0.001f)
            {
                rewardComponents["proximity"] = (contextProximityReward, 1.0f);
            }

            // ── SEPARATION PENALTY (Fix 1) — applied EVERY step (transit AND holding),
            //    since agents cluster/ram at targets too. + accumulation for TensorBoard. ──
            float sepPenalty = ComputeSeparationPenalty();
            if (sepPenalty < 0f)
            {
                rewardComponents["separation"] = (sepPenalty, 2.0f);
                totalSeparationPenaltyThisEpisode += sepPenalty;
                separationPenaltyStepsThisEpisode++;
            }

            
            float boundaryPenalty = CalculateBoundaryPenalty(UAV.position,rb != null ? rb.linearVelocity : Vector3.zero,
                EnvironmentRadius,EnvironmentRadius * 0.15f,CurrentTarget != null ? CurrentTarget.position : default );

            if (Mathf.Abs(boundaryPenalty) > 0.001f)
            {
                rewardComponents["boundary_penalty"] = (boundaryPenalty, 1.5f);
            }

            // SAFETY CLAMP (keeps agents in during early training)
            // ═══════════════════════════════════════════════════════════════
            float normalizedDist = new Vector2(UAV.position.x, UAV.position.z).magnitude / EnvironmentRadius;

            if (normalizedDist > 0.98f)
            {
                // Position clamp
                Vector2 pos2D = new Vector2(UAV.position.x, UAV.position.z);
                Vector2 clamped = pos2D.normalized * EnvironmentRadius * 0.95f;
                UAV.position = new Vector3(clamped.x, UAV.position.y, clamped.y);

                // Velocity reduction (realistic)
                if (rb != null) rb.linearVelocity *= 0.4f;

                // Strong penalty
                rewardComponents["boundary_clamp"] = (-0.25f, 1.0f);
            }

            // Altitude clamp
            float y = UAV.position.y;
            if (y < minAltitude || y > maxAltitude)
            {
                float clampedY = Mathf.Clamp(y, minAltitude + 0.5f, maxAltitude - 0.5f);
                UAV.position = new Vector3(UAV.position.x, clampedY, UAV.position.z);
                rewardComponents["altitude_clamp"] = (-0.15f, 1.0f);
            }


            // OBSTACLE AVOIDANCE (inlined, called only once)
            float obstaclePenalty = CalculateObstacleAvoidance();
            bool nearObstacles = Physics.CheckSphere(UAV.position, 15f, ObstacleMask);
            bool hasPenalty = Mathf.Abs(obstaclePenalty) > 0.001f;

            // ✅ FIX: Reduce penalty when approaching assigned target
            if (distanceToCurrentTarget < targetReachRadius * 5f)
            {
                float reductionFactor = distanceToCurrentTarget / (targetReachRadius * 5f);
                obstaclePenalty *= reductionFactor;  // Less penalty when closer
            }

            // ✅ FIX: Minimal penalty at target
            if (isAtTarget)
            {
                obstaclePenalty *= 0.1f;  // 90% reduction when at target
            }

            // Urban Courage (always evaluated)
            // If altitude is below rooftop level (16m), reduce wall penalty further
            if (UAV.position.y < 16.0f && nearObstacles)
            {
                obstaclePenalty *= 0.2f;
            }


            bool inApproachZone = distanceToCurrentTarget > targetReachRadius && distanceToCurrentTarget <= targetReachRadius * 2f;

            // individual success rewards            
            if (isAtTarget)//TargetSize   bool isAtTarget = distanceToCurrentTarget < targetReachRadius;
            {
                if (!hasReachedTarget)
                {
                    HandleTargetReached();
                }


                // Saturation-aware hold reward
                float currentLoad = sm.GetTargetLoad(targetIdx);
                float idealLoad = sm.GetIdealTargetLoad(targetIdx);
                // IMPROVED: Less aggressive saturation
                float saturationFactor = 1.0f; // Remove saturation during hold phase
                if (hasCompletedHold && currentLoad > idealLoad * 1.5f)
                {
                    saturationFactor = 0.9f; // Only reduce after completing hold
                }

                // ✅ INCREASED: Stronger hold reward to incentivize swarm formation and holding
                // Goal: Make holding in swarms more rewarding than chasing distant targets
                //float baseHold = 0.25f * saturationFactor;  // Increased from 0.10f to encourage holding
                //rewardComponents["hold_base"] = (baseHold, 1.0f);

                if (!hasCompletedHold)
                {
                    float baseHold = 0.25f * saturationFactor;
                    rewardComponents["hold_base"] = (baseHold, 1.0f);
                }

                // ✅ CONDITIONAL: Swarm density bonus - reward agents for forming swarms at targets
                // Reduced bonus (25%) if ignoring Voronoi to encourage target coverage
                if (sm != null)
                {
                    int agentsAtMyTarget = sm.GetUAVCountForTarget(CurrentTarget);
                    // Reward scales with swarm size (more agents = bigger bonus)
                    // Max bonus of 0.20 when 4+ agents at same target
                    float swarmBonus = Mathf.Min((agentsAtMyTarget - 1) * 0.05f, 0.20f);

                    if (swarmBonus > 0)
                    {
                        float swarmWeight = 1.0f;  // Default: full swarm bonus

                        // Check if following Voronoi assignment
                        if (voronoiSystem != null)
                        {
                            int voronoiTarget = voronoiSystem.GetVoronoiTargetForAgent(this);
                            int actualTarget = CurrentTargetIndex;
                            bool followingVoronoi = (voronoiTarget == actualTarget);

                            if (!followingVoronoi)
                            {
                                swarmWeight = 0.75f;  // ✅ 25% reduction if ignoring Voronoi (maintains PPO autonomy)
                            }
                        }

                        //rewardComponents["swarm_density"] = (swarmBonus, swarmWeight);
                        //rewardComponents["swarm_density"] = (swarmBonus, swarmWeight*collectiveWeight);
                    }
                }

                // ✅ NEW: Target coverage bonus - reward for covering empty/undercovered targets
                // Incentivizes spreading to all targets, not clustering at one
                if (sm != null && voronoiSystem != null)
                {
                    int voronoiTarget = voronoiSystem.GetVoronoiTargetForAgent(this);
                    int actualTarget = CurrentTargetIndex;
                    int agentsAtTarget = sm.GetUAVCountForTarget(actualTarget);

                    // Only bonus if following Voronoi assignment to uncrowded target
                    if (voronoiTarget == actualTarget && voronoiTarget >= 0)
                    {
                        float coverageBonus = 0f;

                        if (agentsAtTarget == 1)
                            coverageBonus = 0.5f;  // First agent at empty target
                        else if (agentsAtTarget == 2)
                            coverageBonus = 0.3f;  // Second agent
                        else if (agentsAtTarget == 3)
                            coverageBonus = 0.2f;  // Third agent

                        if (coverageBonus > 0)
                        {
                            //rewardComponents["target_coverage_bonus"] = (coverageBonus, 1.0f);
                            rewardComponents["target_coverage_bonus"] = (coverageBonus, collectiveWeight);

                        }
                    }

                    // PENALTY: Ignoring Voronoi at crowded target
                    else if (voronoiTarget >= 0)
                    {
                        int agentsAtVoronoiTarget = sm.GetUAVCountForTarget(voronoiTarget);

                        if (agentsAtVoronoiTarget < agentsAtTarget)
                        {
                            float penalty = (agentsAtTarget >= 4) ? -0.15f : -0.08f;
                            rewardComponents["voronoi_violation"] = (penalty, 1.5f);
                        }
                    }
                    // PENALTY: General overcrowding
                    if (agentsAtTarget >= 5)
                    {
                        float overcrowdPenalty = -0.05f * (agentsAtTarget - 4);
                        rewardComponents["overcrowding"] = (Mathf.Max(overcrowdPenalty, -0.20f), 1.0f);
                    }
                }
            

                // ✅ NEW: Hold completion and progress bonuses
                if (hasCompletedHold)
                {
                    // Big bonus for completing the 10-step hold requirement
                    rewardComponents["hold_completion"] = (0.50f, 1.0f);
                }
                else
                {
                    // Progressive bonus as hold counter increases (encourages staying)
                    // Assumes hold counter increments each step at target
                    // This will need to be calculated based on actual hold tracking
                    // For now, we'll add a small progressive bonus
                    float holdProgress = 0.02f; // Small progressive bonus per step
                    rewardComponents["hold_progress"] = (holdProgress, 1.0f);
                }

                // PRECISION & STABILITY (when at target)
                if (rb != null)
                {
                    // speed penalty
                    var targetSensor = CurrentTarget.GetComponent<MovingTargetWithSensors>();
                    Vector3 agentVel = rb.linearVelocity;
                    // ✅ FIX: Get target velocity SAFELY
                    Vector3 targetVel = Vector3.zero;
                    if (targetSensor != null)
                    {
                        targetVel = targetSensor.GetTargetVelocity();
                    }
                    // CASE 1: Target is STATIONARY - penalize agent movement
                    if (targetSensor == null || targetVel.magnitude < 0.5f)
                    {
                        float speed = agentVel.magnitude;
                        float speedPenalty = Mathf.Min(speed * 0.015f, 0.04f);
                        rewardComponents["hold_stability"] = (-speedPenalty, 0.5f);

                        // ✅ FIX: Also add center bonus for stationary targets
                        //float centerBonus = 1f - (distanceToCurrentTarget / targetReachRadius);
                        //float preciseCenterBonus = Mathf.Pow(centerBonus, 2);
                        //rewardComponents["hold_precision"] = (preciseCenterBonus * 0.05f * saturationFactor, 1.0f);
                        // Reward being in the MIDDLE of the holding shell (not near the target's center)
                        float shellError = Mathf.Abs(distanceToCurrentTarget - shellRadius);           // 0 at the shell's middle
                        float shellScore = Mathf.Clamp01(1f - shellError / shellHalfWidth);            // 1 = middle, 0 = shell edge
                        rewardComponents["hold_precision"] = (shellScore * shellScore * 0.05f * saturationFactor, 1.0f);
                    }

                    // CASE 2: Target is MOVING - reward velocity matching

                    else 
                    {
                        float targetSpeed = targetVel.magnitude;
                        float agentSpeed = agentVel.magnitude;

                        // ═══════════════════════════════════════════════════════════════
                        // ✅ FIX 1: More forgiving speed matching (linear, not exponential)
                        // ═══════════════════════════════════════════════════════════════
                        float speedDiff = Mathf.Abs(targetSpeed - agentSpeed);
                        float speedMatch = Mathf.Clamp01(1f - speedDiff / 10f);  // 10 m/s tolerance
                        // ✅ FIX 2: Direction matching (unchanged, but with safety)

                        float dirMatch = 0f;
                        if (agentSpeed > 0.5f && targetSpeed > 0.5f)
                        {
                            dirMatch = Vector3.Dot(agentVel.normalized, targetVel.normalized);
                        }
                        else if (agentSpeed < 0.5f && targetSpeed > 0.5f)
                        {
                            // Agent stationary but target moving = BAD
                            dirMatch = -0.5f;
                        }

                        float dirScore = Mathf.Clamp01((dirMatch + 1f) * 0.5f);   // normalize to [0..1]
                        // ✅ FIX 3: Combined score with speed emphasis
                        float matchValue = speedMatch * 0.4f + dirScore * 0.6f;  // Direction matters more
                        rewardComponents["velocity_matching"] = (matchValue * 0.15f * saturationFactor, 2.0f);

                        // ✅ FIX 4: Stronger lagging penalty (graduated by target speed)
                        // ═══════════════════════════════════════════════════════════════
                        if (agentSpeed < targetSpeed * 0.5f)  // Agent is less than half target speed
                        {
                            float speedRatio = agentSpeed / Mathf.Max(targetSpeed, 0.1f);
                            float laggingPenalty = -0.08f * (1f - speedRatio);  // Stronger: was -0.03f
                            rewardComponents["lagging_penalty"] = (laggingPenalty, 1.5f);
                        }

                        // ✅ FIX 5: Anticipation reward (moving toward where target WILL be)
                        // ═══════════════════════════════════════════════════════════════
                        if (agentSpeed > 1f && targetSpeed > 1f)
                        {
                            // Predict target position in 0.5 seconds
                            Vector3 predictedTargetPos = CurrentTarget.position + targetVel * 0.5f;
                            Vector3 toPredicted = (predictedTargetPos - UAV.position).normalized;

                            float anticipation = Vector3.Dot(agentVel.normalized, toPredicted);
                            if (anticipation > 0.3f)
                            {
                                rewardComponents["anticipation"] = (anticipation * 0.05f, 1.0f);
                            }
                        }


                        // Low speed Bonus for being centered
                        //float centerBonus = 1f - (distanceToCurrentTarget / targetReachRadius);
                        // Square the bonus for stronger incentive near center
                        //float preciseCenterBonus = Mathf.Pow(centerBonus, 2);
                        //rewardComponents["hold_precision"] = (preciseCenterBonus * 0.05f * saturationFactor, 1.0f);
                        // Reward being in the MIDDLE of the holding shell (not near the target's center)
                        float shellError = Mathf.Abs(distanceToCurrentTarget - shellRadius);           // 0 at the shell's middle
                        float shellScore = Mathf.Clamp01(1f - shellError / shellHalfWidth);            // 1 = middle, 0 = shell edge
                        rewardComponents["hold_precision"] = (shellScore * shellScore * 0.05f * saturationFactor, 1.0f);


                        // Relax safety slightly, but DO NOT nullify it
                        // IMPROVED: make relaxation stronger near center
                        float distRatio = distanceToCurrentTarget / targetReachRadius;
                        float relaxFactor = 0.25f + 0.75f * distRatio;  // 0.25 at center → 1.0 at edge
                        boundaryPenalty *= relaxFactor;
                        obstaclePenalty *= relaxFactor;
                        contextProximityReward *= relaxFactor;
                    }
                }
            }
            else if (inApproachZone)
            {
                // IMPROVED: exponential instead of linear → stronger incentive when c
                float t = (2f * targetReachRadius - distanceToCurrentTarget) / targetReachRadius;  // [0..1]
                float approachReward = 0.08f * Mathf.Exp(t * 2f - 2f);        // peaks near z

                rewardComponents["approach"] = (approachReward, 1.0f);
            }


            // BUFFER ZONE: Drifting but not exited (5.0m - 8.5m)
            else if (distanceToCurrentTarget > targetReachRadius * 2.0f)  //else if (distanceToCurrentTarget > targetReachRadius *1.5f && hasReportedSuccess)
            {
                // ✅ DISABLED: Drift penalty was penalizing active pursuit of new targets
                // This penalty triggered when agents moved away from previously-reached targets
                // But we WANT agents to pursue new targets, not stay at old ones!
                /* DISABLED: Drift penalty conflicts with active pursuit
                if (hasReachedTarget)
                {
                    // Small drift penalty to encourage returning
                    float driftAmount = (distanceToCurrentTarget - targetReachRadius) / 3.5f;
                    float driftPenalty = Mathf.Max(-0.08f * driftAmount, -0.15f);
                    rewardComponents["drift_penalty"] = (driftPenalty, 1.0f);
                }
                */
            }
            // EXIT ZONE: Fully left (> 8.5m)
            else
            {
                if (hasReachedTarget)
                {
                    hasReachedTarget = false;
                    hasReportedSuccess = false;
                    //myHoldCounter = 0;
                    myHoldCounter = myHoldCounter / 2;  // Keep 50% credit on exit

                    sm.ClearAgentSuccess(this);

                    //Debug.Log($"<color=orange>{name} EXITED Safety Zone ({distanceToCurrentTarget:F1}m) -> Starting Grace Period.</color>");
                }
            }

            // === PRIMARY MISSION REWARDS (ALWAYS ACTIVE) ===

            // enable only-if-multi-target logic
            int totalTargets = GetActiveTargetCountSafe();
            bool multiTarget = totalTargets > 1;



            // ═══════════════════════════════════════════════════════════════
            // PROGRESS REWARD (when not at target)
            // ═══════════════════════════════════════════════════════════════

            if (!isAtTarget)
            {
                float progressReward = CalculateProgressReward();
                //rewardComponents["progress"] = (progressReward, 1.0f);
                // ✅ INCREASED: 1.5 → 2.5 to strongly encourage active pursuit
                // Agents were learning to hover passively instead of chasing targets
                //rewardComponents["progress"] = (progressReward, 5.0f);//2.5,5
                rewardComponents["progress"] = (progressReward, 1.0f);   // weak helper alongside range reward
                
                
                // ✅ NEW: Strong velocity bonus when far from target (overcomes proximity penalties)
                if (distanceToCurrentTarget > targetCoverageRadius * 2f && rb != null)  // >16m
                {
                    Vector3 toTarget = (CurrentTarget.position - UAV.position).normalized;
                    float velocityMag = rb.linearVelocity.magnitude;
                    float alignment = Vector3.Dot(rb.linearVelocity.normalized, toTarget);
                    
                    if (alignment > 0.5f && velocityMag > 1f)  // Moving toward target
                    {
                        // Cap speed term at 4 m/s so directional alignment is rewarded without incentivizing max speed dive
                        float distanceScale = Mathf.Clamp01(distanceToCurrentTarget / (EnvironmentRadius * 0.5f));
                        //float velocityBonus = alignment * velocityMag * distanceScale * 0.08f; // Up to +0.8
                        float cappedSpeed = Mathf.Min(velocityMag, 6.0f);
                        float velocityBonus = alignment * cappedSpeed * distanceScale * 0.08f;
                        rewardComponents["far_target_pursuit"] = (velocityBonus, 1.0f);
                       
                        
                    }
                }
            }

            
            rewardComponents["shell"] = (CalculateShellRadiusReward(), 3.0f);   // now range/plateau reward
            // angular_sep: gentle horizontal distribution around holding shell
            rewardComponents["angular_sep"] = (CalculateAngularSeparationReward(), 0.5f);
            // altitude_sep: gentle vertical separation around holding shell
            rewardComponents["altitude_sep"] = (CalculateAltitudeSeparationReward(), 0.5f);
            // ─────────────────────────────────────
            // ✅ COLLISION / BRAKING / SAFETY
            // ─────────────────────────────────────
            float collisions_app= CheckAndApplyCollisions();
            rewardComponents["collisions_app"] = (collisions_app, 0.8f);

            // Keep a safety margin from walls/ground: penalty grows as the gap shrinks below 1 m
           
            float nearestObstacleDist = GetNearestObstacleDistance(3f);   // measured from the UAV's center
            float wallGap = nearestObstacleDist - 0.5f;                    // minus UAV radius (scale 1 → 0.5 m)
            if (wallGap < 1.0f)
                rewardComponents["obstacle_proximity"] = (-0.05f * (1f - Mathf.Clamp01(wallGap / 1.0f)), 1.0f);



            // === TARGET PROXIMITY SHAPING(FINAL APPROACH) === //Velocity-Based
            float targetProximityReward = 0f;
                     
            
            if (CurrentTarget != null && CurrentTarget == lastTarget && distanceToCurrentTarget < float.MaxValue)
            {
                // Calculate approach velocity (only if we have valid previous distance)
                if (lastDistanceToTarget < float.MaxValue && lastDistanceToTarget > 0.001f)
                {
                    // Distance change since last frame
                    float distanceDelta = lastDistanceToTarget - distanceToCurrentTarget;
                   
                    // Protect against very small deltaTime
                    float dt = Mathf.Max(Time.fixedDeltaTime, 0.001f);

                    // Calculate approach velocity (positive = approaching, negative = moving away)
                    float approachVelocity = distanceDelta / dt;
                    float approachNorm = Mathf.Clamp(approachVelocity / velocidadMax, -1f, 1f);  // NORMALIZED
                    // Scale up for stronger signal (10× stronger than before)
                    targetProximityReward = approachNorm * 0.03f;  // Was 0.5f

                    // Clamp to reasonable range
                    //targetProximityReward = Mathf.Clamp(targetProximityReward, -0.5f, 0.5f);
                }

                // Update for next frame
                lastDistanceToTarget = distanceToCurrentTarget;
            }

            // ✅ STRENGTHENED: Idle penalty to discourage passive hovering
            // Agents were waiting for targets to come to them instead of pursuing
            if (distanceToCurrentTarget > targetReachRadius * 2f && rb.linearVelocity.magnitude < 0.1f)
            {
                // Increased from -0.002 to -0.05 (25x stronger)
                rewardComponents["idle_penalty"] = (-0.05f, 1.0f);
            }

            // ✅ ACTION ALIGNMENT BONUS: Help agent learn to move toward target
            // Rewards actions pointing toward target when far from target
            if (!isAtTarget && distanceToCurrentTarget > targetReachRadius * 2f && CurrentTarget != null)
            {
                Vector3 toTarget = (CurrentTarget.position - UAV.position).normalized;
                Vector3 actionDirection = new Vector3(rawAction.x, rawAction.y, rawAction.z);
                
                if (actionDirection.sqrMagnitude > 0.001f)
                {
                    actionDirection = actionDirection.normalized;
                    
                    // Measure how aligned the action is with target direction
                    float targetAlignment = Vector3.Dot(actionDirection, toTarget);
                    
                    // Bonus for actions pointing toward target
                    if (targetAlignment > 0.3f)
                    {
                        // Strong bonus when moving toward target (helps training)
                        float alignmentBonus = (targetAlignment - 0.3f) / 0.7f;  // Normalized [0..1]
                        rewardComponents["action_target_alignment"] = (alignmentBonus * 0.15f, 1.0f);
                    }
                    else if (targetAlignment < -0.3f)
                    {
                        // Penalty for actions away from target (gentle, not blocking movement)
                        rewardComponents["action_target_misalignment"] = (targetAlignment * 0.03f, 0.5f);  // Very gentle
                    }
                }
            }


            // Add to reward components with increased weight

            //rewardComponents["target_proximity"] = (targetProximityReward*2f,1.0f);  // Was 0.20f


            Vector3 agentVelocity = UAV.GetComponent<Rigidbody>()?.linearVelocity ?? Vector3.zero;
            Vector3 dirToTarget = (CurrentTarget.position - UAV.position).normalized;

            // Velocity Alignment – rewards moving toward target
            /*if (rb.linearVelocity.magnitude > 0.1f && !isAtTarget)  // ← Only when NOT at target
            {
                Vector3 toTarget = (CurrentTarget.position - UAV.position).normalized;

                // Use NORMALIZED for consistent [-1, +1] range
                float v_alignment = Vector3.Dot(rb.linearVelocity.normalized, toTarget);
                float velReward = v_alignment * 0.15f;  // [-0.15, +0.15]

                rewardComponents["approach_velocity_alignment"] = (velReward, 0.15f);
            }*/

            if (sm != null && sm.isAlmostFullCoverage)
            {
                float bonus = sm.almostThereBonusPerAgent;
                //rewardComponents["almost_full_coverage"] = (bonus, 1.0f);
                rewardComponents["almost_full_coverage"] = (bonus, collectiveWeight);
            }
            // Empty target pioneer reward — stabilization-gated
            if (sm != null && sm.CurrentEmptyTargetIndices.Contains(this.CurrentTargetIndex))
            {
                float pioneerBonus = 0f;

                float speed = rb.linearVelocity.magnitude;   // requires Rigidbody rb
                const float maxStabilizedSpeed = 0.5f; // m/s

                // Only reward stabilized agents
                if (speed < maxStabilizedSpeed)
                {
                    pioneerBonus = 0.08f;//0.12

                    if (distanceToCurrentTarget < targetCoverageRadius)
                        pioneerBonus += 0.10f;//0.15

                    if (distanceToCurrentTarget < targetReachRadius)
                        pioneerBonus += 0.15f;//0.30
                }

                //pioneerBonus = Mathf.Clamp(pioneerBonus, 0f, 1f);
                float speedFactor = Mathf.Clamp01(1f - (speed / 1.5f));
                pioneerBonus *= speedFactor;


                //rewardComponents["empty_target_coverage"] = (pioneerBonus, 1.0f);
                rewardComponents["empty_target_coverage"] = (pioneerBonus, collectiveWeight);
            }

            /*if (sm != null && sm.CurrentEmptyTargetIndices.Contains(this.CurrentTargetIndex))
            {
                float pioneerBonus = 0.12f;
                if (distanceToCurrentTarget < targetCoverageRadius) pioneerBonus += 0.15f;
                if (distanceToCurrentTarget < targetReachRadius) pioneerBonus += 0.30f;
                pioneerBonus = Mathf.Clamp(pioneerBonus, 0f, 1f);
                rewardComponents["empty_target_coverage"] = (pioneerBonus, 1.0f);
            }*/



            // swarm success  from swarm manager

            if (sm != null && sm.isSwarmSuccessAchievedThisFrame && !receivedSwarmJackpot)
            {
                receivedSwarmJackpot = true;

                float jackpotReward = sm.GetCollectiveSuccessReward();

                // Optional mild time shaping (already bounded)
                jackpotReward *= sm.currentEpisodeTimeBonus;

                // ✅ FIX: Cap jackpot to prevent dominating other rewards
                jackpotReward = Mathf.Min(jackpotReward, 0.5f);


                Debug.Log($"<color=green>{name} RECEIVED SWARM JACKPOT: {jackpotReward:F2}</color>");

                //rewardComponents["swarm_jackpot"] = (jackpotReward, 1.0f);
                rewardComponents["swarm_jackpot"] = (jackpotReward, collectiveWeight);
            }

            //rewardComponents["alive"] = (1.0f, 0.01f);  //// survival / alive reward
            // ═══════════════════════════════════════════════════════════════
            // TIME PRESSURE: Penalize being far from target, reward being AT target
            // ═══════════════════════════════════════════════════════════════

            if (!isAtTarget)
            {
                // Urgency increases over episode
                float episodeProgress = (float)StepCount / MaxStep;
                float basePressure = Mathf.Lerp(-0.002f, -0.008f, episodeProgress);  // Slightly reduced max

                float maxEnvDistance = PIEAS_UAV.EnvironmentRadius * 1.2f;  // ← safe and consistent
                // Less pressure when close
                float distFactor = Mathf.Clamp01(distanceToCurrentTarget / maxEnvDistance);

                // Final pressure
                float timePressure = basePressure * distFactor;
                rewardComponents["time_pressure"] = (timePressure, 1.0f);
            }
            else
            {
                // ✅ At target: No time pressure (holding is free!)
                rewardComponents["time_pressure"] = (0f, 1.0f);
            }

            rewardComponents["altitude_penalty"] = (altitudePenalty, 1.0f);

            if (emergencyBonusSteps > 0)
            {
                rewardComponents["emergency_assignment"] = (emergencyBonusPerStep, 1.0f);
                emergencyBonusSteps--;
            }

            if (scheduledBonusSteps > 0)
            {
                rewardComponents["scheduled_bonus"] = (scheduledBonusPerStep, 1.0f);
                scheduledBonusSteps--;
            }

            // === ENTROPY/CONFIDENCE PENALTY ===
            // Penalize uncertain/random actions
            if (Academy.IsInitialized)
            {
                // Get policy entropy from BehaviorParameters
                var behaviorParams = GetComponent<Unity.MLAgents.Policies.BehaviorParameters>();
                if (behaviorParams != null)
                {
                    // Higher entropy = more random = penalty
                    float entropyPenalty = -GetCurrentEntropy() * 0.1f;
                    //rewardComponents["entropy_penalty"] = (entropyPenalty, 0.05f);
                }
            }
       
            // === Log proximity stats EVERY STEP (not every 200 steps) ===
            if (Academy.IsInitialized)
            {
                float avgPenalty = proxSamples > 0 ? (proxPenaltyAccum / proxSamples) : 0f;
                //float minDist = float.IsPositiveInfinity(minDSeenThisWindow) ? 0f : minDSeenThisWindow;
                float avgObstaclePenalty = totalObstacleCollisionsThisEpisode > 0 ? (totalObstaclePenaltyThisEpisode / totalObstacleCollisionsThisEpisode) : 0f;
                
                var stats = Academy.Instance.StatsRecorder;

                stats.Add("collision/avg_penalty", Mathf.Clamp(avgPenalty, -0.3f, 0f));
                // Previously, "no neighbor in range" logged as 0, colliding with "agents overlapping".
                //if (!float.IsPositiveInfinity(minDSeenThisWindow))
                    //stats.Add("collision/min_distance_to_teammate", minDSeenThisWindow);
                // else: skip — no neighbor observed this window, nothing meaningful to record
                
                // stats.Add("collision/min_distance_to_teammate", minDist);

                //stats.Add("collision/obstacle_count", totalObstacleCollisionsThisEpisode);
                stats.Add("collision/while_holding", collisionsWhileHolding);
                stats.Add("collision/while_transit", collisionsWhileTransit);
                // Normalized: contacts per step, to control for episode-length growth
                float epLenSteps = Mathf.Max(1f, StepCount);
                stats.Add("collision/obstacle_rate", totalObstacleCollisionsThisEpisode / epLenSteps);
                stats.Add("collision/obstacle_avg_penalty", Mathf.Clamp(avgObstaclePenalty, -1.0f, 0f));//-0.3

                // ── SEPARATION PENALTY diagnostics (Fix 1) ──
                // total_penalty: cumulative this episode (more negative = more crowding). FLAT ZERO => penalty not firing (scale=0 or unwired).
                stats.Add("separation/total_penalty", totalSeparationPenaltyThisEpisode);
                // penalty_per_step: length-normalized; should trend TOWARD ZERO as agents learn to space out.
                stats.Add("separation/penalty_per_step", totalSeparationPenaltyThisEpisode / epLenSteps);
                // violation_fraction: fraction of steps agents were closer than minUAVSeparation. Should FALL over training.
                stats.Add("separation/violation_fraction", separationPenaltyStepsThisEpisode / epLenSteps);
                                // ===== INTER-AGENT (UAV-UAV) COLLISIONS =====
                // Rising-edge distinct approach events (NOT time-spent-close), split by phase.
                stats.Add("collision/inter_agent_count", interAgentCollisionsThisEpisode);
                stats.Add("collision/inter_agent_rate", interAgentCollisionsThisEpisode / epLenSteps);
                stats.Add("collision/inter_agent_while_holding", interAgentWhileHolding);
                // Transit contacts are the real safety signal — this should FALL as avoidance is learned.
                stats.Add("collision/inter_agent_while_transit", interAgentWhileTransit);
                stats.Add("collision/inter_agent_transit_rate", interAgentWhileTransit / epLenSteps);

                // ===== PATH LENGTH (this agent's total trajectory this episode) =====
                stats.Add("path/length", pathLengthThisEpisode);
                // Episode-length-robust: mean distance per decision step (≈ average speed).
                // Flat/decreasing here = not wandering, immune to episode-duration growth.
                stats.Add("path/length_per_step", pathLengthThisEpisode / epLenSteps);

                // ===== PATH EFFICIENCY (anchored at assignment; survives moving targets) =====
                // ideal = straight line from assignment-time agent pos to assignment-time target pos.
                // efficiency = ideal / actual-walked-since-assignment, clamped to [0,1]; 1.0 = perfectly direct.
                if (_haveAssignmentRef && pathLengthSinceAssignment > 0.01f)
                {
                    float idealPath = Vector3.Distance(_assignmentAgentPos, _assignmentTargetPos);
                    float efficiency = Mathf.Clamp01(idealPath / pathLengthSinceAssignment);
                    stats.Add("path/efficiency", efficiency);
                }
                stats.Add("reward_detail/obstacle_penalty_floor", -0.20f);
                stats.Add("reward_detail/collision_penalty_weight", 0.5f);
                stats.Add("reward_detail/approach_ramp_outer", 30f);
                stats.Add("swarm/nearest_mate_relalt_abs", Mathf.Abs(nearestTeammateRelAlt));
                
                
                // ===== CONTACT DURATION DISTRIBUTION (diagnostic: brief brush vs sustained grind) =====
                if (totalContactsEnded > 0)
                {
                    float avgDur = (float)sumContactDuration / totalContactsEnded;
                    stats.Add("contact/avg_duration", avgDur);
                    int brief = contactDurationBuckets[1] + contactDurationBuckets[2];
                    int sustained = 0;
                    for (int b = 5; b <= 15; b++) sustained += contactDurationBuckets[b];
                    stats.Add("contact/frac_brief_1to2", (float)brief / totalContactsEnded);
                    stats.Add("contact/frac_sustained_5plus", (float)sustained / totalContactsEnded);
                }
                if (alignSamples > 0)
                {
                    stats.Add("contact/cmd_dot_normal_world", (float)(sumCmdDotNormalWorld / alignSamples));
                    stats.Add("contact/cmd_dot_normal_local", (float)(sumCmdDotNormalLocal / alignSamples));
                    stats.Add("contact/vel_dot_normal",       (float)(sumVelDotNormal   / alignSamples));
                    stats.Add("contact/target_dot_normal", (float)(sumTargetDotNormal / alignSamples));
                }
                if (alignSamplesAtDecision > 0)
                {
                    stats.Add("contact/cmd_dot_normal_atdecision",
                              (float)(sumCmdDotNormalWorldAtDecision / alignSamplesAtDecision));
                }

                // NOTE: Accumulators reset at OnEpisodeBegin (not here)
            }

            int episodeNum = Academy.IsInitialized ? Academy.Instance.EpisodeCount : 0;

            // === VORONOI COMPLIANCE REWARD ===
            string tag = PolicyTag();
            // Voronoi guidance in BOTH modes - access through SwarmManager
            if (voronoiSystem != null)
            {
                // ✅ BALANCED: 2.0× weight for stable learning
                // Penalty range: -0.30 to -1.0 (moderate enforcement)
                // Too weak (0.8×) = ignored, Too strong (3.0×/10.0×) = training collapse
                float voronoiReward = CalculateVoronoiGuidanceReward();

                if (useDecentralizedExecution)
                {
                    // ✅ TEMPORARY BOOST: Stronger Voronoi during early training to spread agents
                    // After 50k steps, reduce to allow swarm formation
                    float voronoiWeight = 1.5f;  // Default for swarm formation//0.20
                    
                    if (Academy.Instance != null && Academy.Instance.TotalStepCount < 50000)
                    {
                        voronoiWeight = 2.5f;  // Stronger guidance to spread agents early//0.60
                    }
                    
                    rewardComponents["voronoi_guidance"] = (voronoiReward, voronoiWeight * voronoiGuidanceWeight);
                }
                else
                {
                    // CTCE mode: Full compliance enforcement
                    rewardComponents["voronoi_compliance"] = (voronoiReward, 0.40f);
                }
                // ✅ ADD THIS: Log Voronoi alignment metric
                if (Academy.IsInitialized && StepCount % 50 == 0)
                {
                    int voronoiTarget = voronoiSystem.GetVoronoiTargetForAgent(this);
                    int actualTarget = CurrentTargetIndex;

                    bool aligned = (voronoiTarget >= 0 && actualTarget >= 0 && voronoiTarget == actualTarget);

                    // Log alignment
                    Academy.Instance.StatsRecorder.Add($"ctde/{tag}_voronoi_alignment", aligned ? 1f : 0f);

                    // Additional debug metrics
                    Academy.Instance.StatsRecorder.Add("ctde/voronoi_target_valid", voronoiTarget >= 0 ? 1f : 0f);
                    
                    Academy.Instance.StatsRecorder.Add($"ctde/voronoi_reward_value", voronoiReward);
                    if (voronoiTarget >= 0)
                    {
                        int freshNearest = ComputeNearestTargetIndex();
                        bool stale = (voronoiTarget != freshNearest);
                        Academy.Instance.StatsRecorder.Add("ctde/voronoi_recommendation_stale", stale ? 1f : 0f);
                    }
                    
                    //float dist = GetCachedDistanceToTarget();
                    //var stats = Academy.Instance.StatsRecorder;

                    //stats.Add("agent/distance_to_target", dist);
                    //stats.Add("agent/within_success_zone", (dist <= targetReachRadius) ? 1f : 0f);      // <3m targetReachRadius=agentsuccessradis
                    //stats.Add("agent/within_coverage_zone", (dist <= targetCoverageRadius) ? 1f : 0f);  // <8m
                    //stats.Add("agent/within_voronoi_zone", (dist <= voronoiCoverageRadius) ? 1f : 0f);  // <12m
                    
                }
                
            }

            if (StepCount % 100 == 0 && CurrentTarget != null)
            {
                var targetSensor = CurrentTarget.GetComponent<MovingTargetWithSensors>();
                Vector3 targetVel = targetSensor?.GetTargetVelocity() ?? Vector3.zero;
                Vector3 agentVel = rb?.linearVelocity ?? Vector3.zero;

                // Calculate closing speed
                Vector3 toTarget = (CurrentTarget.position - UAV.position).normalized;
                float agentApproach = Vector3.Dot(agentVel, toTarget);
                float targetApproach = Vector3.Dot(targetVel, toTarget);  // Negative if moving away
                float closingSpeed = agentApproach - targetApproach;

                float dist = Vector3.Distance(UAV.position, CurrentTarget.position);
                float timeToReach = closingSpeed > 0 ? dist / closingSpeed : float.MaxValue;

                //Debug.Log($"[{name}] Dist: {dist:F1}m | Closing: {closingSpeed:F1} m/s | " +
                          //$"Time to reach: {(timeToReach < 100 ? timeToReach.ToString("F1") + "s" : "NEVER")}");
            }

            // ═══════════════════════════════════════════════════════════════
            // ✅ UNIFIED SWITCH REWARD (calculated in HandleDecentralizedTargetSelection)
            // No additional logic needed here - all switch scoring done in one place
            // ═══════════════════════════════════════════════════════════════

            // ═══════════════════════════════════════════════════════════════
            // SENSOR-BASED REWARDS (GPS BEARING, COMMUNICATION, OBSTACLES)
            // All calculated once and added to rewardComponents
            // ═══════════════════════════════════════════════════════════════

            float bearingReward = CalculateGPSBearingReward();
            float commReward = GetCommunicationRewardSafe();
            
            // Context-aware weighting using EXISTING state variables
            bool hasGPS = (currentGPSData.horizontalAccuracy > 0 && currentGPSData.horizontalAccuracy < 20f);
            bool inFormation = (GetNearbyUAVCount() > 0);
            


            // Apply weights based on context (not stages)
            rewardComponents["bearing"] = (bearingReward, hasGPS ? 0.15f : 0.0f);//0.02
            rewardComponents["communication"] = (commReward, inFormation ? 0.05f : 0.0f);

            // ✅ ADD OBSTACLE PENALTY AT THE END (after all modifications)

            // Weight: Based on penalty (context-aware)
            float obstacleWeight = hasPenalty ? 0.15f : 0.05f;
            // Difficult target bonus: Based on ground truth
            if (isAtTarget && nearObstacles)
            {
                rewardComponents["difficult_target_bonus"] = (0.10f, 1.0f);
            }
            if (Mathf.Abs(obstaclePenalty) > 0.001f)
            {
                
                rewardComponents["obstacle_avoidance"] = (obstaclePenalty, obstacleWeight);
            }


            /*if (Stage1)
            {
                rewardComponents["bearing"] = (CalculateGPSBearingReward(), 0.02f);
            }

            //stage-2: maintain communication distance
            if (Stage2)
            {
                rewardComponents["communication"] = (GetCommunicationRewardSafe(), 0.05f);//0.1
            }
            
            
            bool collision = false;
            
            //stag-3: avoid obstacles
            if (Stage3)
            {
                // ✅ REMOVED DUPLICATE: obstaclePenalty already calculated above
                // Urban Courage Logic: If altitude is below rooftop level (16m), reduce wall penalty
                if (UAV.position.y < 16.0f)
                {
                    // Reduce "fear of walls" by 60% so they don't flee to rooftops
                    obstaclePenalty *= 0.4f;
                    // Update the component since we modified the penalty
                    rewardComponents["obstacle_penalty"] = (obstaclePenalty, 1.0f);
                }
                collision = CheckCollisionSafe();
            }*/

            // 2. Determine boolean flags AFTER calculations
            bool boundaryViolated = boundaryPenalty < -1e-4f;
            bool proximityViolated = contextProximityReward > 1e-4f;
            bool obstacleViolated = obstaclePenalty < -1e-4f;

            bool collision = false;

           
            float safetyPenalty = 0f;
            collision = CheckCollisionSafe();

            if (collision) safetyPenalty += -0.20f;
            if (obstacleViolated) safetyPenalty += -0.02f;
            //if (proximityViolated) safetyPenalty += -0.01f;  //similar to condition : Teammate proximity in CalculateContextAwareProximityReward()
            if (boundaryViolated) safetyPenalty += -0.015f;

            safetyPenalty = Mathf.Clamp(safetyPenalty, -1.5f, 0f);

            rewardComponents["safety"] = (safetyPenalty, 0.05f);


            // ============================================
            // VALIDATION & NORMALIZATION
            // ============================================

            foreach (var kv in rewardComponents.ToList())
            {
                if (float.IsNaN(kv.Value.value) || float.IsInfinity(kv.Value.value))
                {
                    Debug.LogWarning($"{name}: Reward {kv.Key} invalid: {kv.Value.value}");
                    rewardComponents[kv.Key] = (0f, kv.Value.weight); // Zero out invalid
                }
            }

            // --- Combine rewards: ADDITIVE METHOD ---
            

            foreach (var component in rewardComponents)
            {
                finalStepReward += (component.Value.value * component.Value.weight);
            }

           
            // Check the NEW variable (finalStepReward) for validity
            if (float.IsNaN(finalStepReward) || float.IsInfinity(finalStepReward))
            {
                Debug.LogWarning($"{name}: finalStepReward invalid (NaN/Inf). Resetting to 0.");
                finalStepReward = 0f;
            }
            // System error penalty (if any)
            if (Mathf.Abs(currentStepErrorPenalty) > 0.001f)
            {
                // Consolidate all system/logic errors into one signal
                rewardComponents["system_error_penalty"] = (currentStepErrorPenalty, 1.0f);

                // IMPORTANT: Reset so the penalty doesn't "leak" into the next step
                currentStepErrorPenalty = 0f;
            }

            // ═══════════════════════════════════════════════════════════════
            // SEPARATE: PPO vs Island Migration Handling
            // ═══════════════════════════════════════════════════════════════

            // 1. Store RAW reward for Island Migration (before normalization)
            float rawStepReward = finalStepReward;
            totalStepReward += rawStepReward;  // ✅ ONLY add once, use raw for Island Migration



            // 2. Apply TEMPORAL SCALING based on reward frequency & decompose into 3 CB-MARL channels
            float normalizedReward = 0f;
            float stepTargetReward = 0f;
            float stepCollisionReward = 0f;
            float stepFormationReward = 0f;

            foreach (var component in rewardComponents)
            {
                float value = component.Value.value * component.Value.weight;
                string key = component.Key;
                float scaledVal = 0f;

                // FATAL events: building crash and target ram are scaled the same way
                if (key == "building_crash" || key == "collisions_app")
                {
                    scaledVal = value / 2f;
                }
                // DENSE rewards (every step) - divide by 2
                else if (key.Contains("progress") || key.Contains("approach") || key.Contains("proximity") ||
                    key.Contains("velocity") || key.Contains("drift") || key.Contains("bearing") ||
                    key.Contains("obstacle") || key.Contains("boundary") || key.Contains("safety") ||
                    key.Contains("altitude") || key.Contains("alive") || key.Contains("hold_stability") ||
                    key.Contains("hold_precision") || key.Contains("building") || key.Contains("staying") ||
                    key.Contains("grace_warning") || key.Contains("abandon"))
                {
                    scaledVal = value / 2f;
                }
                // TERMINAL rewards (once per episode) — divide by 20
                else if (key.Contains("completion") || key.Contains("swarm_jackpot") ||
                         key.Contains("re_acquired") || key.Contains("bad_switch") || key.Contains("good_switch"))
                {
                    scaledVal = value / 20f;
                }
                // COOPERATIVE rewards (team-based, intermittent) - divide by 5
                else if (key.Contains("target_quality") || key.Contains("voronoi") ||
                         key.Contains("empty_target") || key.Contains("almost_full") ||
                         key.Contains("communication") || key.Contains("emergency") || key.Contains("scheduled"))
                {
                    scaledVal = value / 5f;
                }
                // DEFAULT (unknown components) - divide by 5
                else
                {
                    scaledVal = value / 5f;
                }

                normalizedReward += scaledVal;

                // Route into the 3 orthogonal CB-MARL reward channels:
                // 1) Collision & Safety (R_collision)
                // 2) DWV Guidance & Target Allocation (R_DWV)
                // 3) Target Navigation & Holding (R_target)
                if (key == "building_crash" || key == "collisions_app" ||
                    key.Contains("collision") || key.Contains("obstacle") ||
                    key.Contains("building") || key.Contains("boundary") ||
                    key.Contains("altitude") || key.Contains("safety") ||
                    key.Contains("stuck") || key.Contains("escape"))
                {
                    stepCollisionReward += scaledVal;
                }
                else if (key.Contains("voronoi") ||
                         key.Contains("empty_target") || key.Contains("almost_full") ||
                         key.Contains("target_coverage_bonus") || key.Contains("swarm_jackpot") ||
                         key.Contains("good_switch") || key.Contains("bad_switch") ||
                         key.Contains("target_switch") ||
                         key.Contains("grace_warning") || key.Contains("abandon") ||
                         key.Contains("emergency") || key.Contains("scheduled"))
                {
                    stepFormationReward += scaledVal; // R_DWV (DWV Guidance & Target Allocation channel)
                }
                else
                {
                    stepTargetReward += scaledVal;
                }
            }
            
            // 2. Clamp and scale the normalized reward and the 3 CB-MARL channels identically
            normalizedReward *= 0.1f;
            normalizedReward = Mathf.Clamp(normalizedReward, -1f, 1f);

            stepTargetReward = Mathf.Clamp(stepTargetReward * 0.1f, -1f, 1f);
            stepCollisionReward = Mathf.Clamp(stepCollisionReward * 0.1f, -1f, 1f);
            stepFormationReward = Mathf.Clamp(stepFormationReward * 0.1f, -1f, 1f);

            cbLatchedTargetReward += stepTargetReward;
            cbLatchedCollisionReward += stepCollisionReward;
            cbLatchedFormationReward += stepFormationReward;

            if (Academy.IsInitialized && StepCount % 20 == 0)
            {
                var st = Academy.Instance.StatsRecorder;
                st.Add("cb/reward_target", stepTargetReward);
                st.Add("cb/reward_collision", stepCollisionReward);
                st.Add("cb/reward_dwv", stepFormationReward);
                st.Add("cb/reward_composite", normalizedReward);
            }

            // 3. Send normalized reward to PPO
            AddReward(normalizedReward);
            if (pendingCrash)
            {
                pendingCrash = false;
                ExecuteCrash();
                return;
            }

            // ✅ DEBUG: Log reward breakdown every 50 steps
            if (DebugMode && StepCount % 50 == 0)
            {
                string rewardLog = $"[{name}] REWARD_BREAKDOWN:\n";
                float totalWeighted = 0f;
                foreach (var comp in rewardComponents)
                {
                    float weighted = comp.Value.value * comp.Value.weight;
                    totalWeighted += weighted;
                    rewardLog += $"  {comp.Key}: value={comp.Value.value:F4} weight={comp.Value.weight:F2} weighted={weighted:F4}\n";
                }
                rewardLog += $"  FINAL: raw={rawStepReward:F4} normalized={normalizedReward:F4}";
                Debug.Log(rewardLog);
            }

            // 4. Logging (every 100 steps)
            /*if (enableRewardDebug && StepCount % 100 == 0)
            {
                Debug.Log($"[{name}] Raw: {rawStepReward:F3} → Normalized: {normalizedReward:F3} → TotalEpisode: {totalStepReward:F3}");
            }*/


            // Update your tracker for debugging
            //totalStepReward += finalStepReward; //Accumulate for Island Model Metrics


            // === UPDATE STATE FOR NEXT STEP ===
            UpdatePreviousDistance();

            lastTarget = CurrentTarget;
            PreviousTargetIndex = CurrentTargetIndex;

            //this is only for debugging
            rewardAccum += Mathf.Abs(finalStepReward);
            rewardSamples++;

            // Log details every 200 steps
            if (StepCount % 200 == 0 && enableRewardDebug && Academy.IsInitialized)
            {
                foreach (var kv in rewardComponents)
                {
                    Academy.Instance.StatsRecorder.Add($"reward_components/{kv.Key}", kv.Value.value);
                }
                Academy.Instance.StatsRecorder.Add("reward/normalized_total", finalStepReward);
            }
            // === TENSORBOARD LOGGING (every 50 steps to reduce overhead) ===
            if (Academy.IsInitialized && StepCount % 50 == 0)
            {
                var stats = Academy.Instance.StatsRecorder;

                // 1. Reward budget breakdown
                float missionSum = 0f, safetySum = 0f, coordSum = 0f;

                /*foreach (var kv in rewardComponents)
                {
                    float weighted = kv.Value.value * kv.Value.weight;

                    // Categorize by component name
                    if (kv.Key.Contains("proximity") || kv.Key.Contains("target") || kv.Key.Contains("success"))
                        missionSum += weighted;
                    else if (kv.Key.Contains("boundary") || kv.Key.Contains("collision") || kv.Key.Contains("uav"))
                        safetySum += weighted;
                    else
                        coordSum += weighted;
                }*/
                foreach (var kv in rewardComponents)
                {
                    float weighted = kv.Value.value * kv.Value.weight;

                    // Categorize by component name.
                    // MISSION = task-completion rewards (reaching, approaching, holding targets).
                    if (kv.Key.Contains("proximity")   || kv.Key.Contains("target")   ||
                        kv.Key.Contains("success")      || kv.Key.Contains("approach") ||
                        kv.Key.Contains("progress")     || kv.Key.Contains("hold")     ||
                        kv.Key.Contains("completion")   || kv.Key.Contains("staying")  ||
                        kv.Key.Contains("pursuit")      || kv.Key.Contains("building_hold") ||
                        kv.Key.Contains("re_acquired")  || kv.Key.Contains("coverage")  ||
                        kv.Key.Contains("shell")        || kv.Key.Contains("angular"))
                        missionSum += weighted;
                    // SAFETY = collision / boundary / separation penalties.
                    else if (kv.Key.Contains("boundary")    || kv.Key.Contains("collision") ||
                             kv.Key.Contains("uav")          || kv.Key.Contains("obstacle")  ||
                             kv.Key.Contains("altitude")     || kv.Key.Contains("overcrowd") ||
                             kv.Key.Contains("drift")        || kv.Key.Contains("abandon"))
                        safetySum += weighted;
                    // COORDINATION = swarm/sync/voronoi/velocity-matching/alignment.
                    else
                        coordSum += weighted;
                }

                stats.Add("reward/mission_component", missionSum);
                stats.Add("reward/safety_component", safetySum);
                stats.Add("reward/coordination_component", coordSum);
                //stats.Add("debug/tracking_reward", trackingReward);
                //stats.Add("debug/safety_penalty", safetyValue);
                //stats..Add("debug/final_reward", finalStepReward);

                // 2. Safety metrics
                float minInterUAVDist = CalculateMinInterUAVDistance();  // You'll need to add this helper
                stats.Add("safety/mean_nearest_neighbor_distance", minInterUAVDist);

                float boundaryDist = PIEAS_UAV.EnvironmentRadius - UAV.position.magnitude;
                stats.Add("safety/distance_to_boundary", boundaryDist);

                // 3. Coordination metrics
                //int coveredTargets = sm.GetCoveredTargetCount();  // Add this to SwarmManager if missing
                //float coverageRatio = (float)coveredTargets / sm.GetTargetCount();
                //float load_balance = sm.GetLoadBalanceScore();
                //stats.Add("coordination/target_coverage", coverageRatio);
                //stats.Add("coordination/load_balance", load_balance);
            }

            // === LESS FREQUENT LOGGING (every 200 steps) ===
            if (Academy.IsInitialized && StepCount % 200 == 0)
            {
                var stats = Academy.Instance.StatsRecorder;

                // Detailed per-component logging
                foreach (var kv in rewardComponents)
                {
                    stats.Add($"reward_detail/{kv.Key}_raw", kv.Value.value);
                    stats.Add($"reward_detail/{kv.Key}_weighted", kv.Value.value * kv.Value.weight);
                }
            }

            // Periodic logging
            if (Academy.IsInitialized && StepCount % 50 == 0)
            {
                // 1. Distance to nearest target (any target)
                float nearestDist = sm.GetNearestTargetDistance(transform.position);
                Academy.Instance.StatsRecorder.Add("env/nearest_distance", nearestDist);
                Academy.Instance.StatsRecorder.Add("env/nearest_distance_norm", nearestDist / PIEAS_UAV.EnvironmentRadius);

                // 2. Distance to assigned target (YOUR CurrentTarget) - YOU ALREADY CALCULATE THIS!
                float assignedDist = GetCachedDistanceToTarget();
                Academy.Instance.StatsRecorder.Add("agent/distance_to_assigned_target", assignedDist);
                Academy.Instance.StatsRecorder.Add("agent/distance_to_assigned_norm", assignedDist / PIEAS_UAV.EnvironmentRadius);

                // 3. Assignment gap diagnostic
                if (assignedDist < float.MaxValue) // Valid distance
                {
                    float gap = assignedDist - nearestDist;
                    Academy.Instance.StatsRecorder.Add("diagnostic/assignment_gap", Mathf.Max(0, gap));

                    // 4. Hovering detection
                    if (CurrentTarget != null)
                    {
                        bool hovering = (assignedDist < targetReachRadius * 2f) &&
                                       (assignedDist > targetReachRadius);
                        Academy.Instance.StatsRecorder.Add("behavior/hovering", hovering ? 1f : 0f);
                    }
                }
                
                float currentEntropy = GetCurrentEntropy();
                Academy.Instance.StatsRecorder.Add("policy/action_entropy", currentEntropy);

                // 5. Approach velocity (key metric for proactive behavior!)
                
                if (CurrentTarget != null && UAV != null)
                {
                    Rigidbody rb = UAV.GetComponent<Rigidbody>();
                    if (rb != null)
                    {
                        Vector3 currentAgentVelocity = rb.linearVelocity;  // ⭐ Changed from 'velocity'
                        Vector3 targetDirection = (CurrentTarget.position - UAV.position).normalized;
                       
                        // Positive when moving toward target, negative when moving away
                        float approachVel = Vector3.Dot(currentAgentVelocity, targetDirection);
                        Academy.Instance.StatsRecorder.Add("agent/approach_velocity", approachVel);

                        // 6. Speed magnitude
                        Academy.Instance.StatsRecorder.Add("agent/speed", currentAgentVelocity.magnitude);

                        // 7. Pursuing status (actively moving toward target)
                        bool pursuing = approachVel > 0.1f &&
                                       distanceToCurrentTarget > targetReachRadius;
                        Academy.Instance.StatsRecorder.Add("agent/is_pursuing", pursuing ? 1f : 0f);

                        // 8. Waiting status (stationary while far from target)
                        bool waiting = agentVelocity.magnitude < 0.5f &&
                                      distanceToCurrentTarget > targetReachRadius * 2f;
                        Academy.Instance.StatsRecorder.Add("agent/is_waiting", waiting ? 1f : 0f);

                        // 9. Time to target estimate (if moving toward it)
                        if (approachVel > 0.1f)
                        {
                            float estimatedTimeToTarget = distanceToCurrentTarget / approachVel;
                            Academy.Instance.StatsRecorder.Add("agent/estimated_time_to_target",
                                Mathf.Clamp(estimatedTimeToTarget, 0f, 300f));  // Cap at 5 minutes
                        }

                        // 10. Velocity alignment with target direction
                        if (agentVelocity.magnitude > 0.1f)
                        {
                            float velocityAlignment = Vector3.Dot(agentVelocity.normalized, dirToTarget);
                            Academy.Instance.StatsRecorder.Add("agent/velocity_alignment", velocityAlignment);
                           
                        }

                    }
                }
            }
            
        }
        
        catch (System.Exception e)
        {
            //Debug.LogError($"{name}: Error calculating rewards: {e.Message}");

            //Debug.LogError($"{name}: Exception in OnActionReceived: {e.Message}\n{e.StackTrace}");
            isStateValid = false;
            
            currentStepErrorPenalty = -0.1f;
            endedThisStep = true;

            //EndEpisodeWithLog("exception_in_OnActionReceived");
            
            Debug.LogException(e);
            throw;
        }
        
        // ✅ Log CTDE metrics at end of every step (guaranteed to run)
        if (useDecentralizedExecution && Unity.MLAgents.Academy.IsInitialized)
        {
            string tag = PolicyTag();
            // Log every step for switch_score and cooldown visibility
            if (StepCount % 200 == 0)  // Log every step (no filtering)
            {
                Unity.MLAgents.Academy.Instance.StatsRecorder.Add("ctde/switch_score", lastSwitchScore);
                Unity.MLAgents.Academy.Instance.StatsRecorder.Add("ctde/cooldown", currentCooldown);
            }
            
            // Log other metrics every 10 steps
            if (StepCount % 10 == 0)
            {
                int validTarget = (CurrentTargetIndex >= 0 && CurrentTargetIndex < sm.GetTargetCount()) ? 1 : 0;
                Unity.MLAgents.Academy.Instance.StatsRecorder.Add("ctde/target_valid", validTarget);
                Unity.MLAgents.Academy.Instance.StatsRecorder.Add($"ctde/{tag}_current_target", Mathf.Clamp(CurrentTargetIndex, -1, sm.GetTargetCount()-1));
                Unity.MLAgents.Academy.Instance.StatsRecorder.Add($"ctde/{tag}_hold_counter", myHoldCounter);
                Unity.MLAgents.Academy.Instance.StatsRecorder.Add("swarm/shell_radius_err", Mathf.Abs(GetCachedDistanceToTarget() - shellRadius));
                Unity.MLAgents.Academy.Instance.StatsRecorder.Add("swarm/min_pairwise_angle", _minPairwiseAngle);
                
                // Log that we're in CTDE mode and tracking
                if (CurrentTarget != null)
                {
                    float distToTarget = Vector3.Distance(UAV.position, CurrentTarget.position);
                    Unity.MLAgents.Academy.Instance.StatsRecorder.Add($"ctde/{tag}_distance_to_target", distToTarget);
                }
            }
        }
    }

    private float CoverageUtility(int n, float k)
    {
        return 1f - Mathf.Exp(-n / k);
    }
    /// <summary>
    /// Determines if THIS agent should yield to OTHER agent
    /// Prevents jitter by making yielding deterministic
    /// </summary>
    private bool ShouldIYield(PIEAS_UAV other, PIEAS_UAV_LEARNER otherLearner)
    {
        if (other == null || otherLearner == null) return false;

        // Rule 1: Agent AT target has priority
        if (isAtTarget && !otherLearner.isAtTarget) return false;
        if (!isAtTarget && otherLearner.isAtTarget) return true;

        // Rule 2: Agent CLOSER to target has priority
        float myDist = GetCachedDistanceToTarget();
        float otherDist = otherLearner.CurrentTarget != null
            ? Vector3.Distance(other.UAV.position, otherLearner.CurrentTarget.position)
            : float.MaxValue;

        if (Mathf.Abs(myDist - otherDist) > 2f)
        {
            return myDist > otherDist;  // Farther agent yields
        }

        // Rule 3: Higher hold counter has priority
        if (myHoldCounter != otherLearner.myHoldCounter)
        {
            return myHoldCounter < otherLearner.myHoldCounter;
        }

        // Rule 4: Fallback - Instance ID (deterministic)
        return GetInstanceID() > other.GetInstanceID();
    }
    /// <summary>
    /// REWARD FUNCTION: Teaches PPO about proximity behavior
    /// Same target = formation flying (good)
    /// Different target = separation (good)
    /// </summary>
    private float CalculateContextAwareProximityReward()
    {
        if (sm == null || sm.allUAVs == null || sm.allUAVs.Count < 2) return 0f;
        if (UAV == null || rb == null) return 0f;

        float total = 0f;
        float proximityRadius = minUAVSeparation * 3f;
        float distanceToCurrentTarget = GetCachedDistanceToTarget();
        bool nearTarget = distanceToCurrentTarget < targetReachRadius * 1.5f;

        foreach (var other in sm.allUAVs)
        {
            if (other == null || other == this || other.UAV == null) continue;

            var otherLearner = other.GetComponent<PIEAS_UAV_LEARNER>();
            if (otherLearner == null) continue;

            Vector3 toOther = other.UAV.position - UAV.position;
            float dist = toOther.magnitude;

            if (dist > proximityRadius || dist < 0.1f) continue;

            Vector3 dirToOther = toOther.normalized;

            bool sameTarget = (CurrentTargetIndex >= 0 &&
                               otherLearner.CurrentTargetIndex >= 0 &&
                               CurrentTargetIndex == otherLearner.CurrentTargetIndex);

            if (sameTarget)
            {
                // Same-target COLLISION AVOIDANCE: always active, distance-only, no shell gate.
                // "Am I dangerously close to another UAV?" is independent of shell position.
                // Pure negative repulsion; does NOT impose any preferred spacing —
                // angular_sep and altitude_sep handle distribution. Range floored at 5m for 3m drones.
                float collisionRange = Mathf.Max(minUAVSeparation * 2f, 5f);
                if (dist < collisionRange)
                {
                    float closeness = 1f - (dist / collisionRange);   // 1 at contact, 0 at range
                    total += -0.15f * closeness;
                }
            }
            else
            {
                // DIFFERENT TARGETS: encourage separation between distinct swarms.
                float proximityFactor = 1f - (dist / proximityRadius);
                float penalty = -0.10f * proximityFactor;

                // Stronger if actively approaching.
                if (rb.linearVelocity.magnitude > 0.5f)
                {
                    float incoming = Vector3.Dot(rb.linearVelocity.normalized, dirToOther);
                    if (incoming > 0.3f)
                        penalty *= 1.6f;
                }

                // Asymmetric: reduce if I should yield.
                if (ShouldIYield(other, otherLearner))
                    penalty *= 0.5f;

                // Near target → mild reduction only. Do NOT collapse separation at the target.
                if (nearTarget)
                    penalty *= 0.6f;

                total += penalty;
            }
        }

        return Mathf.Clamp(total, -0.35f, 0.35f);
    }

    // Rewards VERTICAL separation from the nearest same-target teammate, active on the shell.
    // Turns the existing nearestTeammateRelAlt observation into an incentive so agents spread
    // in altitude (the 3D dimension) instead of collapsing to a flat horizontal ring.
    // Needed because 4 agents cannot reach tetrahedral (109.5°) separation in a plane.
    private float CalculateAltitudeSeparationReward()
    {
        if (CurrentTarget == null) return 0f;

        // |relative altitude| to nearest teammate, normalized by the usable band.
        float band = Mathf.Max(maxAltitude - minAltitude, 0.1f);          // ~7m
        float vertSep = Mathf.Clamp01(Mathf.Abs(nearestTeammateRelAlt) * maxAltitude / band);
        // (nearestTeammateRelAlt was stored as delta/maxAltitude, so *maxAltitude recovers metres.)

        // Only pay near the shell — same gate philosophy as angular_sep.
        float dist = Vector3.Distance(transform.position, CurrentTarget.position);
        float shellErr = Mathf.Abs(dist - shellRadius);
        float shellGate = Mathf.Clamp01(1f - shellErr / (shellHalfWidth * 6f));

        // Reward grows with vertical separation, saturating (don't force them to band extremes).
        return 0.12f * vertSep * shellGate;
    }
    
    private int GetActiveTargetCountSafe()
    {
        var sm_1 = sm;
        if (sm_1 != null)
        {
            try
            {
                int c = sm_1.GetTargetCount();
                if (c > 0) return c;
            }
            catch { }
        }
        return 1; // default single target
    }


    private float GetCommunicationRewardSafe()
    {
        try
        {
            //if (!Stage2) return 0f; // Only apply in Stage2
            if (UAV == null) return 0f;

            var histogram = GetHistogramOfAxisDistances(UAV);
            if (histogram != null)
            {
                float commReward = histogram.Sum();
                // Scale from typical range [-0.1, 0.1] to [-1, 1]
                float scaledReward = commReward * 10f;
                //return Mathf.Clamp(scaledReward, -1f, 1f);
                return Mathf.Clamp(scaledReward, -0.01f, 0f);
                
            }
            return 0f;
        }
        catch (System.Exception e)
        {
            Debug.LogWarning($"{name}: Error calculating communication reward: {e.Message}");
            return 0f;
        }
    }

    private void HandleTargetReached()
    {
        // 1. Core Safety Guards
        if (sm == null || UAV == null) return;
        

        if (sm == null || CurrentTarget == null) return;


        if (!hasReachedTarget)
        {
            hasReachedTarget = true;
            targetReachTime = Time.time;
            timeToReachTarget = targetReachTime - episodeStartTime;
        }
        
    }
   
    // R and half-width come from SwarmManager (override-safe), not local fields.
    private float CalculateShellRadiusReward()   // now a RANGE / plateau reward (not a shell)
    {
        if (CurrentTarget == null) return 0f;
        float distance = Vector3.Distance(transform.position, CurrentTarget.position);

        float minRange = 2f;    // inside this = too close
        float maxRange = 8f;    // acceptable band = [minRange, maxRange]

        if (distance > maxRange)
        {
            // APPROACH: ramp reward up toward the band edge (8m). Far-field inward gradient
            // that fixes "stuck at 24m". 0 at coverage radius, +0.4 at maxRange.
            //float t = Mathf.Clamp01((voronoiCoverageRadius - distance) /Mathf.Max(voronoiCoverageRadius - maxRange, 0.1f));
            const float APPROACH_RAMP_OUTER = 30f;   // was voronoiCoverageRadius (12): far-field gradient
            float t = Mathf.Clamp01((APPROACH_RAMP_OUTER - distance) /
                                    Mathf.Max(APPROACH_RAMP_OUTER - maxRange, 0.1f));
            
            return Mathf.Lerp(0f, 0.4f, t);
        }
        else if (distance >= minRange)
        {
            // ACCEPTABLE BAND: FLAT plateau. No preference for closer vs farther inside 2-8m,
            // so agents settle anywhere in the band and stop drifting. Arrangement is left to
            // obstacle + UAV collision avoidance (the environment decides).
            return 0.4f;
        }
        else
        {
            // TOO CLOSE (< minRange): penalty ramps to -0.3 at the target.
            float t = Mathf.Clamp01((minRange - distance) / minRange);
            return Mathf.Lerp(0.4f, -0.3f, t);
        }
    }

   
    /*private float CalculateZonedProximityReward()
    {
        if (CurrentTarget == null) return 0f;

        float distance = Vector3.Distance(transform.position, CurrentTarget.position);

        // Zone 1: Core Success Zone (0 to targetReachRadius = 3m)
        if (distance < targetReachRadius)
        {
            return 0.05f;  // Small continuous reward for being in success zone
        }
        // Zone 2: Approach Zone (3m to 6m - halfway to Voronoi radius)
        else if (distance < targetReachRadius * 2f)
        {
            float t = (distance - targetReachRadius) / targetReachRadius;
            return Mathf.Lerp(0.03f, 0.01f, t);  // Decreasing reward as you move away
        }
        // Zone 3: Coverage Zone (6m to voronoiCoverageRadius = 12m)
        else if (distance < voronoiCoverageRadius)
        {
            float t = (distance - targetReachRadius * 2f) / (voronoiCoverageRadius - targetReachRadius * 2f);
            return Mathf.Lerp(0.01f, 0f, t);  // Minimal reward in outer coverage zone
        }
        // Zone 4: Outside Coverage (> 12m)
        else
        {
            return -0.005f;  // Small penalty for being outside Voronoi coverage
        }
    }*/

    private bool CheckCollisionSafe()
    {
        try
        {
            return Physics.CheckSphere(UAV.position, UAVSize, ObstacleMask);
        }
        catch (System.Exception e)
        {
            Debug.LogWarning($"{name}: Error checking collision: {e.Message}");
            return false; // Assume no collision if check fails
        }
    }

    private void UpdateSensorDataSafe()
    {
        try
        {
            UpdateNavigationData();
        }
        catch (System.Exception e)
        {
            Debug.LogWarning($"{name}: Error updating sensor data: {e.Message}");
            // Continue with fallback navigation
            UpdateFallbackNavigation();
        }
    }


    // ===========================
    // ENHANCED REWARD CALCULATIONS
    // ===========================

    

    private void LogSwarmStatus()
    {
        if (sm != null && StepCount % 1000 == 0) // Log every 1000 steps
        {
            int totalAgents = sm.allUAVs.Count;
            int agentsReachedTarget = 0;
            int agentsOnMyTarget = sm.GetUAVCountForTarget(CurrentTarget);

            foreach (var agent in sm.allUAVs)
            {
                var learnerAgent = agent as PIEAS_UAV_LEARNER;
                if (learnerAgent != null && learnerAgent.HasReachedTarget())
                {
                    agentsReachedTarget++;
                }
            }

            Debug.Log($"{name} - Step {StepCount}: {agentsReachedTarget}/{totalAgents} agents reached targets. {agentsOnMyTarget} agents on my target.");
        }
    }

    private bool HasField(string fieldName)
    {
        try
        {
            var field = this.GetType().GetField(fieldName,
                System.Reflection.BindingFlags.NonPublic |
                System.Reflection.BindingFlags.Public |
                System.Reflection.BindingFlags.Instance);
            return field != null;
        }
        catch
        {
            return false;
        }
    }


    //GPS/IMU FALLBACK NAVIGATION

    private void OnGPSDataReceived(GPSData gpsData)
    {
        try
        {
            currentGPSData = gpsData;

            if (gpsData.isValid)
            {
                lastGPSUpdateTime = Time.time;
                isGPSAvailable = true;
                lastKnownGPSPosition = UAV?.position ?? Vector3.zero;
                UpdateNavigationData();
            }
            else
            {
                Debug.LogWarning($"{name}: Received invalid GPS data");
                HandleGPSLoss();
            }
        }
        catch (System.Exception e)
        {
            Debug.LogError($"{name}: Error processing GPS data: {e.Message}");
            HandleGPSLoss();
        }
    }

    private void OnIMUDataReceived(Vector3 eulerAngles, Vector3 acceleration, Vector3 angularVelocity)
    {
        try
        {
            // Validate IMU data ranges
            if (!IsValidIMUData(eulerAngles, acceleration, angularVelocity))
            {
                Debug.LogWarning($"{name}: Invalid IMU data received, using previous values");
                return;
            }

            currentIMUEuler = eulerAngles;
            currentIMUAccel = acceleration;
            currentIMUAngVel = angularVelocity;

            // Update current heading from IMU
            currentHeading = eulerAngles.y; // Yaw angle represents heading
            UpdateNavigationData();
        }
        catch (System.Exception e)
        {
            Debug.LogError($"{name}: Error processing IMU data: {e.Message}");
        }
    }

    // In PIEAS_UAV_LEARNER.cs, modify the IsValidIMUData method:

    private bool IsValidIMUData(Vector3 euler, Vector3 accel, Vector3 angVel)
    {
        try
        {
            // Check for NaN values in all components
            if (float.IsNaN(euler.x) || float.IsNaN(euler.y) || float.IsNaN(euler.z))
            {
                Debug.LogWarning($"{name}: IMU Euler contains NaN: {euler}");
                return false;
            }
            if (float.IsNaN(accel.x) || float.IsNaN(accel.y) || float.IsNaN(accel.z))
            {
                Debug.LogWarning($"{name}: IMU Acceleration contains NaN: {accel}");
                return false;
            }
            if (float.IsNaN(angVel.x) || float.IsNaN(angVel.y) || float.IsNaN(angVel.z))
            {
                Debug.LogWarning($"{name}: IMU Angular Velocity contains NaN: {angVel}");
                return false;
            }

            // Check for Infinity values
            if (float.IsInfinity(accel.magnitude) || float.IsInfinity(angVel.magnitude))
            {
                Debug.LogWarning($"{name}: IMU data contains Infinity values");
                return false;
            }

            // Euler angle validation (allow for wrapping)
            if (Mathf.Abs(euler.x) > 1000f || Mathf.Abs(euler.y) > 1000f || Mathf.Abs(euler.z) > 1000f)
            {
                Debug.LogWarning($"{name}: IMU Euler angles unreasonably large: {euler}");
                return false;
            }

            // FIXED: Add small tolerance to account for floating-point precision
            const float ACCEL_TOLERANCE = 0.1f; // 0.1 m/s² tolerance
            const float ANGVEL_TOLERANCE = 0.1f; // 0.1 rad/s tolerance

            if (accel.magnitude > (100f + ACCEL_TOLERANCE))
            {
                Debug.LogWarning($"{name}: IMU acceleration too high: {accel.magnitude} > {100f + ACCEL_TOLERANCE}");
                return false;
            }
            if (angVel.magnitude > (50f + ANGVEL_TOLERANCE))
            {
                Debug.LogWarning($"{name}: IMU angular velocity too high: {angVel.magnitude} > {50f + ANGVEL_TOLERANCE}");
                return false;
            }

            return true;
        }
        catch (System.Exception e)
        {
            Debug.LogWarning($"{name}: Exception in IMU validation: {e.Message}");
            return false;
        }
    }

    private void HandleGPSLoss()
    {
        if (Time.time - lastGPSUpdateTime > gpsTimeoutThreshold)
        {
            if (isGPSAvailable)
            {
                Debug.LogWarning($"{name}: GPS signal lost, switching to fallback navigation");
                isGPSAvailable = false;
            }

            // Update fallback navigation
            UpdateFallbackNavigation();
        }
    }

    private void UpdateFallbackNavigation()
    {
        if (CurrentTarget == null || UAV == null) return;

        try
        {
            // Direct vector-based navigation as fallback
            fallbackTargetDirection = (CurrentTarget.position - UAV.position).normalized;
            fallbackDistanceToTarget = Vector3.Distance(UAV.position, CurrentTarget.position);

            // Calculate fallback bearing using direct vector
            Vector3 flatDirection = new Vector3(fallbackTargetDirection.x, 0, fallbackTargetDirection.z);
            if (flatDirection.magnitude > 0.001f)
            {
                float fallbackBearing = Mathf.Atan2(flatDirection.x, flatDirection.z) * Mathf.Rad2Deg;
                if (fallbackBearing < 0) fallbackBearing += 360f;

                // Use fallback bearing if GPS is unavailable
                if (!isGPSAvailable)
                {
                    targetBearing = fallbackBearing;
                    relativeBearing = CalculateBearingError(currentHeading, targetBearing);
                }
            }
        }
        catch (System.Exception e)
        {
            Debug.LogError($"{name}: Error updating fallback navigation: {e.Message}");
        }
    }

    private void UpdateNavigationData()
    {
        if (CurrentTarget == null) return;

        try
        {
            // Check GPS availability
            HandleGPSLoss();

            if (isGPSAvailable && gpsSensor != null)
            {
                // Use GPS navigation
                targetGPSData = gpsSensor.GetGPSForWorldPosition(CurrentTarget.position);

                if (currentGPSData.isValid && targetGPSData.isValid)
                {
                    targetBearing = (float)GPSCoordinates.BearingBetweenCoordinates(
                        currentGPSData.latitude, currentGPSData.longitude,
                        targetGPSData.latitude, targetGPSData.longitude
                    );

                    relativeBearing = CalculateBearingError(currentHeading, targetBearing);
                }
                else
                {
                    UpdateFallbackNavigation();
                }
            }
            else
            {
                // Use fallback navigation
                UpdateFallbackNavigation();
            }
        }
        catch (System.Exception e)
        {
            Debug.LogError($"{name}: Error in UpdateNavigationData: {e.Message}");
            UpdateFallbackNavigation(); // Always fall back on error
        }
    }


    private float CalculateBearingError(float currentHeading, float targetBearing)
    {
        float error = targetBearing - currentHeading;

        // Normalize to -180° to +180° range
        while (error > 180f) error -= 360f;
        while (error < -180f) error += 360f;

        return error;
    }

    private float CalculateFallbackBearingReward()
    {
        if (CurrentTarget == null || UAV == null)
            return 0f;

        try
        {
            Vector3 toTarget = CurrentTarget.position - UAV.position;
            float distanceToTarget = toTarget.magnitude;

            // Bearing guidance is irrelevant very close to target
            if (distanceToTarget < targetReachRadius * 2f)
                return 0f;

            Vector3 targetDir = toTarget.normalized;
            if (targetDir.sqrMagnitude < 1e-6f)
                return 0f;

            // Compute angular error using dot product
            float dot = Vector3.Dot(UAV.forward, targetDir);
            dot = Mathf.Clamp(dot, -1f, 1f);

            float bearingErrorDeg = Mathf.Acos(dot) * Mathf.Rad2Deg;
            float cosError = Mathf.Cos(bearingErrorDeg * Mathf.Deg2Rad); // [-1, 1]

            // Distance-adaptive tolerance (same as GPS version)
            float precisionFactor = Mathf.Clamp01(100f / Mathf.Max(distanceToTarget, 10f));
            float toleranceBase = Mathf.Lerp(15f, 5f, precisionFactor); // 15° far, 5° close

            // Alignment-based reward curve
            float bearingReward = 0f;

            if (bearingErrorDeg <= toleranceBase * 0.5f) // Excellent alignment
                bearingReward = 1.0f;
            else if (bearingErrorDeg <= toleranceBase) // Good alignment
                bearingReward = Mathf.Lerp(1.0f, 0.6f, (bearingErrorDeg - toleranceBase * 0.5f) / (toleranceBase * 0.5f));
            else if (bearingErrorDeg <= toleranceBase * 2f) // Acceptable
                bearingReward = Mathf.Lerp(0.6f, 0.2f, (bearingErrorDeg - toleranceBase) / toleranceBase);
            else if (bearingErrorDeg <= 90f) // Poor alignment
                bearingReward = Mathf.Lerp(0.2f, -0.3f, (bearingErrorDeg - toleranceBase * 2f) / (90f - toleranceBase * 2f));
            else // Very poor (facing away)
                bearingReward = -0.5f - (bearingErrorDeg - 90f) / 90f * 0.5f; // -0.5 to -1.0

            // Optional cosine signal as subtle modifier
            float cosineSignal = Mathf.Clamp(cosError, -0.01f, +0.01f);
            bearingReward += cosineSignal;

            // Clamp final reward to [-1, +1] for consistency
            return Mathf.Clamp(bearingReward, -1f, 1f);
        }
        catch (System.Exception e)
        {
            Debug.LogWarning($"{name}: Bearing reward error: {e.Message}");
            return 0f;
        }
    }
    /*private float CalculateFallbackBearingReward()
    {
        if (CurrentTarget == null || UAV == null)
            return 0f;

        try
        {
            Vector3 toTarget = CurrentTarget.position - UAV.position;
            float distance = toTarget.magnitude;

            // Bearing guidance is irrelevant very close to target
            if (distance < targetReachRadius * 2f)
                return 0f;

            Vector3 targetDir = toTarget.normalized;
            if (targetDir.sqrMagnitude < 1e-6f)
                return 0f;

            // Compute angular error using dot product
            float dot = Vector3.Dot(UAV.forward, targetDir);
            dot = Mathf.Clamp(dot, -1f, 1f);

            float bearingErrorDeg = Mathf.Acos(dot) * Mathf.Rad2Deg;
            float cosError = Mathf.Cos(bearingErrorDeg * Mathf.Deg2Rad); // [-1, 1]

            // --- Reward shaping (bounded) ---
            float bearingRewardRaw =
                0.4f * Mathf.Max(0f, cosError) +                    // smooth guidance
                (bearingErrorDeg < 25f ? 0.3f : 0f) +               // strong alignment
                (bearingErrorDeg < 40f ? 0.2f : 0f);                // acceptable heading

            // Distance-aware scaling (stronger when far)
            float distanceFactor = Mathf.Clamp01(distance / 60f);
            float guidanceWeight = 0.4f + 0.4f * distanceFactor;

            float bearingReward = bearingRewardRaw * guidanceWeight;

            // HARD SAFETY CLAMP – navigation must never dominate
            bearingReward = Mathf.Clamp(bearingReward, 0f, 0.05f);

            return bearingReward;
        }
        catch (System.Exception e)
        {
            Debug.LogWarning($"{name}: Bearing reward error: {e.Message}");
            return 0f;
        }
    }*/



    // ===== SENSOR DATA UPDATE =====

    private void UpdateSensorData()
    {

        // Update target bearing calculations
        UpdateNavigationData();
    }
    // ===== ENHANCED LOGGING =====


    private void LogDetailedRewardInfo(Dictionary<string, (float value, float weight)> rewardComponents, float normalizedReward)
    {
        try
        {
            //System.Text.StringBuilder debugMessage = new System.Text.StringBuilder();
            var debugMessage = new System.Text.StringBuilder();
            debugMessage.AppendLine($"{name} Step {StepCount} Rewards:");

            foreach (var component in rewardComponents)
            {
                float weighted = component.Value.value * component.Value.weight;
                debugMessage.AppendLine($"  {component.Key}: {component.Value.value:F3} * {component.Value.weight:F2} = {weighted:F3}");
            }

            /// Add GPS/IMU status info
            if (currentGPSData.isValid && isGPSAvailable)
            {
                //debugMessage.AppendLine("\n=== GPS/IMU Status ===");
                //debugMessage.AppendLine($"  Target Bearing: {targetBearing:F1}°");
                //debugMessage.AppendLine($"  Current Heading: {currentHeading:F1}°");
                //debugMessage.AppendLine($"  Relative Bearing: {relativeBearing:F1}°");
                //debugMessage.AppendLine($"  GPS Accuracy: {currentGPSData.horizontalAccuracy:F1}m");
            }
            else
            {
                debugMessage.AppendLine("\n=== FALLBACK Navigation Active ===");
            }
            int myTeamSize = sm?.GetUAVCountForTarget(CurrentTarget) ?? 0;
            debugMessage.AppendLine($"  My Team Size: {myTeamSize}, Target: {CurrentTarget?.name ?? "None"}");
            debugMessage.AppendLine($"  Total: {totalStepReward:F3} → Normalized: {normalizedReward:F3}");

            Debug.Log(debugMessage.ToString());
        }
        catch (System.Exception e)
        {
            Debug.LogWarning($"{name}: Error logging detailed reward info: {e.Message}");
        }
    }

    // ===== CLEANUP =====
    void OnDestroy()
    {
        try
        {
            // Unsubscribe from events
            if (imuSensor != null)
            {
                imuSensor.OnIMUDataUpdated.RemoveListener(OnIMUDataReceived);
            }

            if (gpsSensor != null)
            {
                gpsSensor.OnGPSDataUpdated.RemoveListener(OnGPSDataReceived);
            }
        }
        catch (System.Exception e)
        {
            Debug.LogWarning($"{name}: Error during cleanup: {e.Message}");
        }
    }
    void OnValidate()
    {
        // Validate configuration values
        if (ClusterRadius <= 0)
        {
            ClusterRadius = 15f;
            Debug.LogWarning($"{name}: Invalid ClusterRadius, reset to {ClusterRadius}");
        }

        if (minSafeDistance <= 0)
        {
            minSafeDistance = 1.0f;
            Debug.LogWarning($"{name}: Invalid minSafeDistance, reset to {minSafeDistance}");
        }

        if (gpsTimeoutThreshold <= 0)
        {
            gpsTimeoutThreshold = 2.0f;
            Debug.LogWarning($"{name}: Invalid gpsTimeoutThreshold, reset to {gpsTimeoutThreshold}");
        }

        if (fallbackNavigationWeight < 0 || fallbackNavigationWeight > 1)
        {
            fallbackNavigationWeight = 0.8f;
            Debug.LogWarning($"{name}: Invalid fallbackNavigationWeight, reset to {fallbackNavigationWeight}");
        }

        // Ensure safe distance is smaller than cluster radius
        if (minSafeDistance >= ClusterRadius)
        {
            minSafeDistance = ClusterRadius * 0.5f;
            Debug.LogWarning($"{name}: minSafeDistance too large, adjusted to {minSafeDistance}");
        }
    }

    private Transform GetAlternativeTarget()
    {
        if (sm == null || CurrentTarget == null) return null;

        // For 2-target scenario, get the other target
        for (int i = 0; i < sm.GetTargetCount(); i++)
        {
            Transform target = sm.GetTargetByIndex(i);
            if (target != null && target != CurrentTarget)
            {
                return target;
            }
        }
        return null;
    }

    private float CalculateAverageTeammateDistance()
    {
        if (sm == null || CurrentTarget == null || UAV == null) return float.MaxValue;

        var teammates = sm.allUAVs
            .Where(a => a != null && a != this && a.CurrentTarget == CurrentTarget && a.UAV != null)
            .ToList();

        if (teammates.Count == 0) return 0f;

        float totalDistance = teammates.Sum(t => Vector3.Distance(UAV.position, t.UAV.position));
        return totalDistance / teammates.Count;
    }

    private int CountTeammatesInRange(float range)
    {
        if (sm == null || CurrentTarget == null || UAV == null) return 0;

        return sm.allUAVs
            .Count(a => a != null && a != this &&
                   a.CurrentTarget == CurrentTarget &&
                   a.UAV != null &&
                   Vector3.Distance(UAV.position, a.UAV.position) <= range);
    }

    private float CalculateTimeEfficiencyReward()
    {
        return 0.05f; // Neutral for most cases
    }

    private float CalculateExplorationBonus()
    {
        // Small bonus for trying different target assignments (encourages learning)
        if (Time.time - lastTargetSwitchTime < 1f) // Recently switched targets
        {
            return 0.01f;
        }

        // Small bonus for being well-positioned to switch if needed
        Transform alternativeTarget = GetAlternativeTarget();
        if (alternativeTarget != null)
        {
            float distanceToAlternative = Vector3.Distance(UAV.position, alternativeTarget.position);
            if (distanceToAlternative < EnvironmentRadius * 0.3f) // Close to alternative
            {
                return 0.005f;
            }
        }

        return 0f;
    }
    
    // ALIGNED: Reaching Voronoi-assigned target = success
    
    private float CalculateVoronoiGuidanceReward()
    {
        if (voronoiSystem == null || sm == null) return 0f;

        int voronoiTarget = voronoiSystem.GetVoronoiTargetForAgent(this);
        if (voronoiTarget < 0 || voronoiTarget >= sm.GetTargetCount()) return 0f;

        int actualTarget = CurrentTargetIndex;
        if (actualTarget < 0) return 0f;

        bool followingVoronoi = (voronoiTarget == actualTarget);

        if (followingVoronoi)
        {
            // ✅ Following Voronoi guidance

            // Base compliance reward
            float reward = 0.2f;

            // Bonus if Voronoi target is actually a good choice
            Transform voronoiTargetTransform = sm.GetTargetByIndex(voronoiTarget);
            if (voronoiTargetTransform != null)
            {
                float distToVoronoi = Vector3.Distance(UAV.position, voronoiTargetTransform.position);

                // Check if any other target is significantly closer
                float minOtherDist = float.MaxValue;
                for (int i = 0; i < sm.GetTargetCount(); i++)
                {
                    if (i == voronoiTarget) continue;
                    Transform otherTarget = sm.GetTargetByIndex(i);
                    if (otherTarget == null) continue;

                    float dist = Vector3.Distance(UAV.position, otherTarget.position);
                    if (dist < minOtherDist) minOtherDist = dist;
                }

                // If Voronoi is near-optimal, extra reward
                if (distToVoronoi <= minOtherDist * 1.1f) // Within 10% of best
                {
                    reward += 0.3f;
                }
            }

            return reward;
        }
        else
        {
            // ❌ NOT following Voronoi - evaluate if override was smart

            Transform voronoiTargetTransform = sm.GetTargetByIndex(voronoiTarget);
            Transform actualTargetTransform = sm.GetTargetByIndex(actualTarget);

            if (voronoiTargetTransform == null || actualTargetTransform == null)
                return 0f;

            float distToVoronoi = Vector3.Distance(UAV.position, voronoiTargetTransform.position);
            float distToActual = Vector3.Distance(UAV.position, actualTargetTransform.position);

            // Check load balancing
            int voronoiLoad = sm.GetUAVCountForTarget(voronoiTarget);
            int actualLoad = sm.GetUAVCountForTarget(actualTarget);
            bool improvesBalance = actualLoad < voronoiLoad;

            // Justified override conditions:
            // 1. Actual target is 30%+ closer AND less crowded
            if (distToActual < distToVoronoi * 0.7f && improvesBalance)
            {
                return 0.1f; // Smart override - reward
            }
            // 2. Much closer (50%+) regardless of load
            else if (distToActual < distToVoronoi * 0.5f)
            {
                return 0.05f; // Acceptable override
            }
            // 3. Bad override - farther AND more crowded
            else if (distToActual > distToVoronoi * 1.2f || actualLoad > voronoiLoad * 1.5f)
            {
                // ✅ STRONGER PENALTY: Penalize more for ignoring empty/undercovered targets
                // This encourages target coverage while maintaining PPO autonomy
                if (voronoiLoad == 0)
                {
                    return -0.6f; // Strong penalty for ignoring empty target
                }
                else if (voronoiLoad == 1)
                {
                    return -0.4f; // Medium penalty for ignoring undercovered target
                }
                else
                {
                    return -0.3f; // Normal penalty for other cases
                }
            }
            // 4. Marginal override
            else
            {
                return -0.1f; // Small penalty
            }
        }
    }


    // Reward for efficient navigation (smooth path, minimal oscillation)
    // ALIGNED: Voronoi assigns target, PPO optimizes path quality

    public static float CalculateNavigationEfficiency(Vector3 currentVelocity,Vector3 directionToTarget,float maxSpeed)
    {
        if (currentVelocity.sqrMagnitude < 0.01f) return 0f;

        // Reward for moving toward target (alignment)
        float alignment = Vector3.Dot(currentVelocity.normalized, directionToTarget.normalized);

        // Reward for maintaining good speed
        float speedRatio = currentVelocity.magnitude / maxSpeed;
        float speedBonus = Mathf.Clamp01(speedRatio) * 0.5f;

        // Combined efficiency score
        float efficiency = Mathf.Max(0, alignment) * (0.5f + speedBonus);

        return Mathf.Clamp(efficiency * 0.1f, 0f, 0.1f);
    }

    // ===== HELPER METHODS =====
    private Transform GetAgentActiveTarget(PIEAS_UAV agent)
    {

        // Try to check if this UAV has a learner component
        var learner = agent.GetComponent<PIEAS_UAV_LEARNER>();
        if (learner != null)
        {
            if (learner.HasOptimizedAssignment && learner.OptimizedTarget != null)
                return learner.OptimizedTarget;
            return learner.CurrentTarget;
        }
        // Helper to get another agent's active target
        if (agent.HasOptimizedAssignment && agent.OptimizedTarget != null)
            return agent.OptimizedTarget;
        return agent.CurrentTarget;
    }

    


    // Call inside OnEpisodeBegin
    protected override void ResetProgressTracking()
    {
        base.ResetProgressTracking();      // sets previousDistance safely

        // learner-specific counters
        progressPositiveCount = 0;
        progressZeroCount = 0;
        progressNegativeCount = 0;

        // if you keep a 'lastTarget' for diffs, update it here
        lastTarget = CurrentTarget;

    }

    // Fires on EVERY target assignment/switch (base SetCurrentTarget -> OnTargetSwitched).
    // Freezes the path-efficiency reference at the instant of assignment so the metric
    // survives moving targets: ideal path = straight line from where I am NOW to where
    // the target is NOW. Each switch re-snapshots, so efficiency is measured per leg.

    protected override void OnTargetSwitched(Transform oldTarget, Transform newTarget)
    {
        base.OnTargetSwitched(oldTarget, newTarget);   // keep base GPS/cache/reset side effects

        // Keep the index in sync with the Transform, whoever changed the target
        // (Voronoi re-partition, SwarmManager, or the learner itself).
        CurrentTargetIndex = (sm != null && newTarget != null) ? sm.GetTargetIndex(newTarget) : -1;

        if (UAV != null && newTarget != null)
        {
            _assignmentAgentPos  = UAV.position;
            _assignmentTargetPos = newTarget.position;
            _haveAssignmentRef   = true;
        }
        else
        {
            _haveAssignmentRef = false;
        }
        pathLengthSinceAssignment = 0f;   // reset the per-leg "walked since assignment" accumulator
        // New target = new approach: allow one arrival bonus again
        wasOnShell = false;
        arrivalBonusAvailable = true;
    }




    /*protected override void OnTargetSwitched(Transform oldTarget, Transform newTarget)
    {
        base.OnTargetSwitched(oldTarget, newTarget);   // keep base GPS/cache/reset side effects

        if (UAV != null && newTarget != null)
        {
            _assignmentAgentPos  = UAV.position;
            _assignmentTargetPos = newTarget.position;
            _haveAssignmentRef   = true;
        }
        else
        {
            _haveAssignmentRef = false;
        }
        pathLengthSinceAssignment = 0f;   // reset the per-leg "walked since assignment" accumulator
    }*/


    private void DebugBalanceCalculation()
    {
        if (sm == null || CurrentTarget == null) return;

        int totalAgents = sm.allUAVs.Count;
        int targetCount = sm.GetTargetCount();
        //int CurrentTargetIndex = sm.GetTargetIndex(CurrentTarget);

        //Debug.Log($"=== BALANCE DEBUG ===");
        //Debug.Log($"Total Agents: {totalAgents}, Targets: {targetCount}");
        //Debug.Log($"Current Target Index: {CurrentTargetIndex}");

        // Show counts for ALL targets
        for (int i = 0; i < targetCount; i++)
        {
            int count = sm.GetUAVCountForTarget(i);
            Debug.Log($"Target {i}: {count} UAVs");
        }

        if (CurrentTargetIndex >= 0)
        {
            int myTeamSize = sm.GetUAVCountForTarget(CurrentTargetIndex);
            float ideal = (float)totalAgents / targetCount;
            float deviation = Mathf.Abs(myTeamSize - ideal) / ideal;
                       
        }

    }

    /// <summary>
    /// Finds the target with the least number of assigned UAVs
    /// Used as simple fallback when other methods fail
    /// </summary>
    private int ChooseLeastLoadedTarget()
    {
        if (sm == null || sm.allTargets == null || sm.allTargets.Count == 0)
        {
            //Debug.LogWarning($"{name}: Cannot choose least loaded target - SwarmManager unavailable");
            return -1;
        }

        int targetCount = sm.GetTargetCount();
        if (targetCount == 0) return -1;

        int leastLoadedIndex = 0;
        int minLoad = int.MaxValue;

        for (int i = 0; i < targetCount; i++)
        {
            int currentLoad = sm.GetUAVCountForTarget(i);
            if (currentLoad < minLoad)
            {
                minLoad = currentLoad;
                leastLoadedIndex = i;
            }
        }

       // Debug.Log($"{name}: Chose least loaded target {leastLoadedIndex} (load: {minLoad})");
        return leastLoadedIndex;
    }

    /// <summary>
    /// Choose target based on distance AND load balance (better heuristic)
    /// </summary>
    private int ChooseBestAvailableTarget()
    {
        if (sm == null || UAV == null) return -1;

        int targetCount = sm.GetTargetCount();
        if (targetCount == 0) return -1;

        int bestTarget = 0;
        float bestScore = float.MinValue;

        int totalUAVs = sm.allUAVs.Count;
        float idealLoad = totalUAVs / (float)targetCount;

        for (int i = 0; i < targetCount; i++)
        {
            Transform target = sm.GetTargetByIndex(i);
            if (target == null) continue;

            // Factor 1: Distance (closer = better, 40% weight)
            float distance = Vector3.Distance(UAV.position, target.position);
            float normalizedDistance = 1f - Mathf.Clamp01(distance / PIEAS_UAV.EnvironmentRadius);
            float distanceScore = normalizedDistance * 0.4f;

            // Factor 2: Load balance (underloaded = better, 60% weight)
            int currentLoad = sm.GetUAVCountForTarget(i);
            float loadRatio = currentLoad / idealLoad;
            float loadScore = (1f - Mathf.Clamp01(loadRatio)) * 0.6f;

            // Combined score
            float totalScore = distanceScore + loadScore;

            if (totalScore > bestScore)
            {
                bestScore = totalScore;
                bestTarget = i;
            }
        }

        //Debug.Log($"{name}: Chose best available target {bestTarget} (score: {bestScore:F2})");
        return bestTarget;
    }

    private float CalculateSmartSwitchReward()
    {
        // Did we switch targets this step?
        if (CurrentTarget != lastTarget && lastTarget != null)
        {
            // Was it a good switch?
            float oldDist = Vector3.Distance(UAV.position, lastTarget.position);
            float newDist = Vector3.Distance(UAV.position, CurrentTarget.position);

            // Reward if new target is significantly closer
            if (newDist < oldDist * 0.6f)  // 30% improvement
            {
                return 0.5f;  // Good switch!
            }
            else if (newDist > oldDist * 1.2f)  // 20% worse
            {
                return -0.3f;  // Bad switch
            }
        }

        return 0f;  // No switch or neutral
    }

    private float CalculateThrashingPenalty()
    {
        // Count target switches in recent history
        if (Time.time - lastTargetSwitchTime < 2f)  // Switched very recently
        {
            // Check if we're oscillating
            if (lastTarget != null && CurrentTarget == lastTarget)
            {
                return -0.5f;  // Switched back to previous target = thrashing
            }
        }

        return 0f;
    }

    

    // Add target selection rewards specific to CTDE mode
    
    private float CalculateTargetSelectionReward()
    {
        if (!useDecentralizedExecution || CurrentTarget == null || sm == null)
            return 0f;

        float reward = 0f;

        // 1. Reward for selecting less crowded targets (load balancing)
        int assignedToMyTarget = sm.GetUAVCountForTarget(CurrentTarget);
        int capacity = sm.GetTargetCapacity(CurrentTargetIndex);
        float crowdedness = assignedToMyTarget / (float)Mathf.Max(capacity, 1);

        if (crowdedness < 0.8f) // Under capacity
        {
            reward += 0.05f;
        }
        else if (crowdedness > 1.2f) // Overcrowded
        {
            reward -= 0.1f;
        }

        // 2. Reward for selecting nearest unassigned/underserved target
        float myDist = Vector3.Distance(UAV.position, CurrentTarget.position);

        // Check if there's a closer target that needs help
        foreach (var target in sm.allTargets)
        {
            if (target == null || target == CurrentTarget) continue;

            int idx = sm.allTargets.IndexOf(target);
            int assigned = sm.GetUAVCountForTarget(target);
            int cap = sm.GetTargetCapacity(idx);

            if (assigned < cap) // Target needs help
            {
                float dist = Vector3.Distance(UAV.position, target.position);
                if (dist < myDist * 0.7f) // Much closer
                {
                    reward -= 0.05f; // Penalty for not helping nearby target
                }
            }
        }

        // 3. Consistency reward - don't switch too often
        if (lastTarget == CurrentTarget)
        {
            reward += 0.02f; // Small reward for staying committed
        }

        return Mathf.Clamp(reward, -0.2f, 0.2f);
    }


    // === Custom Collision Logic ===

    private float CheckAndApplyCollisions()
    {
        if (sm == null || CurrentTarget == null || rb == null)
            return 0f;
        if (StepCount < 50) return 0f;

        float totalPenalty = 0f;
        float brakingPenaltyThisStep = 0f;
        float alignBonusThisStep = 0f;

        Vector3 myPos = UAV.position;
        Vector3 myVel = rb.linearVelocity;
        Vector3 toTarget = CurrentTarget.position - myPos;

        float distance = toTarget.magnitude;
        float speed = myVel.magnitude;

        // ─────────────────────────────────────────────
        // TARGET RELATIVE VELOCITY  ← ADD THIS BLOCK
        // ─────────────────────────────────────────────
        Vector3 targetVelocity = Vector3.zero;
        var tSensor = CurrentTarget.GetComponent<MovingTargetWithSensors>();
        if (tSensor != null) targetVelocity = tSensor.GetTargetVelocity();

        // Closing speed: how fast we are approaching the target
        // Positive = closing in, negative = moving away
        // Co-moving alongside target at speed 12 → closingSpeed ≈ 0
        
        float agentRadial = Vector3.Dot(myVel, toTarget.normalized);   // agent's own contribution
        float closingSpeed = Mathf.Max(0f, Vector3.Dot(myVel - targetVelocity, toTarget.normalized));
        bool agentIsDriving = agentRadial > 0.5f;   // agent is actively moving at the target

        // ─────────────────────────────────────────────
        // ZONE DEFINITIONS
        // ─────────────────────────────────────────────
        // Impact zone must never overlap the holding shell (inner edge = shellRadius - shellHalfWidth = 2.0 m)
        float shellInner   = shellRadius - shellHalfWidth;
        float impactRadius = Mathf.Min(1.5f, shellInner * 0.85f);   // fixed 1.5 m, independent of agentSuccessRadius
        
        float dangerRadius = shellInner;   // ≈ 2.0 m: right at the shell's inner edge
        
        float brakingZone = 30f;
        // ─────────────────────────────────────────────
        // 1️⃣ IMPACT ZONE — REAL COLLISION (TERMINAL)
        // Only if speed is unsafe
        // ─────────────────────────────────────────────
        
        // Leaving the impact zone ends the current ram contact
        if (distance >= impactRadius) ramContactActive = false;
       
        if (distance < impactRadius && closingSpeed > 8.0f && agentRadial > 4.0f && !ramContactActive) //closingSpeed replaces speed 1.5, 4 8
        {
            ramContactActive = true;   // count this ram only once
            if (Academy.IsInitialized)
            {
                Academy.Instance.StatsRecorder.Add("fatal/impact_speed", speed);
                Academy.Instance.StatsRecorder.Add("fatal/closing_speed", closingSpeed);
            }

            float hardHitPenalty = -10.0f;
            sm.ReportCollision(SwarmManager.CollisionKind.TargetRam);
            sm.ReportCollision(SwarmManager.CollisionKind.FatalRam);
            //sm.NotifyFatalCollision(this, hardHitPenalty);
            pendingCrash = true;            // the drone is taken out after this step's reward is applied
            
            
            // ✅ NO DIRECT AddReward - return value only
            // Penalty will be added to rewardComponents in OnActionReceived
            // 🔒 CENTRALIZED termination (NO EndEpisode here)
            
            // During warmup, penalize but DON'T end the episode (prevents early-crash truncation / bad basin)
            /*if (sm != null && (Academy.Instance == null || Academy.Instance.TotalStepCount >= FATAL_WARMUP_STEPS))
            {
                sm.NotifyFatalCollision(this, hardHitPenalty);   // terminate only AFTER warmup
            }*/

            return hardHitPenalty;
        }

        // ─────────────────────────────────────────────
        // 2️⃣ DANGER ZONE — TOO CLOSE, MUST BRAKE
        // ─────────────────────────────────────────────
        //if (distance < dangerRadius)
        if (distance < dangerRadius && agentIsDriving)
        {
            // Penalty increases rapidly if speed is high
            //float dangerFactor = Mathf.InverseLerp(dangerRadius, impactRadius, distance);
            //float dangerPenalty = -Mathf.Clamp(speed * dangerFactor * 0.05f, 0f, 0.4f);

            //totalPenalty += dangerPenalty;


            float dangerFactor = Mathf.InverseLerp(dangerRadius, impactRadius, distance);
            float dangerPenalty = -Mathf.Clamp(closingSpeed * dangerFactor * 0.05f, 0f, 0.4f);
            totalPenalty += dangerPenalty;
        }

        // ─────────────────────────────────────────────
        // 3️⃣ BRAKING PRESSURE — APPROACH SHAPING
        // ─────────────────────────────────────────────
        //if (distance < brakingZone)
        if (distance < brakingZone && agentIsDriving)
        {
            float t = Mathf.Clamp01(distance / brakingZone);

            float minAllowedSpeed = 2.5f;   // was 1.2 — a 12 u/s target cannot be shadowed at 1.2  // safe hover
            float maxAllowedSpeed = velocidadMax; // cruise _speed

            //float speedLimit = Mathf.Lerp(minAllowedSpeed, maxAllowedSpeed, t);//linear lerp, barely constrained at >8m
            
            // NEW — squared curve, pressure starts at 30m+
            //float speedLimit = Mathf.Lerp(minAllowedSpeed, maxAllowedSpeed, t * t);
            float speedLimit  = Mathf.Lerp(minAllowedSpeed, maxAllowedSpeed, t);  // linear — drop the t*

            //if (speed > speedLimit + 0.1f)
            if (closingSpeed > speedLimit + 0.1f)
            {
                float excess = closingSpeed - speedLimit;
                brakingPenaltyThisStep = -Mathf.Min(0.035f * excess * excess, 0.60f);
                totalPenalty += brakingPenaltyThisStep;
            }
                        
        }

        // Alignment bonus: reward co-moving with target while close and not closing hard
        float relSpeed = (myVel - targetVelocity).magnitude;

        if (distance < brakingZone && closingSpeed < 3.5f)
        {
            alignBonusThisStep = Mathf.Clamp01(1f - closingSpeed / 3.5f)
                               * Mathf.Clamp01(1f - distance / brakingZone)
                               * 0.040f;
            totalPenalty += alignBonusThisStep;
        }
        /*if (distance < brakingZone && agentIsDriving)
        {
            const float matchRefSpeed = 15f;   // closing at/above ~target speed earns nothing
            float proximity = Mathf.Clamp01(1f - distance / brakingZone);        // closer to target = weight up
            float slowness  = Mathf.Clamp01(1f - closingSpeed / matchRefSpeed);  // slower = more reward, CONTINUOUS
            float matchReward = proximity * slowness * slowness * 0.06f;         // slowness² = steeper pull near 0
            totalPenalty += matchReward;
        }*/
        
        // ─────────────────────────────────────────────
        // 4️⃣ OBSTACLE AVOIDANCE (UNCHANGED)
        // ─────────────────────────────────────────────
        if (speed > 0.1f &&
            Physics.Raycast(myPos, myVel.normalized, out RaycastHit hit, 3.0f, ObstacleMask))
        {
            float wallApproach = Vector3.Dot(myVel.normalized, -hit.normal);
            if (wallApproach > 0.1f)
            {
                float wallPenalty = -0.02f * (wallApproach * speed / velocidadMax);//_speed
                totalPenalty += wallPenalty;
            }
        }

        // ─────────────────────────────────────────────
        // METRICS (SAFE)
        // ─────────────────────────────────────────────
        /*if (StepCount % 1000 == 0 && Academy.IsInitialized)
        {
            var stats = Academy.Instance.StatsRecorder;
            stats.Add("reward/collision_this_step", totalPenalty);
            stats.Add("agent/individual_success_rate", myHoldCounter > 0 ? 1f : 0f);
            //stats.Add("agent/closing_speed_at_target",   closingSpeed);          // ← ADD
            //stats.Add("agent/relative_speed_magnitude",  (myVel - targetVelocity).magnitude); // ← ADD
    
        }*/
        // Log every step — StatsRecorder averages over summary_freq anyway
        if (Academy.IsInitialized)
        {
            var stats = Academy.Instance.StatsRecorder;
            stats.Add("reward/collision_this_step", totalPenalty);
            stats.Add("agent/individual_success_rate", myHoldCounter > 0 ? 1f : 0f);
            stats.Add("agent/closing_speed_at_target",  closingSpeed);
            stats.Add("agent/relative_speed_magnitude", (myVel - targetVelocity).magnitude);
            stats.Add("reward/braking_penalty", brakingPenaltyThisStep);
            stats.Add("reward/align_bonus",     alignBonusThisStep);
            stats.Add("agent/target_driven_closing",
                Mathf.Max(0f, -Vector3.Dot(targetVelocity, toTarget.normalized)));
            // Closing speed only when close to the target (arrival behavior)
            if (distance < 5f)
                stats.Add("agent/closing_speed_near_target", closingSpeed);
        }
        return totalPenalty;
    }




    // Call this each step in OnActionReceived or physics update
    /*private float CheckAndApplyCollisions()
    {
        if (sm == null || CurrentTarget == null) return 0f;

        float totalPenalty = 0f;
        Vector3 myPos = UAV.position;
        Vector3 myVel = rb.linearVelocity;
        Vector3 toTarget = CurrentTarget.position - myPos;
        float distance = toTarget.magnitude;

        // 1. HARD COLLISION (Terminal) — UAV touching target
        if (distance < targetReachRadius * 0.6f)
        {
            float hardHitPenalty = -1.0f;
            totalPenalty += hardHitPenalty;
            //AddReward(hardHitPenalty);

            if (endEpisodeOnTargetHit)
            {
                EndEpisodeWithLog($"hit_target:{CurrentTarget.name}", hardHitPenalty);
            }
            return totalPenalty; // Early return
        }

        // 2. BRAKING PRESSURE (Near Target) — prevent rushing landing
        float brakingZone = targetReachRadius * 4f;
        if (distance < brakingZone)
        {
            // Calculate a safe speed that decreases as we get closer
            // At the edge of the zone (12.5m), speed limit is 10 m/s.
            // At the target (0m), speed limit is 1 m/s.
            // ── Correct & improved speed limit calculation ───────────────────────
            float t = distance / brakingZone;                    // 0.0 at target ←→ 1.0 at edge
            t = Mathf.Clamp01(t);                                // just in case of floating point noise

            float minAllowedSpeed = 1.2f;                        // gentle hover/approach at 0m (was 1.0f)
            float maxAllowedSpeed = _speed;                      // full cruise speed when far

            // This Lerp is CORRECT: high speed far away, low speed near target
            float speedLimit = Mathf.Lerp(minAllowedSpeed, maxAllowedSpeed, t);

            float currentSpeed = rb.linearVelocity.magnitude;

            if (currentSpeed > speedLimit + 0.1f)                // small deadband to reduce noise/chattering
            {
                float excess = currentSpeed - speedLimit;

                // Quadratic penalty — strong near target, gentle far away
                float brakingPenalty = -0.010f * excess * excess;

                //AddReward(brakingPenalty);
                totalPenalty += brakingPenalty;
            }
        }
      

        // 3. PHYSICAL OBSTACLE SAFETY (Raycast forward)
        if (Physics.Raycast(myPos, myVel.normalized, out RaycastHit hit, 3.0f, ObstacleMask))
        {
            float wallApproach = Vector3.Dot(myVel.normalized, -hit.normal);
            if (wallApproach > 0.1f)
            {
                float wallPenalty = -0.02f * (wallApproach * myVel.magnitude / _speed);
                totalPenalty += wallPenalty;
                //AddReward(wallPenalty);

            }
        }


        // TensorBoard metrics — only add defined variables
        if (StepCount % 1000 == 0 && Academy.IsInitialized)
        {
            var stats = Academy.Instance.StatsRecorder;

            // Safe: only log what is actually available here
            stats.Add("reward/collision_this_step", totalPenalty);


            // Individual success rate (already good)
            stats.Add("agent/individual_success_rate", myHoldCounter > 0 ? 1f : 0f);
        }

        return totalPenalty;
    }*/


    // Centralized, safe end-episode with logging
    public void EndEpisodeWithLog(string reason, float extraReward = 0f)
    {
        if (endedThisStep) return;            // de-bounce
        
        
        endedThisStep = true;
        EndEpisode();
    }
    // Manager helper that just delegates to the central method
    public void ManagerEndEpisode(float terminalReward)
    {
        
        EndEpisodeWithLog("manager_success", terminalReward);
    }

    private int FindNearestTargetIndex()
    {
        if (sm == null || UAV == null || sm.GetTargetCount() == 0)
            return -1;

        float minDist = float.MaxValue;
        int nearestIdx = -1;

        for (int i = 0; i < sm.GetTargetCount(); i++)
        {
            Transform target = sm.GetTargetByIndex(i);
            if (target == null) continue;

            float dist = Vector3.Distance(UAV.position, target.position);
            if (dist < minDist)
            {
                minDist = dist;
                nearestIdx = i;
            }
        }

        return nearestIdx;
    }
    public bool HasReachedTarget()
    {
        // ✅ CTDE-COMPLIANT: Use SwarmManager as authoritative source during training
        if (sm != null && Academy.Instance.IsCommunicatorOn) // Training mode
        {
            bool swarmResult = sm.WasAgentSuccessfulLastEpisode(this);

            // ✅ VALIDATION: Log mismatches for debugging (only occasionally)
            if (enableRewardDebug && Time.frameCount % 200 == 0)
            {
                bool localResult = successCounter > 0;
                if (swarmResult != localResult)
                {
                    Debug.Log($"[{name}] Success tracking sync: SwarmManager={swarmResult}, Local={localResult} " +
                             $"(counter={successCounter}, holdCounter={myHoldCounter})");

                    // ✅ AUTO-SYNC: Keep local counter aligned with SwarmManager
                    successCounter = swarmResult ? Mathf.Max(1, successCounter) : 0;
                }
            }

            return swarmResult;
        }

        // ✅ DEPLOYMENT FALLBACK: Use local tracking when SwarmManager unavailable
        bool result = successCounter > 0;

        // ✅ DEBUG LOGGING: Occasional confirmation during deployment
        if (result && enableRewardDebug && Time.frameCount % 300 == 0)
        {
            Debug.Log($"[{name}] HasReachedTarget() = TRUE (local counter={successCounter}) - DEPLOYMENT MODE");
        }

        return result;
    }


    /*public bool HasReachedTarget()
    {
        //return hasReachedTarget;
        
        //return successCounter > 0;
        bool result = successCounter > 0;
        if (result && UnityEngine.Time.frameCount % 100 == 0)  // Log occasionally
        {
            Debug.Log($"[{name}] HasReachedTarget() = TRUE (counter={successCounter})");
        }
        return result;

    }*/
    public void ResetSuccessCounter()
    {
        successCounter = 0;
        
        myHoldCounter = 0;
        hasReportedSuccess = false;
        
        timeToReachTarget = 0f;
        // Optional: also reset any related flags
        // hasReachedTarget = false;
    }
    public void ClearSuccessTracking()  // ★ ADD THIS
    {
        successCounter = 0;
    }
    public float GetTimeToReachTarget()
    {
        return targetReachTime;
    }

    // Add method to call when target is reached (use in your existing target detection logic)
    private void OnTargetReached()
    {
        if (!hasReachedTarget)
        {
            hasReachedTarget = true;
            targetReachTime = Time.time - episodeStartTime;
        }
    }

    

    private float GetCurrentEntropy()
    {
        // Approximate from action variance
        // High variance = high entropy = random behavior
        var rb = UAV.GetComponent<Rigidbody>();
        if (rb == null) return 0f;

        float velocityVariance = rb.linearVelocity.magnitude / velocidadMax;//_speed
        return Mathf.Clamp01(velocityVariance);
    }

        

    // Called by ExecutionModeManager to switch between CTCE and CTDE
    
    public void SetDecentralizedMode(bool enabled)
    {
        useDecentralizedExecution = enabled;

       
        //Debug.Log($"{name}: Execution mode changed to {(enabled ? "CTDE" : "CTCE")}");
    }
   
    //CTCE Mode: Read centralized target assignment
   
    private void HandleCentralizedTargetAssignment()
    {
        // In CTCE, trust the Voronoi/SwarmManager assignment
        // Just verify we have a valid target

        if (voronoiSystem == null || sm == null) return;
        {
            int voronoiTarget = voronoiSystem.GetVoronoiTargetForAgent(this);

            if (voronoiTarget >= 0 && voronoiTarget < sm.GetTargetCount())
            {
                Transform voronoiTargetTransform = sm.GetTargetByIndex(voronoiTarget);

                if (voronoiTargetTransform != null)
                {
                    // Accept Voronoi assignment
                    if (CurrentTarget != voronoiTargetTransform || CurrentTargetIndex != voronoiTarget)
                    {
                        SetCurrentTarget(voronoiTargetTransform);
                        CurrentTargetIndex = voronoiTarget;

                        // ✅ Update SwarmManager tracking
                        sm.UpdateUAVTargetTracking(this, voronoiTarget);

                        if (enableRewardDebug && StepCount % 100 == 0)
                        {
                            //Debug.Log($"[{name}] CTCE: Following Voronoi Target {voronoiTarget}");
                        }
                    }
                }
            }
        }
    }


    //CTDE Mode: Agent decides its own target based on RL action

    private void HandleDecentralizedTargetSelection(int targetAction, Dictionary<string, (float value, float weight)> rewardComponents)
    {

        // ────────────────────────── MUST BE FIRST: protect against nulls ──────────────────────────
        if (sm == null)
        {
            Debug.LogError($"{name}: SwarmManager reference is null");
            return;
        }

        if (UAV == null)
        {
            Debug.LogError($"{name}: UAV reference is null");
            return;
        }
        
        // ✅ LOG EARLY (before any early returns) - Initialize switchScore for logging
        float switchScore = 0f;  // Will be recalculated below if we reach scoring logic
        
        int targetCount = sm.GetTargetCount();
        // Critical: handle missing CurrentTarget BEFORE any position access
        if (CurrentTarget == null)
        {
            Debug.LogWarning($"{name}: CurrentTarget == null → attempting fallback");

            if (targetCount > 0)
            {
                int fallbackIdx = 0; // safest default
                Transform fallback = sm.GetTargetByIndex(fallbackIdx);
                if (fallback != null)
                {
                    SetCurrentTarget(fallback);
                    CurrentTargetIndex = fallbackIdx;
                    lastTargetSelectionTime = Time.time - baseCooldown - 1f; // allow quick re-evaluation
                    sm.UpdateUAVTargetTracking(this, fallbackIdx);
                    Debug.Log($"{name}: Fallback assigned target index {fallbackIdx}");
                }
                else
                {
                    Debug.LogWarning($"{name}: sm.GetTargetByIndex(0) returned null → skipping");
                    return;
                }
            }
            else
            {
                Debug.LogWarning($"{name}: No targets available → skipping selection");
                return;
            }
        }

        // ────────────────────────── NOW safe to access .position ──────────────────────────

        // ⛔ Never switch when already tracking the target
        if (GetCachedDistanceToTarget() < targetReachRadius * 1.2f)
            return;
        // ADD THIS: protect agents actively building a hold
        if (myHoldCounter > 0 && myHoldCounter < individualHoldSteps)
            return;  // don't reassign mid-hold — let them finish    
        
        // Cooldown gate
        if (Time.time - lastTargetSelectionTime < currentCooldown)
            return;

        // Voronoi arbitration — continuous assist strength, not binary gate
        // assistStrength = 0 at weight 0.2, = 1 at weight 0.6. Fades out smoothly.
        int voronoiTarget = voronoiSystem?.GetVoronoiTargetForAgent(this) ?? -1;
        float assistStrength = Mathf.InverseLerp(0.2f, 0.6f, voronoiGuidanceWeight);
        //if (voronoiTarget >= 0 && assistStrength > 0f)
        if (voronoiForceFollow && voronoiTarget >= 0 && assistStrength > 0f)
        {
            // Probabilistic follow: at full strength always follow, at half strength follow 50% of the time
            bool followVoronoi = UnityEngine.Random.value < assistStrength;
            if (followVoronoi && CurrentTargetIndex != voronoiTarget)
            {
                Transform vt = sm.GetTargetByIndex(voronoiTarget);
                if (vt != null && voronoiTarget >= 0 && voronoiTarget < sm.GetTargetCount())
                {
                    SetCurrentTarget(vt);
                    CurrentTargetIndex = voronoiTarget;
                    lastTargetSelectionTime = Time.time;
                    currentCooldown = baseCooldown;
                    sm.UpdateUAVTargetTracking(this, voronoiTarget);
                }
            }
            if (followVoronoi) return;  // Only gate RL when actually following
        }

        // ────────────────────────── RL action ──────────────────────────
        
        targetAction = Mathf.Clamp(targetAction, 0, targetCount - 1);
        Transform newTarget = sm.GetTargetByIndex(targetAction);
        if (newTarget == null)
            return;

        // ────────────────────────── EMA update (distance) ─ safe now ──────────────────────────
        float currentDistRaw = Vector3.Distance(UAV.position, CurrentTarget.position);
        if (float.IsNaN(emaDistanceToCurrent))
            emaDistanceToCurrent = currentDistRaw;
        else
            emaDistanceToCurrent = EMA_ALPHA * currentDistRaw + (1f - EMA_ALPHA) * emaDistanceToCurrent;

        float oldDist = emaDistanceToCurrent;
        float newDist = Vector3.Distance(UAV.position, newTarget.position);

        // ... rest of the method (EMA loads, scoring, etc.) remains unchanged
    

        // ───────────────────── EMA update (loads) ─────────────────────
        foreach (var kv in cachedTargetLoads)
        {
            if (!emaLoadPerTarget.TryGetValue(kv.Key, out float prev))
                emaLoadPerTarget[kv.Key] = kv.Value;
            else
                emaLoadPerTarget[kv.Key] = EMA_ALPHA * kv.Value + (1f - EMA_ALPHA) * prev;
        }

        int oldIndex = CurrentTargetIndex;
        float oldLoad = emaLoadPerTarget.GetValueOrDefault(oldIndex, 0f);
        float newLoad = emaLoadPerTarget.GetValueOrDefault(targetAction, 0f);

        // ───────────────────── Decision factors ─────────────────────
        bool significantlyCloser = newDist < oldDist * 0.65f;
        bool slightlyCloser = newDist < oldDist * 0.9f;
        bool muchWorse = newDist > oldDist * 1.2f;

        bool improvesBalance = newLoad < oldLoad;

        int vorRec = voronoiSystem?.GetVoronoiTargetForAgent(this) ?? -1;
        bool alignsWithVoronoi = (targetAction == vorRec);

       
        // ───────────────────── Score computation ─────────────────────
        // REFRAMED: Score = "benefit of switching" NOT "absolute value"
        // Positive = switch is beneficial, Negative = stay is better
        
        // ✅ REUSE switchScore declared at function start (already initialized to 0f)

        // ═══ DISTANCE IMPROVEMENT (primary driver) ═══
        // Only reward SIGNIFICANT improvements
        float distanceImprovement = oldDist - newDist;  // Positive if closer
        if (significantlyCloser)        // 35% closer
            switchScore += 0.50f;       // Strong reason to switch
        else if (slightlyCloser)        // 10% closer
            switchScore += 0.20f;       // Weak reason to switch
        else if (muchWorse)             // 20% farther
            switchScore -= 0.50f;       // Strong reason to STAY
        else
            switchScore -= 0.10f;       // Default: slight preference to stay

        // ═══ LOAD BALANCING (secondary) ═══
        if (improvesBalance && newLoad < oldLoad * 0.8f)
            switchScore += 0.25f;       // Moving to uncrowded target is good
        else if (newLoad > oldLoad * 1.5f && oldLoad < 2f)
            switchScore -= 0.20f;       // Don't overcrowd

        // ═══ VORONOI ALIGNMENT (soft guidance, not hard constraint) ═══
        if (alignsWithVoronoi)
            switchScore += 0.35f * voronoiGuidanceWeight;  // ✅ INCREASED from 0.2 - encourage alignment
        // No penalty if misaligned - let RL learn

        // ═══ INERTIA: Penalty for switching (stability) ═══
        // Only penalize if agent is ACTIVELY HOLDING target
        // If far from target, allow free switching
        float holdCommitment = Mathf.Clamp01(myHoldCounter / (float)individualHoldSteps);
        float inertia = holdCommitment * 0.2f;  // Only 0-0.2 (was 0-0.3+)
        switchScore -= inertia;

        // Final decision
        // ───────────────────── Hysteresis decision ─────────────────────
        //bool shouldSwitch = switchScore > switchThresholdEnter;
        bool shouldSwitch = useHeuristicSwitchFilter
            ? switchScore > switchThresholdEnter
            : (targetAction != CurrentTargetIndex);
        // DECISION ONLY - no reward here

        //if (shouldSwitch)  //with reward
        if (shouldSwitch)   // per-drone guards (near target, mid-hold, cooldown) already protect holds
        {
            if (targetAction != CurrentTargetIndex)
                sm.ReportGuidanceEvent(SwarmManager.GuidanceEvent.PolicySwitchAccepted);   // metrics v2
            Transform oldTarget = CurrentTarget;

            SetCurrentTarget(newTarget);
            
            // ✅ CRITICAL: Validate targetAction bounds before assignment
            if (targetAction >= 0 && targetAction < sm.GetTargetCount())
            {
                CurrentTargetIndex = targetAction;
            }
            else
            {
                Debug.LogError($"{name}: targetAction {targetAction} out of bounds [0, {sm.GetTargetCount()-1}]");
                CurrentTargetIndex = 0;  // Fallback
            }
            
            lastTargetSelectionTime = Time.time;
            
            lastTarget = oldTarget;
            
            sm.UpdateUAVTargetTracking(this, targetAction);

            // ════════════════════════════════════════════════════════════════════
            // ✅ NEW: RESPECTS RL PRINCIPLES - Handle distance baseline reset
            // ════════════════════════════════════════════════════════════════════
            // When switching targets, reset the distance reference point so the
            // next CalculateProgressReward() doesn't see a huge penalty from the
            // distance jump. This is a SIGNAL RESET, not physics manipulation.
            previousDistance = Vector3.Distance(UAV.position, newTarget.position);
            smoothedProgressReward = 0f;  // Reset progress smoothing for new target
            
            // // ✅ UNIFIED SWITCH REWARD: Based on switchScore quality
            // // Positive switchScore = good switch (reward)
            // // Negative switchScore = bad switch (penalty)
            // float switchReward = Mathf.Clamp(switchScore * 0.3f, -0.5f, 0.3f);
            // if (Mathf.Abs(switchReward) > 0.01f)
            // {
            //     rewardComponents["target_switch"] = (switchReward, 1.0f);
            // }
            rewardComponents["target_switch"] = (-10f, 1.0f);
            
            // ✅ NOTE: We do NOT reset velocity (rb.linearVelocity = 0)
            // This preserves physics integrity and forces RL to learn:
            //   - When to switch strategically (after reaching target or slowing down)
            //   - How to plan multi-target trajectories
            //   - Natural turning mechanics

            // Adaptive cooldown
            float newCooldown = baseCooldown;

            if (newDist < oldDist * 0.6f) newCooldown *= 1.6f;
            else if (newDist > oldDist * 1.3f) newCooldown *= 0.7f;

            currentCooldown = Mathf.Clamp(newCooldown, minCooldown, maxCooldown);
        }

        
        // ✅ Save switchScore to class field for logging in OnActionReceived
        lastSwitchScore = switchScore;
    }

    private float CalculateTargetQualityReward()
    {
        if (!useDecentralizedExecution || CurrentTarget == null || rb == null)
            return 0f;

        float quality = 0f;

        // Distance to current target
        float myDist = Vector3.Distance(UAV.position, CurrentTarget.position);

        // 🔒 GATE: Only evaluate quality when agent is committed to a target
        if (myDist > PROGRESS_REFERENCE_DISTANCE * 0.8f)
            return 0f;

        // ═══════════════════════════════════════════════════════
        // 1. ✅ IMPROVED: QUADRATIC LOAD BALANCE PENALTY
        // ═══════════════════════════════════════════════════════
        float idealLoad = sm.allUAVs.Count / (float)sm.allTargets.Count;
        int myLoad = sm.GetUAVCountForTarget(CurrentTargetIndex);

        float loadDeviation = (myLoad - idealLoad) / Mathf.Max(idealLoad, 1f);
        float loadPenalty = Mathf.Pow(Mathf.Abs(loadDeviation), 2 * 0.30f);  // Quadratic penalty

        // Stronger penalty for overcrowding
        if (myLoad > idealLoad)
            quality -= loadPenalty * 0.25f;  // Was 0.12f - now stronger
        else
            quality += Mathf.Exp(-loadDeviation * loadDeviation * 2f) * 0.10f;  // Bonus for under-loaded

        // ═══════════════════════════════════════════════════════
        // 2. ✅ IMPROVED: DISTANCE EFFICIENCY (normalized)
        // ═══════════════════════════════════════════════════════
        float normalizedMyDist = myDist / PIEAS_UAV.EnvironmentRadius;

        // Compare to nearest alternative target
        float minOtherDist = float.MaxValue;
        for (int i = 0; i < sm.allTargets.Count; i++)
        {
            if (i == CurrentTargetIndex) continue;
            float d = Vector3.Distance(UAV.position, sm.GetTargetByIndex(i).position);
            minOtherDist = Mathf.Min(minOtherDist, d);
        }

        float normalizedOtherDist = minOtherDist / PIEAS_UAV.EnvironmentRadius;

        // Reward choosing closest target
        if (normalizedMyDist < normalizedOtherDist * 0.80f)
            quality += 0.15f;  // Good choice - closest target
        else if (normalizedMyDist > normalizedOtherDist * 1.6f)
            quality -= 0.18f;  // Bad choice - ignoring closer target

        // ═══════════════════════════════════════════════════════
        // 3. ✅ NEW: EMPTY TARGET COVERAGE BONUS
        // ═══════════════════════════════════════════════════════
        if (myLoad <= 1)  // I'm the only one (or first) on this target
        {
            // Check if there are other empty targets
            int emptyCount = 0;
            for (int i = 0; i < sm.allTargets.Count; i++)
            {
                if (sm.GetUAVCountForTarget(i) == 0) emptyCount++;
            }

            if (emptyCount > 0)
                quality += 0.15f;  // Reward covering empty target
        }

        // ═══════════════════════════════════════════════════════
        // 4. ✅ IMPROVED: OVERCROWDING CONTROL
        // ═══════════════════════════════════════════════════════
        int teammatesCommitted = 0;
        foreach (var uav in sm.allUAVs)
        {
            if (uav == this) continue;

            var other = uav as PIEAS_UAV_LEARNER;
            if (other == null) continue;

            if (other.CurrentTargetIndex == CurrentTargetIndex)
            {
                float otherDist = Vector3.Distance(other.UAV.position, CurrentTarget.position);
                if (otherDist < myDist * 1.2f)
                    teammatesCommitted++;
            }
        }

        // Progressive penalty for clustering
        if (teammatesCommitted > idealLoad + 1f)
        {
            float clusterPenalty = (teammatesCommitted - idealLoad) * 0.08f;
            quality -= clusterPenalty;
        }

        // ═══════════════════════════════════════════════════════
        // 5. VORONOI SOFT GUIDANCE (advisory, not mandatory)
        // ═══════════════════════════════════════════════════════
        if (voronoiSystem != null)
        {
            int voronoiTarget = voronoiSystem.GetVoronoiTargetForAgent(this);
            if (voronoiTarget == CurrentTargetIndex)
                quality += 0.08f;  // Small bonus for alignment (was 0.02f)
                                   // No penalty for non-alignment - agents have autonomy
        }

        // ═══════════════════════════════════════════════════════
        // 6. APPROACH QUALITY / OVERSHOOT RISK
        // ═══════════════════════════════════════════════════════
        if (rb.linearVelocity.magnitude > 0.5f)
        {
            Vector3 toTarget = (CurrentTarget.position - UAV.position).normalized;
            float alignment = Vector3.Dot(rb.linearVelocity.normalized, toTarget);

            float speed = rb.linearVelocity.magnitude;
            float timeToTarget = myDist / Mathf.Max(speed, 0.1f);

            if (alignment > 0.3f)
            {
                // Too fast → likely overshoot
                if (timeToTarget < 2f && speed > 4.5f)
                    quality -= 0.12f;

                // Well-matched approach
                else if (timeToTarget > 3f && timeToTarget < 12f)
                    quality += 0.07f;
            }
            // Moving away while close
            else if (alignment < -0.25f && myDist < targetReachRadius * 3f)
            {
                quality -= 0.18f;
            }
        }

        // ✅ Final clamp: secondary shaping only
        return Mathf.Clamp(quality, -0.30f, 0.30f);
    }



    /*private float CalculateTargetQualityReward()
    {
        if (!useDecentralizedExecution || CurrentTarget == null || rb == null)
            return 0f;

        float quality = 0f;

        // Distance to current target
        float myDist = Vector3.Distance(UAV.position, CurrentTarget.position);

        // 🔒 GATE: only apply quality reward once agent is meaningfully committed
        if (myDist > PROGRESS_REFERENCE_DISTANCE * 0.8f)
            return 0f;

        // ═══════════════════════════════════════════════════════
        // 1. ADAPTIVE LOAD BALANCE (Gaussian, smooth)
        // ═══════════════════════════════════════════════════════
        float idealLoad = sm.allUAVs.Count / (float)sm.allTargets.Count;
        int myLoad = sm.GetUAVCountForTarget(CurrentTargetIndex);

        float loadDeviation = Mathf.Abs(myLoad - idealLoad) / Mathf.Max(idealLoad, 1f);
        float loadScore = Mathf.Exp(-loadDeviation * loadDeviation * 2f); // σ ≈ 0.5

        // Scaled contribution
        quality += (loadScore - 0.5f) * 0.12f;   // ~[-0.06, +0.06]


        float loadPenalty = (currentLoad - idealLoad) / (float)allUAVs.Count;
        loadPenalty = Mathf.Pow(loadPenalty, 2);  // Quadratic penalty for clustering
        baseScore -= loadPenalty * 0.4f;  // Increase from current weight


        // ═══════════════════════════════════════════════════════
        // 2. RELATIVE DISTANCE EFFICIENCY (target choice sanity)
        // ═══════════════════════════════════════════════════════
        float minOtherDist = float.MaxValue;
        for (int i = 0; i < sm.allTargets.Count; i++)
        {
            if (i == CurrentTargetIndex) continue;
            float d = Vector3.Distance(UAV.position, sm.GetTargetByIndex(i).position);
            minOtherDist = Mathf.Min(minOtherDist, d);
        }

        if (myDist < minOtherDist * 0.9f)
            quality += 0.08f;   // good commitment
        else if (myDist > minOtherDist * 1.8f)
            quality -= 0.08f;   // clearly suboptimal

        // ═══════════════════════════════════════════════════════
        // 3. COORDINATION / OVERCROWDING CONTROL
        // ═══════════════════════════════════════════════════════
        int teammatesCommitted = 0;
        foreach (var uav in sm.allUAVs)
        {
            if (uav == this) continue;

            var other = uav as PIEAS_UAV_LEARNER;
            if (other == null) continue;

            if (other.CurrentTargetIndex == CurrentTargetIndex)
            {
                float otherDist = Vector3.Distance(other.UAV.position, CurrentTarget.position);
                if (otherDist < myDist * 1.2f)
                    teammatesCommitted++;
            }
        }

        if (teammatesCommitted > idealLoad + 1f)
            quality -= 0.06f * (teammatesCommitted - idealLoad);

        // ═══════════════════════════════════════════════════════
        // 4. APPROACH QUALITY / OVERSHOOT RISK
        // ═══════════════════════════════════════════════════════
        if (rb.linearVelocity.magnitude > 0.5f)
        {
            Vector3 toTarget = (CurrentTarget.position - UAV.position).normalized;
            float alignment = Vector3.Dot(rb.linearVelocity.normalized, toTarget);

            float speed = rb.linearVelocity.magnitude;
            float timeToTarget = myDist / Mathf.Max(speed, 0.1f);

            if (alignment > 0.3f)
            {
                // Too fast → likely overshoot
                if (timeToTarget < 2f && speed > 5f)
                    quality -= 0.08f;

                // Well-matched approach
                else if (timeToTarget > 3f && timeToTarget < 10f)
                    quality += 0.05f;
            }
            // Moving away while close
            else if (alignment < -0.3f && myDist < targetReachRadius * 3f)
            {
                quality -= 0.12f;
            }
        }

        // ✅ Final clamp: secondary shaping only
        return Mathf.Clamp(quality, -0.2f, 0.2f);
    }*/





    /*private float CalculateLoadBalanceReward()
    {
        if (!useDecentralizedExecution) return 0f;

        // Update cache if needed
        if (Time.time - lastCacheUpdate >= CACHE_DURATION || cachedTargetLoads == null)
        {
            cachedTargetLoads = GetTargetLoads();
            lastCacheUpdate = Time.time;
        }

        // Calculate load balance metric
        //int myTarget = selectedTargetIndex;
        int myTarget = CurrentTargetIndex;
        int myTargetLoad = cachedTargetLoads.GetValueOrDefault(myTarget, 0);
        float avgLoad = sm.allUAVs.Count / (float)sm.allTargets.Count;  // ✅ Cast to float and only declare ONCE

        // Deviation-based reward
        float deviation = Mathf.Abs(myTargetLoad - avgLoad);
        float balanceReward = Mathf.Exp(-deviation * 0.5f) - 0.5f;  // ✅ DECLARE balanceReward here

        // Additional penalty for severely overcrowded targets
        if (myTargetLoad > avgLoad * 1.5f)
        {
            balanceReward -= 0.2f;
        }

        // Bonus for under-loaded targets (encourage helping)
        if (myTargetLoad < avgLoad * 0.8f)
        {
            balanceReward += 0.1f;
        }

        return balanceReward;
    }*/

    // Helper method
    private Dictionary<int, int> GetTargetLoads()
    {
        Dictionary<int, int> loads = new Dictionary<int, int>();

        if (sm == null || sm.allUAVs == null) return loads;

        foreach (var uav in sm.allUAVs)
        {
            var learner = uav.GetComponent<PIEAS_UAV_LEARNER>();
            if (learner != null && learner.useDecentralizedExecution)
            {
                //int target = learner.selectedTargetIndex;
                int target = learner.CurrentTargetIndex;
                loads[target] = loads.GetValueOrDefault(target, 0) + 1;
            }
        }

        return loads;
    }

    public int GetCurrentTargetIndex()
    {
        //return selectedTargetIndex;
        return CurrentTargetIndex;
    }
  
    // Add this inside PIEAS_UAV_LEARNER class
    public int GetHoldCounter()
    {
        return myHoldCounter;
    }

    public int GetSuccessCounter() // Optional – useful for debugging
    {
        return successCounter;
    }

    private float CalculateMinInterUAVDistance()
    {
        if (sm == null || sm.allUAVs == null || sm.allUAVs.Count < 2)
            return float.MaxValue;

        float minDist = float.MaxValue;
        Vector3 myPos = UAV.position;

        foreach (var other in sm.allUAVs)
        {
            if (other == null || other == this || other.UAV == null) continue;

            float dist = Vector3.Distance(myPos, other.UAV.position);
            if (dist < minDist)
                minDist = dist;
        }

        return minDist;
    }
    private float Tanh(float x)
    {
        return (float)System.Math.Tanh((double)x);
    }

    // STEP 7: Helper method - counts teammates using SwarmManager
   

    private int CountTeammatesAtMyTarget()
    {
        if (sm == null || sm.allUAVs == null || CurrentTargetIndex < 0)
            return 0;

        int count = 0;

        foreach (var other in sm.allUAVs)
        {
            if (other == null || other == this) continue;

            // Same target AND currently successful (query SwarmManager)
            int otherTargetIdx = sm.GetUAVTarget(other);

            if (otherTargetIdx == CurrentTargetIndex && sm.IsAgentCurrentlySuccessful(other))
            {
                count++;
            }
        }

        return count;
    }
    public int ComputeNearestTargetIndex()
    {
        if (sm == null || UAV == null) return -1;
        
        int targetCount = sm.GetTargetCount();
        if (targetCount == 0) return -1;
        
        int nearestIdx = -1;
        float minDist = float.MaxValue;
        
        for (int i = 0; i < targetCount; i++)
        {
            Transform target = sm.GetTargetByIndex(i);
            if (target == null) continue;
            
            float dist = Vector3.Distance(UAV.position, target.position);
            if (dist < minDist)
            {
                minDist = dist;
                nearestIdx = i;
            }
        }
        
        return nearestIdx;
    }
    public void StartEmergencyBonus(float totalBonus, int steps)
    {
        emergencyBonusSteps = steps;
        emergencyBonusPerStep = totalBonus / steps;
    }
    public void StartScheduledBonus(float totalBonus, int steps)
    {
        if (steps <= 0) return;
        scheduledBonusPerStep = totalBonus / steps;
        scheduledBonusSteps = steps;
    }
    private int GetNearbyUAVCount()
    {
        if (sm == null || sm.allUAVs == null) return 0;

        int count = 0;
        Vector3 myPos = UAV.position;

        foreach (var other in sm.allUAVs)
        {
            if (other == null || other == this || other.UAV == null) continue;

            float dist = Vector3.Distance(myPos, other.UAV.position);
            if (dist <= uavSensorRange) count++;
        }

        return count;
    }


    // ═══════════════════════════════════════════════════════════════
    // COLLISION DETECTION
    // ═══════════════════════════════════════════════════════════════

    /// <summary>
    /// Handles immediate collision with obstacles
    /// </summary>
    private void OnCollisionEnter(Collision collision)
    {
        if (collision == null) return;

        hasCollidedThisStep = true;
        
        lastCollisionImpact = Mathf.Max(lastCollisionImpact, collision.relativeVelocity.magnitude);
        
        // ADD THIS: Log all collisions with details (layer, name, impact)
        //Debug.Log($"[{name}] ANY COLLISION DETECTED: Object={collision.gameObject.name}, Layer={collision.gameObject.layer} ({LayerMask.LayerToName(collision.gameObject.layer)}), Impact={lastCollisionImpact:F2}m/s");

        // Track obstacle collision separately
        if (((1 << collision.gameObject.layer) & ObstacleLayer) != 0)
        {
            hitObstacleThisStep = true;

            // Share of obstacle contacts that are the ground (1) vs. buildings (0)
            if (Academy.IsInitialized)
                Academy.Instance.StatsRecorder.Add("collision/ground_share",
                    collision.gameObject.name.Contains("Ground") ? 1f : 0f);

            // Building-only impact: speed INTO the surface (ignores sliding along the wall)
            float normalImpact = collision.contactCount > 0
                ? Mathf.Abs(Vector3.Dot(collision.relativeVelocity, collision.GetContact(0).normal))
                : collision.relativeVelocity.magnitude;
            lastObstacleImpact = Mathf.Max(lastObstacleImpact, normalImpact);


            if (collision.contactCount > 0)
            {
                lastObstacleContactNormal = collision.GetContact(0).normal;
                haveObstacleContactNormal = true;
            }
            
            if (DebugMode)
            {
                //Debug.Log($"<color=red>[{name}] COLLISION with obstacle: {collision.gameObject.name}</color>");
            }
        }

        // ADD THIS: Check for target layer
        if (((1 << collision.gameObject.layer) & TargetLayer) != 0)
        {
            Debug.Log($"<color=green>[{name}] COLLISION with TARGET: {collision.gameObject.name}, Impact={lastCollisionImpact:F2}m/s</color>");

            // Optional: Set a flag like hasHitTargetThisStep = true;
            // Then use it in OnActionReceived for rewards/penalties
        }

        // ── UAV-UAV collision geometry logging ──
        // When this drone hits another drone, record WHERE relative to its target:
        //   dist_to_target  = how far from target this collision happened (transit vs convergence)
        //   vertical_sep    = altitude difference between the two drones (formation established?)
        // This distinguishes "conflicting approach corridors" (far, any vertical sep) from
        // "final-convergence pile-up" (near target, small vertical sep = formation too late).
        if (((1 << collision.gameObject.layer) & uavLayerMask) != 0)
        {
            if (Academy.IsInitialized && CurrentTarget != null && UAV != null)
            {
                // Horizontal distance from THIS drone to its target (ignore altitude).
                Vector3 toTarget = CurrentTarget.position - UAV.position;
                float horizDistToTarget = new Vector2(toTarget.x, toTarget.z).magnitude;

                // Vertical separation between the two colliding drones.
                float vertSep = Mathf.Abs(UAV.position.y - collision.transform.position.y);

                var sr = Academy.Instance.StatsRecorder;
                sr.Add("collision_geom/dist_to_target", horizDistToTarget);
                sr.Add("collision_geom/vertical_sep", vertSep);
                sr.Add("collision_geom/impact_speed", lastCollisionImpact);

                // Bucket: transit (far from target) vs convergence/holding (near target).
                // Use targetReachRadius*2 as the "near target" band (matches approach-zone logic).
                bool nearTarget = horizDistToTarget <= targetReachRadius * 2f;
                sr.Add("collision_geom/is_near_target", nearTarget ? 1f : 0f);
            }
        }
        // ❌ REMOVED: AddReward() - moved to OnActionReceived
        // ❌ REMOVED: RespawnAtSafeLocation() - violates RL
        // ❌ REMOVED: ApplyCollisionRecovery() - violates RL
    }

    // ═══════════════════════════════════════════════════════════════
    // COLLISION STAY - Track only
    // ═══════════════════════════════════════════════════════════════
    private void OnCollisionStay(Collision collision)
    {
        hasCollidedThisStep = true;
        lastCollisionImpact = Mathf.Max(lastCollisionImpact,collision.relativeVelocity.magnitude);

        if (((1 << collision.gameObject.layer) & ObstacleLayer) != 0)
        {
            hitObstacleThisStep = true;
            if (collision.contactCount > 0)
            {
                
                float normalImpact = Mathf.Abs(Vector3.Dot(collision.relativeVelocity,collision.GetContact(0).normal));

                lastObstacleImpact = Mathf.Max(lastObstacleImpact,normalImpact);
                
                lastObstacleContactNormal = collision.GetContact(0).normal;
                haveObstacleContactNormal = true;
            }
        }
    }

    // ═══════════════════════════════════════════════════════════════
    // COLLISION EXIT - Track only
    // ═══════════════════════════════════════════════════════════════
    private void OnCollisionExit(Collision collision)
    {
        
        // Record the just-ended contact's duration BEFORE resetting (this is where
        // most contacts actually end — physical separation via OnCollisionExit).
        if (consecutiveCollisionSteps > 0)
        {
            int dur = consecutiveCollisionSteps;
            int bucket = Mathf.Clamp(dur, 1, 15);
            contactDurationBuckets[bucket]++;
            totalContactsEnded++;
            sumContactDuration += dur;
        }
        
        if (consecutiveCollisionSteps > 5)
        {
            justEscapedCollision = true;
            stepsWhenEscaped = consecutiveCollisionSteps;
        }
        consecutiveCollisionSteps = 0;
        lastCollisionImpact = 0f;
        
    }



    // Add recovery method
    private void TryRecoverState()
    {
        // Try to fix common issues
        if (UAV == null)
        {
            Debug.LogError($"{name}: UAV transform is null - cannot recover");
            return;
        }

        if (rb == null)
        {
            rb = UAV.GetComponent<Rigidbody>();
        }

        // Reset state flag if basic components exist
        if (UAV != null && rb != null && sm != null)
        {
            isStateValid = true;
            Debug.Log($"{name}: State recovered");
        }
    }

    // ═══════════════════════════════════════════════════════════════
    // TRIGGER DETECTION (for obstacles with "Is Trigger" enabled)
    // ═══════════════════════════════════════════════════════════════

    /// <summary>
    /// Detects when UAV enters an obstacle trigger zone
    /// </summary>
    private void OnTriggerEnter(Collider other)
    {
        if (other == null) return;

        // ADD THIS: Log all triggers
        //Debug.Log($"[{name}] ANY TRIGGER ENTER: Object={other.gameObject.name}, Layer={other.gameObject.layer} ({LayerMask.LayerToName(other.gameObject.layer)})");

        // Check if this is an obstacle
        if (((1 << other.gameObject.layer) & ObstacleLayer) != 0)
        {
            // Only count actual obstacles, not targets
            if (other.gameObject.layer == LayerMask.NameToLayer("obstacle"))
            {
                hitObstacleThisStep = true;
                hasCollidedThisStep = true;

                if (DebugMode)
                {
                    //Debug.Log($"<color=orange>[{name}] ENTERED obstacle zone: {other.gameObject.name}</color>");
                }
            }
        }

        // ADD THIS: Check for target layer
        if (((1 << other.gameObject.layer) & TargetLayer) != 0)
        {
            //Debug.Log($"<color=green>[{name}] COLLISION with TARGET: {other.gameObject.name}, Impact={lastCollisionImpact:F2}m/s</color>");

            // Optional: Set a flag like hasHitTargetThisStep = true;
            // Then use it in OnActionReceived for rewards/penalties
        }
    }

    /// <summary>
    /// Detects continuous presence inside obstacle trigger zone
    /// </summary>
    private void OnTriggerStay(Collider other)
    {
        if (other == null) return;

        if (((1 << other.gameObject.layer) & ObstacleLayer) != 0)
        {
            if (other.gameObject.layer == LayerMask.NameToLayer("obstacle"))
            {
                hitObstacleThisStep = true;
                hasCollidedThisStep = true;
            }
        }
    }

    /// <summary>
    /// Detects when UAV exits obstacle trigger zone
    /// </summary>
    private void OnTriggerExit(Collider other)
    {
        if (other == null) return;

        if (((1 << other.gameObject.layer) & ObstacleLayer) != 0)
        {
            if (other.gameObject.layer == LayerMask.NameToLayer("obstacle"))
            {
                if (DebugMode)
                {
                    //Debug.Log($"<color=green>[{name}] EXITED obstacle zone: {other.gameObject.name}</color>");
                }
                // Record the just-ended contact's duration BEFORE resetting (this is where
                // most contacts actually end — physical separation via OnCollisionExit).
                if (consecutiveCollisionSteps > 0)
                {
                    int dur = consecutiveCollisionSteps;
                    int bucket = Mathf.Clamp(dur, 1, 15);
                    contactDurationBuckets[bucket]++;
                    totalContactsEnded++;
                    sumContactDuration += dur;
                }
                // Optional: track escape
                if (consecutiveCollisionSteps > 5)
                {
                    justEscapedCollision = true;
                    stepsWhenEscaped = consecutiveCollisionSteps;
                }
                consecutiveCollisionSteps = 0;
                lastCollisionImpact = 0f;
                
            }
        }
    }
    // Add fallback movement to prevent freezing
    /*private void ApplyFallbackMovement()
    {
        if (UAV == null || rb == null) return;

        // Apply small random movement to keep agent "alive"
        Vector3 randomDir = new Vector3(
            UnityEngine.Random.Range(-0.1f, 0.1f),
            0f,
            UnityEngine.Random.Range(-0.1f, 0.1f)
        );

        rb.linearVelocity = randomDir * velocidadMax * 0.3f;

        // Small penalty for being in fallback mode
        AddReward(-0.01f);
    }*/
    /// <summary>
    /// Samples an obstacle-cleared spawn position whose 3D Euclidean distance to target 
    /// strictly equals target3DDist, preventing Pythagorean Y-axis inflation.
    /// </summary>
    private Vector3 GetClearanceValidatedSpawnPos(Vector3 targetPos, float minRadius, float maxRadius, out bool usedFallback)
    {
        usedFallback = false;
        int maxTries = 35;
        float clearanceRadius = UAVSize * 1.5f;

        for (int i = 0; i < maxTries; i++)
        {
            // 1. Pick desired 3D distance within curriculum bounds
            float target3DDist = UnityEngine.Random.Range(minRadius, maxRadius);

            // 2. Sample direction, FLATTENED so tries aren't wasted pointing above/below the city.
            //    Normalize keeps it unit-length, so |candidate - target| stays == target3DDist.
            Vector3 random3DDir = UnityEngine.Random.onUnitSphere;
            random3DDir.y *= 0.35f;
            random3DDir.Normalize();
            Vector3 candidatePos = targetPos + random3DDir * target3DDist;

            // 3. Verify altitude limits
            if (candidatePos.y < minAltitude + 1.0f || candidatePos.y > maxAltitude - 1.0f)
            {
                continue; // Re-sample direction
            }

            // 4. Verify environment boundary limits
            if (Mathf.Abs(candidatePos.x) > EnvironmentRadius * 0.85f ||
                Mathf.Abs(candidatePos.z) > EnvironmentRadius * 0.85f)
            {
                continue;
            }

            // 5. Check obstacle clearance (ensure not inside building mesh)
            bool overlapsBuilding = Physics.CheckSphere(candidatePos, clearanceRadius, ObstacleMask);
            if (!overlapsBuilding)
            {
                // Exact 3D distance guaranteed: Vector3.Distance(candidatePos, targetPos) == target3DDist
                return candidatePos;
            }
        }

        // Fallback: street sampling failed after maxTries. Place near the target with HORIZONTAL
        // JITTER so multiple agents on the same target don't stack on one point.
        usedFallback = true;
        Vector2 j = UnityEngine.Random.insideUnitCircle * minRadius;
        float fallbackY = Mathf.Clamp(targetPos.y + UnityEngine.Random.Range(2f, minRadius),
                                    minAltitude + 1.0f, maxAltitude - 1.0f);
        return new Vector3(targetPos.x + j.x, fallbackY, targetPos.z + j.y);
    }
    /// Distance from the UAV's center to the nearest obstacle (walls, and ground below), in meters.
    private float GetNearestObstacleDistance(float maxRange = 3f)
    {
        float nearest = maxRange;
        Vector3 p = UAV.position;

        // 8 horizontal directions (walls)
        for (int k = 0; k < 8; k++)
        {
            float a = k * Mathf.PI / 4f;
            Vector3 dir = new Vector3(Mathf.Cos(a), 0f, Mathf.Sin(a));
            if (Physics.Raycast(p, dir, out RaycastHit hit, maxRange, ObstacleLayer, QueryTriggerInteraction.Ignore))
                nearest = Mathf.Min(nearest, hit.distance);
        }
        // straight down (ground, roofs)
        if (Physics.Raycast(p, Vector3.down, out RaycastHit down, maxRange, ObstacleLayer, QueryTriggerInteraction.Ignore))
            nearest = Mathf.Min(nearest, down.distance);

        return nearest;
    }
    private string PolicyTag()
    {
        var bp = GetComponent<Unity.MLAgents.Policies.BehaviorParameters>();
        if (bp == null) return "policy0";
        if (bp.BehaviorName.StartsWith("DroneSwarm_Target1")) return "Policy1";
        if (bp.BehaviorName.StartsWith("DroneSwarm_Target2")) return "Policy2";
        return "policy0";
    }



    private void ExecuteCrash()
    {
        IsCrashed = true;
        if (rb != null)
        {
            rb.linearVelocity = Vector3.zero;
            rb.angularVelocity = Vector3.zero;
            rb.isKinematic = true;                                  // stays where it crashed (still visible)
        }
        foreach (var c in GetComponentsInChildren<Collider>()) c.enabled = false;   // others can't collide with it

        if (sm != null) sm.RegisterCrash(this);     // out of the active swarm, target loads and success sets

        crashEndPending = true;
        EndEpisode();                                // proper terminal step for this drone's trajectory
        enabled = false;                             // no more decisions/data until the swarm resets

        if (sm != null) sm.NotifyFatalCollision(this, -10f);   // may end the swarm episode
    }

    private void RestoreFromCrash()
    {
        IsCrashed = false;
        if (rb != null) rb.isKinematic = false;
        foreach (var c in GetComponentsInChildren<Collider>()) c.enabled = true;
    }

#if UNITY_EDITOR
void OnDrawGizmos()
{
    if (!Application.isPlaying) return;

    Color gizmoColor;

    if (isAtTarget)
    {
        gizmoColor = Color.green; // At Target
    }
    else if (stepsSinceLeftTarget <= 3)
    {
        gizmoColor = Color.yellow; // Near Target (grace)
    }
    else
    {
        gizmoColor = Color.red; // Outside Target
    }

    Gizmos.color = gizmoColor;
    Gizmos.DrawSphere(transform.position + Vector3.up * 1.5f, 0.5f); // small sphere above UAV
    
    // ✅ STUCK STATE VISUALIZATION
    if (stuckFrameCount > severeStuckLimit)
    {
        // Severe stuck - red wire sphere
        Gizmos.color = Color.red;
        Gizmos.DrawWireSphere(UAV.position, UAVSize * 2.5f);
    }
    else if (stuckFrameCount > stuckFrameLimit)
    {
        // Moderate stuck - yellow wire sphere
        //Gizmos.color = Color.yellow;
        //Gizmos.DrawWireSphere(UAV.position, UAVSize * 2f);
    }
    else if (stuckFrameCount > 0)
    {
        // Mild stuck - orange wire sphere
        Gizmos.color = new Color(1f, 0.5f, 0f); // Orange
        Gizmos.DrawWireSphere(UAV.position, UAVSize * 1.5f);
    }
}
#endif

}







