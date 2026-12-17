using UnityEngine;

/// <summary>
/// Unified Target Position Randomizer - Uses UnifiedBoundaryManager for consistency
/// Replaces old TargetPositionRandomizer with boundary-aware movement
/// Version 2.0 - Boundary Integrated
/// </summary>
public class TargetPositionRandomizer : MonoBehaviour
{
    [Header("Movement Configuration")]
    [SerializeField] public float moveSpeed = 5f;
    [SerializeField] private float accelerationTime = 1.0f;  // ✅ BALANCED: Slower pivots for agent tracking
    [SerializeField] private bool randomMovement = true;
    [SerializeField] private float changeDirectionInterval = 3.5f;  // ✅ FREQUENT: Constant changes
    [SerializeField] private float minIdleTime = 2f;
    [SerializeField] private float maxIdleTime = 5f;
    [SerializeField] private float destinationClearance = 7f;   // keep the holding shell flyable

    [Header("Waypoint Mode (Optional)")]
    [SerializeField] private bool useWaypoints = false;  // ✅ DISABLED: Use random movement
    [SerializeField] private Transform[] waypoints;
    [SerializeField] private bool loopWaypoints = true;
    [SerializeField] private float waypointReachThreshold = 2f;

    [Header("Target Spacing (Anti-Clustering)")]
    [Tooltip("Enable repulsion to keep targets spread out")]
    [SerializeField] private bool enableTargetSpacing = true;

    [Tooltip("Minimum desired distance between targets")]
    [SerializeField] private float minimumTargetSeparation = 30f;  // ✅ Increased to 30m so drone swarms don't crowd each other

    [Tooltip("Strength of repulsion force (0.1-1.0)")]
    [SerializeField] private float spacingForceStrength = 0.5f;  // ✅ Increased from 0.3 to 0.5 for stronger separation

    [Tooltip("Tag to identify other targets (empty = search by name)")]
    [SerializeField] private string targetTag = "Target";
    [SerializeField] private float idleDeceleration = 6f;   // m/s²: 12 m/s → 0 in 2 s

    [Header("Obstacle Avoidance")]
    [Tooltip("Enable obstacle detection and avoidance")]
    [SerializeField] private bool enableObstacleAvoidance = true;

    [Tooltip("Distance to look ahead for obstacles")]
    [SerializeField] private float obstacleDetectionDistance = 10f;

    [Tooltip("Number of rays to cast for obstacle detection")]
    [SerializeField] private int obstacleRayCount = 5;

    [Tooltip("Angle spread for obstacle detection rays")]
    [SerializeField] private float obstacleDetectionAngle = 45f;

    [Tooltip("Layers to consider as obstacles")]
    [SerializeField] private LayerMask obstacleLayerMask = -1;  // Default: everything

    [Header("Boundary Configuration")]
    [Tooltip("Must match agent environment radius!")]
    [SerializeField] private float environmentRadius = 50f;

    [Tooltip("Must match agent boundary shape!")]
    [SerializeField] private UnifiedBoundaryManager.BoundaryShape boundaryShape = UnifiedBoundaryManager.BoundaryShape.Box;

    [Tooltip("Optional: City bounds override (if used by agents) - DISABLED")]
    [SerializeField] private BoxCollider cityBounds = null;  // ✅ DISABLED: Set to null

    [Header("Spawn Configuration")]
    [SerializeField] private float minSpawnHeight = 8f;
    [SerializeField] private float maxSpawnHeight = 30f;

    [Header("Movement Constraints")]
    [SerializeField] private bool stayAboveGround = true;
    [SerializeField] private float minimumAltitude = 5f;
    [SerializeField] private float preferredMinHeight = 5f;  // ✅ Urban flight floor
    [SerializeField] private float preferredMaxHeight = 12f;  // ✅ Urban flight ceiling (below buildings)

    [Tooltip("Detect when stuck and choose new destination")]
    [SerializeField] private bool enableStuckDetection = true;

    [Tooltip("Time to check if stuck (seconds)")]
    [SerializeField] private float stuckCheckInterval = 2f;

    [Tooltip("Minimum distance to move to not be considered stuck")]
    [SerializeField] private float stuckDistanceThreshold = 1f;

    [Header("Debug")]
    [SerializeField] private bool visualizeDestination = true;
    [SerializeField] private bool logMovement = false;

    // Public properties (for MovingTargetWithSensors and agents)
    public Vector3 targetDestination { get; private set; }
    public Vector3 CurrentVelocity { get; private set; }

    // Internal state
    [SerializeField] private CityGenerator cityGenerator;
    private UnifiedBoundaryManager boundaryManager;
    private Vector3 currentVelocity;
    private float nextDirectionChangeTime;
    private float idleUntilTime;
    private bool isIdle;
    private int currentWaypointIndex;
    private Vector3 lastPosition;
    private bool isInitialized;

    // Stuck detection
    private Vector3 stuckCheckPosition;
    private float nextStuckCheckTime;

    void Awake()
    {
        obstacleLayerMask = LayerMask.GetMask("obstacle");
        InitializeBoundaryManager();
        lastPosition = transform.position;
    }

    void Start()
    {
        // Ensure starting position is safe
        Vector3 safeStartPosition = boundaryManager.ConstrainTargetPosition(transform.position);
        if (Vector3.Distance(transform.position, safeStartPosition) > 0.1f)
        {
            if (logMovement)
                Debug.Log($"[{gameObject.name}] Corrected spawn position to safe location");
            transform.position = safeStartPosition;
        }

        // Initialize destination
        if (useWaypoints && waypoints != null && waypoints.Length > 0)
        {
            targetDestination = waypoints[0].position;
            targetDestination = boundaryManager.ConstrainTargetPosition(targetDestination);
        }
        else
        {
            ChooseNewDestination();
        }

        nextDirectionChangeTime = Time.time + changeDirectionInterval;

        // Initialize stuck detection
        stuckCheckPosition = transform.position;
        nextStuckCheckTime = Time.time + stuckCheckInterval;

        isInitialized = true;
    }

    private void InitializeBoundaryManager()
    {
        // ✅ CRITICAL: Use SAME boundary parameters as agents
        boundaryManager = new UnifiedBoundaryManager(
            envRadius: environmentRadius,
            warningDist: 10f,
            criticalDist: 5f,
            repForce: 0f,              // Targets don't need repulsion
            softBoundaries: false,      // Targets use hard clamping
            repulsiveForces: false,
            shape: boundaryShape,
            cityBoundsCollider: cityBounds
        );

        if (logMovement)
        {
            //Debug.Log($"[{gameObject.name}] Boundary initialized: Shape={boundaryShape}, Radius={environmentRadius}");
        }
    }

    //void Update()
    void FixedUpdate()
    {
        if (!isInitialized) return;

        // Update velocity tracking
        //CurrentVelocity = (transform.position - lastPosition) / Mathf.Max(Time.deltaTime, 1e-6f);
        CurrentVelocity = (transform.position - lastPosition) / Mathf.Max(Time.fixedDeltaTime, 1e-6f);
        lastPosition = transform.position;

        // Handle idle state
        if (isIdle)
        {
            if (Time.time >= idleUntilTime)
            {
                isIdle = false;
                ChooseNewDestination();
            }
            else
            {
                // Brake smoothly instead of stopping instantly
                currentVelocity = Vector3.MoveTowards(currentVelocity, Vector3.zero, idleDeceleration * Time.fixedDeltaTime);
                transform.position += currentVelocity * Time.fixedDeltaTime;
                return; // Stay idle
            }
        }

        // ✅ Stuck detection - force new destination if not making progress
        if (enableStuckDetection && Time.time >= nextStuckCheckTime)
        {
            float distanceMoved = Vector3.Distance(transform.position, stuckCheckPosition);

            if (distanceMoved < stuckDistanceThreshold)
            {
                if (logMovement)
                {
                    Debug.LogWarning($"[{gameObject.name}] Stuck detected! Only moved {distanceMoved:F2}m. Choosing new destination.");
                }

                // Force choose a new destination far from current position
                ChooseNewDestination();
            }

            // Update stuck check position and time
            stuckCheckPosition = transform.position;
            nextStuckCheckTime = Time.time + stuckCheckInterval;
        }

        // 🛑 REAL-TIME PROXIMITY BOUNCE: If another target moves within 20m during flight, turn around immediately
        if (enableTargetSpacing)
        {
            Transform[] allTargets = GetAllTargets();
            if (allTargets != null)
            {
                foreach (var other in allTargets)
                {
                    if (other != null && other != transform)
                    {
                        float dist = Vector3.Distance(transform.position, other.position);
                        if (dist < 20.0f)
                        {
                            ChooseNewDestination();
                            nextDirectionChangeTime = Time.time + changeDirectionInterval;
                            break;
                        }
                    }
                }
            }
        }

        // Check if we need to change direction
        if (randomMovement && Time.time >= nextDirectionChangeTime)
        {
            if (Random.value < 0.25f) // 25% chance to go idle
            {
                EnterIdleState();
            }
            else
            {
                ChooseNewDestination();
            }
            nextDirectionChangeTime = Time.time + changeDirectionInterval;
        }

        // Move towards destination
        MoveTowardsDestination();
    }

    private void MoveTowardsDestination()
    {
        if (useWaypoints)
        {
            MoveTowardsWaypoint();
        }
        else
        {
            MoveTowardsRandomDestination();
        }
    }

    private void MoveTowardsRandomDestination()
    {
        Vector3 moveDir = (targetDestination - transform.position).normalized;

        Vector3 obstacleAvoidance = CalculateObstacleAvoidance(moveDir);
        bool obstacleDetected = obstacleAvoidance.magnitude > 0.01f;

        if (obstacleDetected)
        {
            float urgency = 0f;
            RaycastHit urgencyHit;
            if (Physics.Raycast(transform.position, moveDir, out urgencyHit, obstacleDetectionDistance, obstacleLayerMask))
            {
                urgency = Mathf.Clamp01(1f - (urgencyHit.distance / obstacleDetectionDistance));
            }

            moveDir = Vector3.Lerp(moveDir, obstacleAvoidance, 0.5f + urgency * 0.5f).normalized;
            currentVelocity = moveDir * moveSpeed;
        }
        else
        {
            Vector3 spacingForce = CalculateTargetRepulsion();
            if (spacingForce.magnitude > 0.01f)
            {
                float distToDestination = Vector3.Distance(transform.position, targetDestination);
                float spacingWeight = Mathf.Clamp01(distToDestination / minimumTargetSeparation);
                moveDir = (moveDir + spacingForce * spacingWeight * 0.5f).normalized;
            }

            Vector3 smoothedVelocity = moveDir * moveSpeed;
            //currentVelocity = Vector3.Lerp(currentVelocity, smoothedVelocity,Time.deltaTime / Mathf.Max(accelerationTime, 0.1f));
            currentVelocity = Vector3.Lerp(currentVelocity, smoothedVelocity,
                Time.fixedDeltaTime / Mathf.Max(accelerationTime, 0.1f));    
        }

        //Vector3 newPosition = transform.position + currentVelocity * Time.deltaTime;
        Vector3 newPosition = transform.position + currentVelocity * Time.fixedDeltaTime;
        newPosition = boundaryManager.ConstrainTargetPosition(newPosition);

        if (stayAboveGround)
            newPosition.y = Mathf.Max(newPosition.y, minimumAltitude);

        transform.position = newPosition;

        if (Vector3.Distance(transform.position, targetDestination) < 2f)
            ChooseNewDestination();
    }

    private void MoveTowardsWaypoint()
    {
        if (waypoints == null || waypoints.Length == 0) return;

        Transform currentWaypoint = waypoints[currentWaypointIndex];
        if (currentWaypoint == null)
        {
            // Skip to next waypoint if current is null
            AdvanceToNextWaypoint();
            return;
        }

        // ✅ FIXED: Use destination direction directly instead of velocity smoothing
        Vector3 moveDir = (currentWaypoint.position - transform.position).normalized;

        // ✅ ADD: Obstacle avoidance (highest priority)
        Vector3 obstacleAvoidance = CalculateObstacleAvoidance(moveDir);
        if (obstacleAvoidance.magnitude > 0.01f)
        {
            // Strong blending with obstacle avoidance
            moveDir = (moveDir * 0.3f + obstacleAvoidance * 0.7f).normalized;
        }

        // ✅ ADD: Repulsion to maintain spacing from other targets (even in waypoint mode)
        Vector3 spacingForce = CalculateTargetRepulsion();
        if (spacingForce.magnitude > 0.01f)
        {
            float distToWaypoint = Vector3.Distance(transform.position, currentWaypoint.position);
            float spacingWeight = Mathf.Clamp01(distToWaypoint / minimumTargetSeparation);
            moveDir = (moveDir + spacingForce * spacingWeight * 0.5f).normalized;
        }

        // Apply smooth acceleration for visual smoothness
        //Vector3 desiredVelocity = moveDir * moveSpeed;
        //currentVelocity = Vector3.Lerp(currentVelocity,desiredVelocity,Time.deltaTime / Mathf.Max(accelerationTime, 0.1f));

        //Vector3 newPosition = transform.position + currentVelocity * Time.deltaTime;
        // Apply smooth acceleration for visual smoothness
        Vector3 desiredVelocity = moveDir * moveSpeed;
        currentVelocity = Vector3.Lerp(
            currentVelocity,
            desiredVelocity,
            Time.fixedDeltaTime / Mathf.Max(accelerationTime, 0.1f)
        );

        Vector3 newPosition = transform.position + currentVelocity * Time.fixedDeltaTime;
        // ✅ CRITICAL: Constrain to boundaries
        newPosition = boundaryManager.ConstrainTargetPosition(newPosition);

        if (stayAboveGround)
        {
            newPosition.y = Mathf.Max(newPosition.y, minimumAltitude);
        }

        transform.position = newPosition;

        // Check if reached waypoint
        float distanceToWaypoint = Vector3.Distance(transform.position, currentWaypoint.position);
        if (distanceToWaypoint < waypointReachThreshold)
        {
            AdvanceToNextWaypoint();
        }
    }

    private void AdvanceToNextWaypoint()
    {
        currentWaypointIndex++;

        if (currentWaypointIndex >= waypoints.Length)
        {
            if (loopWaypoints)
            {
                currentWaypointIndex = 0;
            }
            else
            {
                currentWaypointIndex = waypoints.Length - 1; // Stay at last waypoint
                isIdle = true;
                idleUntilTime = Time.time + Random.Range(minIdleTime, maxIdleTime);
            }
        }

        if (currentWaypointIndex < waypoints.Length && waypoints[currentWaypointIndex] != null)
        {
            targetDestination = waypoints[currentWaypointIndex].position;
            targetDestination = boundaryManager.ConstrainTargetPosition(targetDestination);
        }
    }

    private void ChooseNewDestination()
    {
        if (cityGenerator == null)
            cityGenerator = FindFirstObjectByType<CityGenerator>();

        Transform[] allTargets = GetAllTargets();
        bool hasStreetCells = (cityGenerator != null && cityGenerator.streetCells != null && cityGenerator.streetCells.Count > 0);

        Vector3 bestFull  = transform.position; float bestFullScore  = float.MinValue; bool foundFull  = false;
        Vector3 bestClear = transform.position; float bestClearScore = float.MinValue; bool foundClear = false;
        Vector3 bestAny   = transform.position; float bestAnyScore   = float.MinValue;

        for (int i = 0; i < 20; i++)
        {
            Vector3 testPosition;
            if (hasStreetCells)
            {
                testPosition = cityGenerator.streetCells[UnityEngine.Random.Range(0, cityGenerator.streetCells.Count)];
                testPosition.y = UnityEngine.Random.Range(preferredMinHeight, preferredMaxHeight);
            }
            else
            {
                testPosition = boundaryManager.GetRandomSafePosition(minYPos: preferredMinHeight, maxYPos: preferredMaxHeight);
            }

            // Don't pick (almost) the current position, so the target always moves
            if (Vector3.Distance(testPosition, transform.position) < 5f) continue;

            bool  clear  = HasHorizontalClearance(testPosition, destinationClearance);
            float minDst = CalculateMinDistanceToOtherTargets(testPosition, allTargets);
            bool  spaced = allTargets == null || allTargets.Length <= 1 || minDst >= minimumTargetSeparation;
            float score  = CalculatePositionScore(testPosition, allTargets);

            if (clear && spaced && score > bestFullScore)  { bestFullScore  = score; bestFull  = testPosition; foundFull  = true; }
            if (clear &&           score > bestClearScore) { bestClearScore = score; bestClear = testPosition; foundClear = true; }
            if (                   score > bestAnyScore)   { bestAnyScore   = score; bestAny   = testPosition; }
        }

        Vector3 candidatePosition = foundFull ? bestFull : (foundClear ? bestClear : bestAny);
        targetDestination = candidatePosition;
        /*Vector3 candidatePosition = transform.position;
        float bestScore = float.MinValue;
        int attempts = 20;

        Transform[] allTargets = GetAllTargets();
        bool hasStreetCells = (cityGenerator != null && cityGenerator.streetCells != null && cityGenerator.streetCells.Count > 0);

        for (int i = 0; i < attempts; i++)
        {
            Vector3 testPosition;
            if (hasStreetCells)
            {
                // Pick a street centerline intersection directly from CityGenerator and randomize altitude
                testPosition = cityGenerator.streetCells[UnityEngine.Random.Range(0, cityGenerator.streetCells.Count)];
                testPosition.y = UnityEngine.Random.Range(preferredMinHeight, preferredMaxHeight);
            }
            else
            {
                // Fallback if CityGenerator is not present
                testPosition = boundaryManager.GetRandomSafePosition(
                    minYPos: preferredMinHeight,
                    maxYPos: preferredMaxHeight
                );
            }

            if (Physics.CheckSphere(testPosition, destinationClearance, obstacleLayerMask)) continue;
            
            // 🛑 Hard Target Spacing Filter: Skip candidates within minimumTargetSeparation of another target
            float minDistToOther = CalculateMinDistanceToOtherTargets(testPosition, allTargets);
            if (allTargets != null && allTargets.Length > 1 && minDistToOther < minimumTargetSeparation)
            {
                continue;
            }

            // Score based on distance to other targets (higher = better spread)
            float score = CalculatePositionScore(testPosition, allTargets);

            if (score > bestScore)
            {
                bestScore = score;
                candidatePosition = testPosition;
            }
        }

        targetDestination = candidatePosition;*/

        if (logMovement)
        {
            //Debug.Log($"[{gameObject.name}] New destination: {targetDestination} (score: {bestScore:F1})");
        }
    }

    private bool HasHorizontalClearance(Vector3 p, float r)
    {
        if (Physics.CheckSphere(p, 0.5f, obstacleLayerMask, QueryTriggerInteraction.Ignore)) return false;
        for (int k = 0; k < 8; k++)
        {
            float a = k * Mathf.PI / 4f;
            Vector3 dir = new Vector3(Mathf.Cos(a), 0f, Mathf.Sin(a));
            if (Physics.Raycast(p, dir, r, obstacleLayerMask, QueryTriggerInteraction.Ignore)) return false;
        }
        return true;
    }
    private float CalculateMinDistanceToOtherTargets(Vector3 position, Transform[] allTargets)
    {
        if (allTargets == null || allTargets.Length <= 1) return float.MaxValue;
        float minDistance = float.MaxValue;
        foreach (Transform otherTarget in allTargets)
        {
            if (otherTarget == null || otherTarget == transform) continue;
            float distance = Vector3.Distance(position, otherTarget.position);
            minDistance = Mathf.Min(minDistance, distance);
        }
        return minDistance;
    }

    /// <summary>
    /// Calculate score for a position based on distance to other targets
    /// Higher score = farther from other targets (better spread)
    /// </summary>
    /*private float CalculatePositionScore(Vector3 position, Transform[] allTargets)
    {
        if (allTargets == null || allTargets.Length <= 1) return 1000f;  // No other targets, any position is good
        
        float minDistance = float.MaxValue;
        
        foreach (Transform otherTarget in allTargets)
        {
            if (otherTarget == null || otherTarget == transform) continue;
            
            float distance = Vector3.Distance(position, otherTarget.position);
            minDistance = Mathf.Min(minDistance, distance);
        }
        
        return minDistance;  // Score = distance to nearest target
    }*/
    /// Balanced to prevent targets from pinning themselves against boundaries.
    /// </summary>
    /// <summary>
    /// Calculate score for a position based on distance to other targets and center.
    /// Balanced to prevent targets from pinning themselves against boundaries.
    /// </summary>
    private float CalculatePositionScore(Vector3 position, Transform[] allTargets)
    {
        if (allTargets == null || allTargets.Length <= 1) return 1000f;

        float minDistance = float.MaxValue;

        foreach (Transform otherTarget in allTargets)
        {
            if (otherTarget == null || otherTarget == transform) continue;

            float distance = Vector3.Distance(position, otherTarget.position);
            minDistance = Mathf.Min(minDistance, distance);
        }

        // --- ADDED: Central Gravity Force ---
        // Calculate normalized distance from center (0 to 1)
        float distFromCenter = new Vector2(position.x, position.z).magnitude;
        float normalizedDist = distFromCenter / environmentRadius;

        // Apply a penalty that grows exponentially as targets approach the edge
        // This counteracts the "push" from other targets in the center.
        float centerPenalty = Mathf.Pow(normalizedDist, 2) * (minimumTargetSeparation * 2.0f);

        return minDistance - centerPenalty;
    }

    /// <summary>
    /// Calculate repulsion force to maintain spacing between targets
    /// Prevents clustering and ensures environment coverage
    /// </summary>
    private Vector3 CalculateTargetRepulsion()
    {
        if (!enableTargetSpacing) return Vector3.zero;

        Vector3 repulsionForce = Vector3.zero;
        Transform[] allTargets = GetAllTargets();

        if (allTargets == null || allTargets.Length <= 1) return Vector3.zero;

        int nearbyCount = 0;

        foreach (Transform otherTarget in allTargets)
        {
            if (otherTarget == null || otherTarget == transform) continue;

            Vector3 toOther = otherTarget.position - transform.position;
            float distance = toOther.magnitude;

            // Apply repulsion if too close
            if (distance < minimumTargetSeparation && distance > 0.1f)
            {
                // Smooth falloff (stronger when very close)
                float t = 1f - Mathf.Clamp01(distance / minimumTargetSeparation);
                float falloff = t * t;  // Quadratic

                Vector3 repulsion = -toOther.normalized * falloff;
                repulsionForce += repulsion;
                nearbyCount++;
            }
        }

        // Average if multiple nearby targets
        if (nearbyCount > 1)
        {
            repulsionForce /= nearbyCount;
        }

        // Scale by strength parameter
        repulsionForce *= spacingForceStrength;

        return repulsionForce;
    }

    /// <summary>
    /// Detect obstacles ahead and calculate avoidance direction
    /// Uses multiple raycasts to find best escape route
    /// </summary>
    private Vector3 CalculateObstacleAvoidance(Vector3 desiredDirection)
    {
        if (!enableObstacleAvoidance) return Vector3.zero;

        Vector3 avoidanceForce = Vector3.zero;
        bool obstacleDetected = false;

        // Cast rays in multiple directions
        for (int i = 0; i < obstacleRayCount; i++)
        {
            // Calculate ray direction (spread in a cone)
            float angle = 0f;
            if (obstacleRayCount > 1)
            {
                angle = Mathf.Lerp(-obstacleDetectionAngle, obstacleDetectionAngle, i / (float)(obstacleRayCount - 1));
            }

            // Rotate desired direction by angle (around Y axis for horizontal spread)
            Quaternion rotation = Quaternion.Euler(0, angle, 0);
            Vector3 rayDirection = rotation * desiredDirection;

            // Cast ray
            RaycastHit hit;
            if (Physics.Raycast(transform.position, rayDirection, out hit, obstacleDetectionDistance, obstacleLayerMask))
            {
                obstacleDetected = true;

                // Calculate avoidance force perpendicular to obstacle normal
                float distanceFactor = 1f - (hit.distance / obstacleDetectionDistance);
                //Vector3 avoidDirection = Vector3.Cross(hit.normal, Vector3.up).normalized;
                // FIX 3: More robust avoidance direction
                Vector3 avoidDirection = Vector3.ProjectOnPlane(
                    Vector3.Cross(hit.normal, desiredDirection),
                    Vector3.up
                ).normalized;

                if (avoidDirection.magnitude < 0.1f)
                    avoidDirection = Vector3.Cross(hit.normal, Vector3.right).normalized;

                // Choose left or right based on which is more aligned with desired direction
                if (Vector3.Dot(avoidDirection, desiredDirection) < 0)
                {
                    avoidDirection = -avoidDirection;
                }

                avoidanceForce += (hit.normal + avoidDirection) * distanceFactor * 2f;

                // Debug visualization
                if (logMovement)
                {
                    Debug.DrawRay(transform.position, rayDirection * hit.distance, Color.red, 0.1f);
                }
            }
            else if (logMovement)
            {
                Debug.DrawRay(transform.position, rayDirection * obstacleDetectionDistance, Color.green, 0.1f);
            }
        }

        // Normalize and scale
        if (obstacleDetected && avoidanceForce.magnitude > 0.01f)
        {
            avoidanceForce = avoidanceForce.normalized;
        }

        return avoidanceForce;
    }

    /// <summary>
    /// Get all target transforms in the scene
    /// </summary>
    private Transform[] GetAllTargets()
    {
        // Try by tag first (more efficient)
        if (!string.IsNullOrEmpty(targetTag))
        {
            GameObject[] targetObjects = GameObject.FindGameObjectsWithTag(targetTag);
            if (targetObjects != null && targetObjects.Length > 0)
            {
                Transform[] transforms = new Transform[targetObjects.Length];
                for (int i = 0; i < targetObjects.Length; i++)
                {
                    transforms[i] = targetObjects[i].transform;
                }
                return transforms;
            }
        }

        // Fallback: find all TargetPositionRandomizer components
        TargetPositionRandomizer[] allRandomizers = FindObjectsOfType<TargetPositionRandomizer>();
        Transform[] allTransforms = new Transform[allRandomizers.Length];
        for (int i = 0; i < allRandomizers.Length; i++)
        {
            allTransforms[i] = allRandomizers[i].transform;
        }
        return allTransforms;
    }

    private void EnterIdleState()
    {
        isIdle = true;
        idleUntilTime = Time.time + Random.Range(minIdleTime, maxIdleTime);
        // Decelerate to a stop
        //currentVelocity = Vector3.zero;

        if (logMovement)
        {
            //Debug.Log($"[{gameObject.name}] Entering idle state for {idleUntilTime - Time.time:F1}s");
        }
    }

    // ===========================
    // PUBLIC API (for sensors/agents)
    // ===========================

    /// <summary>
    /// Check if target is in valid boundary space
    /// </summary>
    public bool IsInValidSpace()
    {
        return boundaryManager.IsPositionSafe(transform.position);
    }

    /// <summary>
    /// Get boundary manager (for debugging/visualization)
    /// </summary>
    public UnifiedBoundaryManager GetBoundaryManager()
    {
        return boundaryManager;
    }

    /// <summary>
    /// Force target to safe position (emergency correction)
    /// </summary>
    public void ForceToSafePosition()
    {
        Vector3 safePos = boundaryManager.ConstrainTargetPosition(transform.position);
        if (Vector3.Distance(transform.position, safePos) > 0.1f)
        {
            Debug.LogWarning($"[{gameObject.name}] Forced to safe position! Was: {transform.position}, Now: {safePos}");
            transform.position = safePos;
        }
    }

    /// <summary>
    /// Respawn at random safe location
    /// </summary>
    public void Respawn()
    {
        if (cityGenerator == null)
            cityGenerator = FindFirstObjectByType<CityGenerator>();

        bool hasStreetCells = (cityGenerator != null && cityGenerator.streetCells != null && cityGenerator.streetCells.Count > 0);

        Vector3 spawnPosition;
        if (hasStreetCells)
        {
            spawnPosition = cityGenerator.streetCells[UnityEngine.Random.Range(0, cityGenerator.streetCells.Count)];
            spawnPosition.y = UnityEngine.Random.Range(preferredMinHeight, preferredMaxHeight);
        }
        else
        {
            spawnPosition = boundaryManager.GetRandomSafePosition(
                minYPos: preferredMinHeight,
                maxYPos: preferredMaxHeight
            );
        }

        transform.position = spawnPosition;
        ChooseNewDestination();

        currentVelocity = Vector3.zero;
        isIdle = false;

        if (logMovement)
        {
            Debug.Log($"[{gameObject.name}] Respawned at {spawnPosition}");
        }
    }

    // ===========================
    // VALIDATION & DEBUG
    // ===========================

    void OnValidate()
    {
        // Ensure environment radius matches PIEAS_UAV.EnvironmentRadius
        if (Application.isPlaying)
        {
            float agentRadius = PIEAS_UAV.EnvironmentRadius;
            if (Mathf.Abs(environmentRadius - agentRadius) > 0.1f)
            {
                Debug.LogWarning($"[{gameObject.name}] Target environmentRadius ({environmentRadius}) " +
                               $"doesn't match agent radius ({agentRadius})! This will cause mismatched boundaries!");
            }
        }
    }

    /*void OnDrawGizmos()
    {
        if (!SwarmVisualDebug.ShowTargetMotion) return;
        if (!visualizeDestination || !Application.isPlaying) return;

        // Draw destination
        Gizmos.color = Color.yellow;
        Gizmos.DrawWireSphere(targetDestination, 1.5f);

        // Draw path
        Gizmos.color = new Color(1f, 1f, 0f, 0.5f);
        Gizmos.DrawLine(transform.position, targetDestination);

        // Draw current position
        Gizmos.color = isIdle ? Color.red : Color.green;
        Gizmos.DrawWireSphere(transform.position, 1f);

        // Draw velocity vector
        if (currentVelocity.magnitude > 0.1f)
        {
            Gizmos.color = Color.cyan;
            Gizmos.DrawRay(transform.position, currentVelocity.normalized * 3f);
        }

        // Draw waypoints if using waypoint mode
        if (useWaypoints && waypoints != null)
        {
            Gizmos.color = Color.magenta;
            for (int i = 0; i < waypoints.Length; i++)
            {
                if (waypoints[i] != null)
                {
                    Gizmos.DrawWireSphere(waypoints[i].position, 1f);

                    if (i < waypoints.Length - 1 && waypoints[i + 1] != null)
                    {
                        Gizmos.DrawLine(waypoints[i].position, waypoints[i + 1].position);
                    }
                    else if (loopWaypoints && i == waypoints.Length - 1 && waypoints[0] != null)
                    {
                        Gizmos.DrawLine(waypoints[i].position, waypoints[0].position);
                    }
                }
            }
        }
    }*/

    void OnDrawGizmosSelected()
    {
        if (boundaryManager == null && Application.isPlaying)
            return;

        // Draw boundary visualization
        //Gizmos.color = new Color(0f, 1f, 0f, 0.2f);

        if (Application.isPlaying)
        {
            switch (boundaryManager.GetBoundaryShape())
            {
                case UnifiedBoundaryManager.BoundaryShape.Box:
                    Vector3 min = boundaryManager.GetBoundsMin();
                    Vector3 max = boundaryManager.GetBoundsMax();
                    Vector3 size = max - min;
                    Vector3 center = (min + max) / 2f;
                    Gizmos.DrawWireCube(center, size);
                    break;

                case UnifiedBoundaryManager.BoundaryShape.Sphere:
                    Gizmos.DrawWireSphere(Vector3.zero, boundaryManager.GetEnvironmentRadius());
                    break;

                case UnifiedBoundaryManager.BoundaryShape.Cylinder:
                    // Draw cylinder approximation
                    DrawWireCylinder(Vector3.zero, boundaryManager.GetEnvironmentRadius(),
                                   boundaryManager.GetBoundsMax().y);
                    break;
            }
        }
        else
        {
            // Draw preview in editor
            Gizmos.color = new Color(1f, 0.5f, 0f, 0.3f);
            switch (boundaryShape)
            {
                case UnifiedBoundaryManager.BoundaryShape.Box:
                    Gizmos.DrawWireCube(Vector3.zero, Vector3.one * environmentRadius * 2f);
                    break;
                case UnifiedBoundaryManager.BoundaryShape.Sphere:
                    Gizmos.DrawWireSphere(Vector3.zero, environmentRadius);
                    break;
            }
        }
    }

    private void DrawWireCylinder(Vector3 center, float radius, float height)
    {
        int segments = 32;
        float angleStep = 2f * Mathf.PI / segments;

        Vector3 bottomCenter = center + Vector3.down * height / 2f;
        Vector3 topCenter = center + Vector3.up * height / 2f;

        Vector3[] bottomCircle = new Vector3[segments];
        Vector3[] topCircle = new Vector3[segments];

        for (int i = 0; i < segments; i++)
        {
            float angle = i * angleStep;
            float x = Mathf.Cos(angle) * radius;
            float z = Mathf.Sin(angle) * radius;

            bottomCircle[i] = bottomCenter + new Vector3(x, 0, z);
            topCircle[i] = topCenter + new Vector3(x, 0, z);

            // Draw circle segments
            int nextI = (i + 1) % segments;
            Gizmos.DrawLine(bottomCircle[i], bottomCircle[nextI]);
            Gizmos.DrawLine(topCircle[i], topCircle[nextI]);

            // Draw vertical lines every 8 segments
            if (i % 8 == 0)
            {
                Gizmos.DrawLine(bottomCircle[i], topCircle[i]);
            }
        }
    }

    // ===========================
    // RUNTIME CONFIGURATION
    // ===========================

    /// <summary>
    /// Update boundary configuration at runtime (useful for curriculum learning)
    /// </summary>
    public void UpdateBoundaryConfig(float newRadius, UnifiedBoundaryManager.BoundaryShape newShape)
    {
        environmentRadius = newRadius;
        boundaryShape = newShape;
        InitializeBoundaryManager();

        // Ensure current position is still safe
        ForceToSafePosition();

        // Choose new destination within new boundaries
        ChooseNewDestination();

        if (logMovement)
        {
            Debug.Log($"[{gameObject.name}] Boundary config updated: Radius={newRadius}, Shape={newShape}");
        }
    }

    /// <summary>
    /// Set movement speed at runtime
    /// </summary>
    public void SetMoveSpeed(float newSpeed)
    {
        moveSpeed = Mathf.Max(0.1f, newSpeed);
    }

    /// <summary>
    /// Enable/disable movement
    /// </summary>
    public void SetMovementEnabled(bool enabled)
    {
        randomMovement = enabled;
        if (!enabled)
        {
            currentVelocity = Vector3.zero;
        }
    }
    public void ResetPositionAndVelocity(Vector3 newPosition)
    {
        // Ensure position is within boundaries
        Vector3 safePosition = boundaryManager.ConstrainTargetPosition(newPosition);

        // Apply new position
        transform.position = safePosition;

        // Reset all velocity and movement state
        currentVelocity = Vector3.zero;
        CurrentVelocity = Vector3.zero;

        // Set initial destination to current position (target will be stationary initially)
        targetDestination = safePosition;

        // Reset idle state
        isIdle = false;
        idleUntilTime = 0f;

        // Schedule next direction change
        nextDirectionChangeTime = Time.time + changeDirectionInterval;

        // Store last position for velocity calculation
        lastPosition = safePosition;

        // Choose a new random destination for movement
        if (randomMovement)
        {
            ChooseNewDestination();
        }
        else if (useWaypoints && waypoints != null && waypoints.Length > 0)
        {
            currentWaypointIndex = 0;
            targetDestination = waypoints[0].position;
            targetDestination = boundaryManager.ConstrainTargetPosition(targetDestination);
        }

        if (logMovement)
        {
            //Debug.Log($"[{gameObject.name}] Reset to position {safePosition}, new destination: {targetDestination}");
        }
    }
    public void ResetVelocity()
    {
        currentVelocity = Vector3.zero;
        CurrentVelocity = Vector3.zero;
        targetDestination = transform.position;
        isIdle = false;

        if (logMovement)
        {
            Debug.Log($"[{gameObject.name}] Velocity reset");
        }

    }
    public void UpdateSeparation(float spawnFactor)
    {
        // spawnFactor 0.0 = close spawn (easy), 1.0 = full separation (hard)
        minimumTargetSeparation = Mathf.Lerp(5f, 20f, spawnFactor);
    }


}