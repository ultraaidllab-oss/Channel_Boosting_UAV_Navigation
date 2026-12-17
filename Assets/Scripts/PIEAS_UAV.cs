using System.Linq;

using Unity.MLAgents;
using Unity.MLAgents.Sensors; //Allows adding observations
using UnityEngine;

using Unity.MLAgents.Actuators;//Provides actions received from the policy
using System.Net.Sockets;
using System;
using System.Collections.Generic; // For List
using Unity.MLAgents.Policies;


public class PIEAS_UAV : Agent
{
    [Header("Manager Reference")]
    protected SwarmManager sm; // This will be set by SwarmManager during initialization



    [Header("Debug Settings")]
    public bool DebugMode = true;
    public bool RandomizeInitialPosition = true;

    [HideInInspector]
    public bool Stage1, Stage2, Stage3;
    
    [Header("Environment Settings")]
    public const float EnvironmentRadius = 50f;
    public static float TargetSize = 1f;
    public Transform UAV;
    public const float UAVSize = 1f;
    public const float StepScale = 0.1f; // Speed multiplier 10
    //public const float _speed = 10.0f;// UAV movement speed  200,3

    [Header("Altitude Constraints")]
    [SerializeField] public float minAltitude = 3.0f;   // Reduced from 3.0m to allow low flight
    [SerializeField] public float maxAltitude = 10.0f;  // Increased from 10.0m to allow high flight
    [SerializeField] public float preferredAltitude = 8f;
    [SerializeField] public bool enforceAltitudeLimits = true;


    [Header("Formation Settings")]
    public const float SensorRange = 15f;// Sensor detection range\\6 
    public const int SensorDensity = 24;// Number of sensors around UAV,30 \\20
    protected Vector3[] SensorDirections;// Stores sensor directions
    public const int ObstacleMask = 1 << 8;// Layer mask for detecting obstacles
    public const int BinsCount = 30;
    protected const int AxisCount = 3;// 3D axes (X, Y, Z)
    protected const int QuadrantCount = 8;// Used for dividing space into quadrants
    public const float CommunicationRadius = 10f;
    public const float SafeDistance = 2f; //4,5
    protected PIEAS_UAV[] UAVSet;// Stores other UAVs for multi-agent navigation
    private Vector3 position_delta;// Stores the distance vector to the target
    
    [Header("Force Settings")]
    public float rep_gain = 1.0f;// Repulsive force gain
    public float attractiveGain = 20f;     // How strong is attraction to target?
    public float repulsiveGain = 5f;     // How strong is obstacle avoidance?
    private const float CRASH_DISTANCE = 1.0f;
    private const float MAX_OBSTACLE_DISTANCE = 10.0f;
    public float maxRepulsionForce = 50f; // <-- ADD THIS LINE

    [Header("Target Management")]
    //public Transform currentTarget;
    [SerializeField] public Transform currentTarget; // storage
    public Transform CurrentTarget => currentTarget; // read-only
    protected float previousDistance = 0f;
    public virtual bool IsOutOfMission => false;

    public static int maxTries = 100; // Set a sensible default  3
    public static float envRadius = 50f;
    // New: For handling variable number of targets in observations
    public const int MAX_OBSERVABLE_TARGETS = 4; // Define a max number of targets agent can "see"

    [Header("Obstacle Avoidance ")]
    public float ObstacleDetectionRange = 15f;  // ✅ Increased from 4m to match SensorRange (6m) for earlier obstacle detection//6
    public LayerMask ObstacleLayer;           // Ensure this is set in Inspector
    public float RotationSpeed= 5f;          // For rotation  
    public float velocidadMax=18f;  // Maximum speed

    [Header("Safety: closing-speed limit to current target")]
    [SerializeField] private bool  limitClosingSpeed  = true;
    [SerializeField] private float closingLimitRadius = 8f;   // active within 8 m (just outside 6 m shell edge)
    [SerializeField] private float maxClosingSpeed    = 7.0f; // strictly below the 8 m/s fatal-ram threshold

    //[Header("DestinationMover Integration")]
    //public bool useDestinationMoverLogic = false; // Toggle in inspector
    //public float fallbackToDestinationMover = 0.3f; // When to use simple logic (0-1)

    [Header("Aerial Bearing Navigation")]
    public bool useBearingBasedObservations = true;
    public bool smoothTurning = true;
    public float maxTurnRate = 180f; // degrees per second for aerial maneuvers
    
    [Header("Bearing Cache")]
    private GPSBearingCache bearingCache = new GPSBearingCache();
    private const float BEARING_CACHE_CLEANUP_INTERVAL = 5f; // Clean cache every 5 seconds
    private float lastCacheCleanup = 0f;

    
    private Vector3 currentTargetBearing = Vector3.forward;
    

    [Header("IMU Integration")]
    public bool useIMUObservations = true;
    public float maxAcceleration = 50f; // m/s² for normalization
    public float maxAngularVelocity = 10f; // rad/s for normalization


    public Vector3 currentEulerAngles;
    public  Vector3 currentAcceleration;
    public Vector3 currentAngularVelocity; 
    

    [Header("Mission Status")]

    public bool hasReachedTarget = false;
    public int completionOrder = -1;

    // Cached calculations to avoid redundancy
    public Vector3 currentAttractiveForce = Vector3.zero;
    public Vector3 currentDirectionToTarget = Vector3.zero;
    public float currentDistanceToTarget = 0f;

    

    [Header("Performance Settings")]
    public float sensorUpdateFrequency = 10f; // 10 Hz instead of 60 Hz
    public float formationUpdateFrequency = 5f; // 5 Hz for formation

    private float lastSensorUpdate;
    private float lastFormationUpdate;
    private float[] cachedSensorData;
    private float[] cachedHistogram;
    // Add update flags to ensure proper timing
    public  float lastGPSUpdate = 0f;
    public  float lastIMUUpdate = 0f;
    private const float GPS_UPDATE_FREQUENCY = 1f; // 1 Hz
    private const float IMU_UPDATE_FREQUENCY = 10f; // 10 Hz

    // FIXED: Memory management and null reference handling
    private readonly Queue<float[]> sensorDataPool = new Queue<float[]>();
    private bool isInitialized = false;

    private const float MIN_DISTANCE_THRESHOLD = 0.001f; // Add this constant

    // GPS Integration Fields (ADD TO YOUR EXISTING FIELDS)

    [Header("GPS Navigation")]
    public bool useGPSNavigation = true;
    public GPSSensor gpsSensor;
    public bool hybridNavigation = true; // Use both GPS and Unity coordinates
    public float gpsToUnitySwitch = 50f; // Switch to Unity navigation when closer than this (meters)

    [Header("GPS Targets")]
    public GPSData[] gpsWaypoints; // GPS coordinates for waypoints
    public bool useGPSWaypoints = false;

    // GPS state tracking
    public GPSData currentGPS;
    public GPSData targetGPS;
    public bool isGPSValid = false;
    public double currentGPSBearing = 0;
    public double gpsDistanceToTarget = 0;

    // Navigation mode tracking
    public enum NavigationMode { Unity, GPS, Hybrid }
    public NavigationMode currentNavMode = NavigationMode.Unity;

    public float altitudePenalty = 0f;
    //protected Dictionary<string, (float value, float weight)> rewardComponents = new Dictionary<string, (float, float)>();

    private static int fallbackIndex = 0;


    [Header("Optimized Assignment System")]
    [SerializeField] private int assignedTargetIndex = -1;
    [SerializeField] public Transform optimizedTarget;

    // Properties for the optimized system
    public int AssignedTargetIndex => assignedTargetIndex;
    public Transform OptimizedTarget => optimizedTarget;
    public bool HasOptimizedAssignment => assignedTargetIndex >= 0 && optimizedTarget != null;

    [SerializeField] private bool allowPPOTargetOverride = true;

    

    private void InitializeIMU()
    {
        IMUSensor imuSensor = GetComponent<IMUSensor>();
        if (imuSensor == null)
        {
            imuSensor = gameObject.AddComponent<IMUSensor>();
            //Debug.Log($"{name}: IMU Sensor component added automatically");
        }

        if (imuSensor != null)
        {
            // Subscribe to IMU events
            imuSensor.OnIMUDataUpdated.RemoveListener(ReceiveIMUData);   // prevent duplicates
            imuSensor.OnIMUDataUpdated.AddListener(ReceiveIMUData);
            //Debug.Log($"{name}: Successfully subscribed to IMU data");
        }
    }


    //GPS Initialization (ADD TO YOUR Start() METHOD)

    /*protected virtual void InitializeGPS()
    {
        // Get GPS sensor if not assigned
        

        if (gpsSensor == null)
        {
            gpsSensor = gameObject.AddComponent<GPSSensor>();
            //Debug.Log($"{name}: GPS Sensor component added automatically");
        }

        // Subscribe to GPS events
        if (gpsSensor != null)
        {
            gpsSensor.OnGPSDataUpdated.AddListener(ReceiveGPSData);
            gpsSensor.OnGPSSignalLost.AddListener(OnGPSSignalLost);
            gpsSensor.OnGPSSignalAcquired.AddListener(OnGPSSignalAcquired);
            //Debug.Log($"{name}: Successfully subscribed to GPS data");
        }

    }*/
    protected virtual void InitializeGPS()
    {
        // 1. Reuse a GPS Sensor that already exists on this drone
        if (gpsSensor == null)
            gpsSensor = GetComponent<GPSSensor>();

        // 2. Only add a new one if the drone really has none
        if (gpsSensor == null)
            gpsSensor = gameObject.AddComponent<GPSSensor>();

        // 3. Subscribe to GPS events (remove first so we never subscribe twice)
        if (gpsSensor != null)
        {
            gpsSensor.OnGPSDataUpdated.RemoveListener(ReceiveGPSData);
            gpsSensor.OnGPSDataUpdated.AddListener(ReceiveGPSData);

            gpsSensor.OnGPSSignalLost.RemoveListener(OnGPSSignalLost);
            gpsSensor.OnGPSSignalLost.AddListener(OnGPSSignalLost);

            gpsSensor.OnGPSSignalAcquired.RemoveListener(OnGPSSignalAcquired);
            gpsSensor.OnGPSSignalAcquired.AddListener(OnGPSSignalAcquired);
        }
    }
    
    public override void Initialize()
    {
        //Debug.Log($"{name}: PIEAS_UAV Initialize method called!");

        // CRITICAL: Call base.Initialize() FIRST
        base.Initialize();

        // Prevent multiple initializations
        if (isInitialized) return;

        try
        {
            // Initialize core components in one place
            InitializeCoreComponents();
            isInitialized = true;
        }
        catch (System.Exception e)
        {
            Debug.LogError($"{name}: Initialization failed - {e.Message}");
        }
    }



    private void InitializeCoreComponents()
    {
        //UnityEngine.Random.InitState(0); // same 
        // e.g., seed by episode count + agent hash
        var ep = Academy.IsInitialized ? Academy.Instance.EpisodeCount : 0;
        //UnityEngine.Random.InitState(ep ^ name.GetHashCode()); //different spawn randomness each episode

        // Initialize sensor directions
        //SensorDirections = GetSphereDirections(SensorDensity);
        SensorDirections = GetHorizontalFanDirections(SensorDensity);

        // Initialize cached arrays with proper size
        cachedSensorData = new float[SensorDensity];
        cachedHistogram = new float[BinsCount * AxisCount];

        // Pre-allocate sensor data arrays for pooling
        for (int i = 0; i < 5; i++)
        {
            sensorDataPool.Enqueue(new float[SensorDensity]);
        }

        UAVSet = new PIEAS_UAV[0]; // Start with empty array

        // Initialize GPS and IMU components
        
        InitializeGPS();
        InitializeIMU();
        
        // Initial setup
        if (RandomizeInitialPosition)
        {
            RandomizePosition(UAV, UAVSize, EnvironmentRadius);
        }

        // NOW refresh UAVSet when all UAVs have been initialized
        Invoke(nameof(DelayedUAVSetRefresh), 0.1f);
    }
    private void DelayedUAVSetRefresh()
    {
        RefreshUAVSet();
    }
        
    private void RefreshUAVSet()
    {
        try
        {
            var PIEAS_UAV = FindObjectsByType<PIEAS_UAV>(FindObjectsSortMode.None);

            // Filter out invalid UAVs and self, only include fully initialized UAVs
            UAVSet = PIEAS_UAV.Where(d =>
                d != null &&
                d != this &&
                d.UAV != null &&
                d.isInitialized &&  // Only include fully initialized UAVs
                d.gameObject.activeInHierarchy
            ).ToArray();

            //Debug.Log($"{name}: Found {UAVSet.Length} other initialized UAVs");
        }
        catch (System.Exception e)
        {
            Debug.LogWarning($"{name}: Failed to refresh UAV set - {e.Message}");
            UAVSet = new PIEAS_UAV[0]; // Empty array as fallback
        }
    }

   
    public virtual void Start() // Made virtual for learner override

    {
        if (RandomizeInitialPosition)
        {
            RandomizePosition(transform, UAVSize, EnvironmentRadius);
        }
        //Debug.Log("PIEAS_UAV Start1 method called!");
        // Subscribe to target change events

        currentEulerAngles = Vector3.zero;
        currentAcceleration = Vector3.zero;
        currentAngularVelocity = Vector3.zero;

        // Ensure SwarmManager reference
        if (sm == null)
        {
            sm = FindObjectOfType<SwarmManager>();
            if (sm == null)
            {
                Debug.LogError($"{name}: Cannot find SwarmManager! This UAV will not function properly.");
            }
        }


        // Subscribe to IMU events for more robust data flow
        IMUSensor imuSensor = GetComponent<IMUSensor>();
        if (imuSensor != null)
        {
            imuSensor.OnIMUDataUpdated.RemoveListener(ReceiveIMUData);   // prevent duplicates
            imuSensor.OnIMUDataUpdated.AddListener(ReceiveIMUData);
        }
    }



    void FixedUpdate()
    {

        DebugNavigationStatus();

        // Periodic cache cleanup
        if (Time.time - lastCacheCleanup > BEARING_CACHE_CLEANUP_INTERVAL)
        {
            bearingCache.CleanupCache();
            lastCacheCleanup = Time.time;
        }
        // ---Add the Debug.DrawRay calls here-- -

                // 1. Draw the UAV's current forward direction (BLUE)
        if (SwarmVisualDebug.ShowHeadingRays)
            Debug.DrawRay(UAV.position, UAV.forward * 5f, Color.blue);


        if (currentTarget != null)
        {
            if (SwarmVisualDebug.ShowAimRays)
            {
                Vector3 directionToTarget = (currentTarget.position - UAV.position).normalized;
                Debug.DrawRay(UAV.position, directionToTarget * 5f, Color.red);
            }
        }
        else
        {
            // Draw a placeholder if no target for debugging purposes
            if (SwarmVisualDebug.ShowAimRays)
                Debug.DrawRay(UAV.position, UAV.forward * 2f, Color.gray);
        }

        // ============================================================================
        // ✅ ADD ALTITUDE CONSTRAINT CODE HERE! (RIGHT AFTER DEBUG DRAWING)
        // ============================================================================
        if (enforceAltitudeLimits)
        {
            Vector3 currentPosition = UAV.position;
            float currentAltitude = currentPosition.y;

            // Clamp altitude to safe range
            if (currentAltitude < minAltitude || currentAltitude > maxAltitude)
            {
                currentPosition.y = Mathf.Clamp(currentAltitude, minAltitude, maxAltitude);
                UAV.position = currentPosition;

                // Penalty for violating limits
                if (currentAltitude < minAltitude)
                {
                    //AddReward(-0.05f);  // Too low
                    altitudePenalty = -0.05f;//// Too low
                }
                else if (currentAltitude > maxAltitude)
                {
                    //AddReward(-0.02f);  // Too high
                    altitudePenalty = -0.02f;// Too high
                }
                else
                {
                    altitudePenalty = 0f; // no penalty this step
                }
                
            }

        }
    }

    protected virtual void UpdatePreviousDistance() //never delete
    {
        // Default implementation - can be overridden by derived classes
        // This method is available for learner classes that need distance tracking
        Debug.Log($"{name}: Base UpdatePreviousDistance called (override in derived class if needed)");
    }

    // NEW: Update GPS target data whenever target changes
    public void UpdateGPSTargetData()
    {
        if (!isGPSValid || currentTarget == null || gpsSensor == null) return;

        //targetGPS = gpsSensor.GetGPSForWorldPosition(currentTarget.position);
        // Get GPS data from target instead of converting Unity position
        if (sm != null)
        {
            targetGPS = sm.GetTargetGPSData(currentTarget);
            // If SwarmManager couldn't provide GPS data, try converting Unity position
            if (!targetGPS.isValid)
            {
                targetGPS = gpsSensor.GetGPSForWorldPosition(currentTarget.position);
            }
        }
        else
        {
            // Fallback to Unity position conversion
            targetGPS = gpsSensor.GetGPSForWorldPosition(currentTarget.position);
        }
                
        if (targetGPS.isValid)
        {
            currentGPSBearing = AerialBearingCalculations.CalculateGPSBearing(currentGPS, targetGPS);
            gpsDistanceToTarget = AerialBearingCalculations.CalculateGPSDistance(currentGPS, targetGPS);

            // Update navigation mode
            if (hybridNavigation)
            {
                currentNavMode = gpsDistanceToTarget > gpsToUnitySwitch ? NavigationMode.GPS : NavigationMode.Unity;
            }
            
            //Debug.Log($"{name}: GPS Target Updated - Bearing: {currentGPSBearing:F1}°, Distance: {gpsDistanceToTarget:F1}m, Mode: {currentNavMode}");
            
        }
        else
        {
            // Fall back to Unity navigation if GPS data is invalid
            currentNavMode = NavigationMode.Unity;
            Debug.LogWarning($"{name}: Invalid GPS target data, switching to Unity navigation");
            
        }
    }


    private void OnDestroy()
    {
        // Unsubscribe to prevent memory leaks
        
        if (gpsSensor != null)
        {
            gpsSensor.OnGPSDataUpdated.RemoveListener(ReceiveGPSData);
            gpsSensor.OnGPSSignalLost.RemoveListener(OnGPSSignalLost);
            gpsSensor.OnGPSSignalAcquired.RemoveListener(OnGPSSignalAcquired);
        }
    }

    private void OnTeammateTargetChanged(PIEAS_UAV agent, Transform newTarget, Transform oldTarget)
    {
        if (agent == this && currentTarget != null)
        {
            UpdateGPSTargetData();
        }
    }


    public override void OnEpisodeBegin()
    {
        //base.OnEpisodeBegin();
        // Reset physics and state first
        ResetAgentState();

        // ✅ CRITICAL FIX: Initialize target from SwarmManager after reset
        // Agents must have a target assigned before OnActionReceived is called
        if (sm != null)
        {
            // Get the agent's assigned target from SwarmManager
            Transform assignedTarget = sm.GetUAVTargetTransform(this);
            if (assignedTarget != null)
            {
                SetCurrentTarget(assignedTarget);
                //if (DebugMode)
                    //Debug.Log($"[{name}] Target initialized: {assignedTarget.name}");
            }
            else
            {
                Debug.LogWarning($"[{name}] No target assigned by SwarmManager at episode start!");
                currentTarget = null; // Explicitly set to null
            }
        }
        else
        {
            Debug.LogWarning($"[{name}] SwarmManager not available in OnEpisodeBegin");
        }
    }


    private void ResetAgentState()  //resetting an individual UAV agent's internal state
    {
        // Reset mission status
        hasReachedTarget = false;
        completionOrder = -1;

        /*if (UAV != null)
        {
            float spawnRange = EnvironmentRadius * 0.8f; // 80% of environment radius

            Vector3 randomPos = new Vector3(
                UnityEngine.Random.Range(-spawnRange, spawnRange),
                UnityEngine.Random.Range(30f, 70f),  // Height range - adjust as needed
                UnityEngine.Random.Range(-spawnRange, spawnRange)
            );

            UAV.position = randomPos;
            UAV.rotation = Quaternion.Euler(0, UnityEngine.Random.Range(0f, 360f), 0);

            Debug.Log($"<color=cyan>[{gameObject.name}] Reset to random position {randomPos}</color>");
        }*/


        // Reset physics
        var rb = UAV?.GetComponent<Rigidbody>();
        if (rb != null)
        {
            rb.linearVelocity = Vector3.zero;
            rb.angularVelocity = Vector3.zero;
        }

        // Reset cached values
        currentAttractiveForce = Vector3.zero;
        currentDirectionToTarget = Vector3.zero;
        currentDistanceToTarget = 0f;
    }

    public void AddCoreAgentObservations(VectorSensor sensor)
    {
        if (UAV == null)
        {
            sensor.AddObservation(Vector3.zero); // Position
            sensor.AddObservation(Vector3.zero); // Forward
            sensor.AddObservation(Vector3.zero); // Velocity
            sensor.AddObservation(Vector3.zero); // Angular Velocity (3) ← NEW
            return;
        }
        Rigidbody rb = UAV.GetComponent<Rigidbody>();
        // Agent's position (normalized)
        sensor.AddObservation(UAV.position / EnvironmentRadius); // 3 floats

        // Agent orientation
        sensor.AddObservation(UAV.forward); // 3 floats

        // Agent velocity
        if (UAV.GetComponent<Rigidbody>() != null)
        {
            Vector3 localVelocity = UAV.InverseTransformDirection(UAV.GetComponent<Rigidbody>().linearVelocity);//.linearVelocity
            sensor.AddObservation(localVelocity / velocidadMax); // 3 floats, normalized
        }
        else
        {
            sensor.AddObservation(Vector3.zero); // 3 floats
        }
        // Total: 9 observations
        // ═══════════════════════════════════════════════════════════════
        // ✅ NEW: Angular velocity (local space, normalized) - 3 floats
        // Critical for learning turning rates and momentum control!
        // ═══════════════════════════════════════════════════════════════
        if (rb != null)
        {
            Vector3 localAngularVelocity = UAV.InverseTransformDirection(rb.angularVelocity);
            float maxAngularSpeed = maxTurnRate * Mathf.Deg2Rad; // Convert to rad/s
            sensor.AddObservation(localAngularVelocity / maxAngularSpeed); // Normalized
        }
        else
        {
            sensor.AddObservation(Vector3.zero);
        }
        // Total: 12 observations (was 9)
    }



    public void AddAllTargetsObservations(VectorSensor sensor)
    {
        // Observe ALL targets in environment (no duplication!)
        for (int i = 0; i < MAX_OBSERVABLE_TARGETS; i++)
        {
            if (sm!= null && i < sm.GetTargetCount())
            {
                Transform target = sm.GetTargetByIndex(i);
                AddSingleTargetObservation(sensor, target, i);
            }
            else
            {
                // Pad with zeros if fewer targets exist
                AddZeroTargetObservation(sensor);
            }
        }
        
        
    }


    public void AddSingleTargetObservation(VectorSensor sensor, Transform target, int targetIndex)
    {
        if (target == null || UAV == null)
        {
            AddZeroTargetObservation(sensor);
            return;
        }
                
        // SINGLE BEARING CALCULATION using our improved method
        Vector3 targetBearing;
        float distance;
        // Use GPS - enhanced bearing calculation
        if (useGPSNavigation && gpsSensor != null && isGPSValid)
        {
            GPSData targetGPSCoord = gpsSensor.GetGPSForWorldPosition(target.position);
            if (targetGPSCoord.isValid)
            {
                targetBearing = AerialBearingCalculations.CalculateHybridBearing(
                UAV, target.position, gpsSensor, targetGPSCoord, gpsToUnitySwitch);
                distance = (float)AerialBearingCalculations.CalculateGPSDistance(currentGPS, targetGPSCoord);
            }
            else
            {
                // Fall back to Unity calculation
                targetBearing = AerialBearingCalculations.CalculateRelativeBearing3D(UAV, target.position);
                distance = Vector3.Distance(UAV.position, target.position);
            }
        }
        else
        {
            // Fallback to original Unity-based calculation
            targetBearing = AerialBearingCalculations.CalculateRelativeBearing3D(UAV, target.position);
            distance = Vector3.Distance(UAV.position, target.position);
        }
        
        sensor.AddObservation(targetBearing);                               // Direction in local space (3)
        sensor.AddObservation(distance / EnvironmentRadius); // Normalized distance (1)
        sensor.AddObservation(targetIndex / (float)(MAX_OBSERVABLE_TARGETS - 1)); // Normalized target ID (1)
        

        // Target status info
        bool isMyTarget = (currentTarget == target);
        sensor.AddObservation(isMyTarget ? 1f : 0f);                       // (1)
        //bool isCompleted = SwarmManager.Instance.IsTargetReached(target) ; 
        //int agentsOnTarget = SwarmManager.Instance.GetAgentCountForTarget(target) ;
        //int totalAgents = sm?.allUAVs?.Count ?? 1;

        //sensor.AddObservation(isMyTarget); // Is this my assigned target? (1)
        

        // Cache current target calculations for reuse
        
        if (isMyTarget)
        {
            currentTargetBearing = targetBearing;
            currentDirectionToTarget = target.position - UAV.position; // Keep for compatibility
            currentDistanceToTarget = distance;
            currentAttractiveForce = currentDirectionToTarget.normalized * (attractiveGain * distance);
            // === Capacity-aware scaling (new) ===
            if (sm != null && currentTarget != null)
            {
                int ti = sm.GetTargetIndex(currentTarget);
                int ct = sm.GetUAVCountForTarget(ti);
                int cap = sm.GetTargetCapacity(ti);   // ← add this getter in SwarmManager
                float fill = (cap > 0) ? Mathf.Clamp01((float)ct / cap) : 0f;
                float capacityBoost = 1f / (1f + Mathf.Exp(4f * (fill - 1f))); // ~1 when under-filled, ~0.12 when over-filled
                currentAttractiveForce *= capacityBoost;
            }
        }

    }

    public void AddZeroTargetObservation(VectorSensor sensor)
    {
        sensor.AddObservation(Vector3.zero); // Direction (3)
        sensor.AddObservation(0f);           // Distance (1)
        sensor.AddObservation(-1f);          // Target ID (-1 = no target) (1)
        sensor.AddObservation(false);        // Not my target (1)

        //sensor.AddObservation(false);        // Not completed (1)
        //sensor.AddObservation(0f);           // No agents (1)

        // Total: 6 observations
    }

    // ADD GPS-specific observations
    public void AddGPSObservations(VectorSensor sensor)
    {
        if (!useGPSNavigation || !isGPSValid || gpsSensor == null)
        {
            // Add zeros if GPS not available
            for (int i = 0; i < 8; i++) sensor.AddObservation(0f);
            return;
        }

        // GPS position (normalized to local area)
        Vector3 gpsPosition = gpsSensor.GetUnityWorldPosition();
        sensor.AddObservation(gpsPosition / EnvironmentRadius);      // (3)

        // GPS accuracy and speed
        sensor.AddObservation(currentGPS.horizontalAccuracy / 20f); // (1)
        sensor.AddObservation(currentGPS.speed / velocidadMax);     // (1)

        // GPS bearing to target as sin/cos (no jump at 0°/360°) + distance
        if (currentTarget != null && targetGPS.isValid)
        {
            float br = (float)currentGPSBearing * Mathf.Deg2Rad;
            sensor.AddObservation(Mathf.Sin(br));                                                    // (1)
            sensor.AddObservation(Mathf.Cos(br));                                                    // (1)
            sensor.AddObservation(Mathf.Clamp01((float)(gpsDistanceToTarget / EnvironmentRadius))); // (1)
        }
        else
        {
            sensor.AddObservation(0f); // no bearing (sin)
            sensor.AddObservation(0f); // no bearing (cos)
            sensor.AddObservation(0f); // no distance
        }

        // Total: 3 + 1 + 1 + 3 = 8 observations
    }
    /*public void AddGPSObservations(VectorSensor sensor)
    {
        if (!useGPSNavigation || !isGPSValid || gpsSensor == null)
        {
            // Add zeros if GPS not available
            for (int i = 0; i < 8; i++) sensor.AddObservation(0f);
            return;
        }

        // GPS position (normalized to local area)
        Vector3 gpsPosition = gpsSensor.GetUnityWorldPosition();
        sensor.AddObservation(gpsPosition / EnvironmentRadius); // 3 observations

        // GPS accuracy indicators
        sensor.AddObservation(currentGPS.horizontalAccuracy / 20f); // Normalized to typical 20m accuracy (1)
        sensor.AddObservation(currentGPS.speed / velocidadMax);      // Normalized GPS speed (1)

        // GPS bearing to target (if available)
        if (currentTarget != null && targetGPS.isValid)
        {
            sensor.AddObservation((float)(currentGPSBearing / 360f)); // Normalized GPS bearing (1)
            sensor.AddObservation(Mathf.Clamp01((float)(gpsDistanceToTarget / EnvironmentRadius))); // Normalized GPS distance (1)
        }
        else
        {
            sensor.AddObservation(0f); // No GPS bearing
            sensor.AddObservation(0f); // No GPS distance
        }

        // Navigation mode indicator
        sensor.AddObservation((int)currentNavMode / 2f); // Normalized mode (0=Unity, 0.5=GPS, 1=Hybrid) (1)

        // Total: 8 observations
    }*/

    public void AddNavigationObservations(VectorSensor sensor)
    {
        if (!Stage1 || currentTarget == null)
        {
            sensor.AddObservation(Vector3.zero);
            return;
        }

        Vector3 normalizedAttractiveForce = currentAttractiveForce / (attractiveGain * EnvironmentRadius);
        sensor.AddObservation(normalizedAttractiveForce);

        // Total: 3 observations
    }

    public void AddFormationObservations(VectorSensor sensor)
    {
        if (!Stage2)
        {
            // Add zeros if Stage2 not active
            for (int i = 0; i < BinsCount * AxisCount; i++)
            {
                sensor.AddObservation(0f); // 90 zeros
            }
            sensor.AddObservation(Vector3.zero); // 3 zeros
            sensor.AddObservation(0f); // 1 zero
            return; // Total: 94 observations
        }
        // Use cached histogram data if available
        float currentTime = Time.time;
        if (currentTime - lastFormationUpdate >= (1f / formationUpdateFrequency))
        {
            cachedHistogram = GetHistogramOfAxisDistances(UAV);
            lastFormationUpdate = currentTime;
        }

        // Add histogram data
        for (int i = 0; i < cachedHistogram.Length; i++)
        {
            sensor.AddObservation(cachedHistogram[i]);
        }
        
        Vector3 repulsiveForce = CalculateUAVRepulsiveForce();
        sensor.AddObservation(repulsiveForce.normalized); // 3 floats
        
        sensor.AddObservation(repulsiveForce.magnitude / (repulsiveGain * Mathf.Max(UAVSet.Length, 1)));
        // Total: 94 observations
    }
    public void AddObstacleObservations(VectorSensor sensor)
    {
        if (!Stage3)
        {
            // Add zeros if Stage3 not active
            for (int i = 0; i < SensorDensity; i++)
            {
                sensor.AddObservation(0f); // 30 zeros
            }
            sensor.AddObservation(Vector3.zero); // 3 zeros
            return; // Total: 33 observations
        }
        float[] sensorData = GetSensorData(SensorRange);
        float[] distances = GetAllSensorDistances(sensorData);
        
        // Add sensor readings
        for (int i = 0; i < SensorDensity; i++)
        {
            if (i < sensorData.Length)
                sensor.AddObservation(sensorData[i]);
            else
                sensor.AddObservation(0f);
        }
        
        //var obstacleRepulsiveForce = CalculateRepulsiveForce(GetAllSensorDistances(sensorData), GetSphereDirections(SensorDensity));
        Vector3 obstacleRepulsiveForce = CalculateRepulsiveForce(distances, SensorDirections);
        sensor.AddObservation(Sigmoid(obstacleRepulsiveForce));
        
    }

    public void AddIMUObservations(VectorSensor sensor)
    {
        if (!useIMUObservations || (Time.time - lastIMUUpdate) > 1f) // Data is stale
        {
            // Add zeros if IMU disabled
            for (int i = 0; i < 18; i++)
            {
                sensor.AddObservation(0f);  // 18 zeros total
            }
            return; // Total: 18 observations
        }

        // Normalized Euler angles using sine/cosine
        Vector3 eulerNormalized = new Vector3(
            Mathf.Sin(currentEulerAngles.x * Mathf.Deg2Rad),// Roll
            Mathf.Sin(currentEulerAngles.y * Mathf.Deg2Rad),// Pitch
            Mathf.Sin(currentEulerAngles.z * Mathf.Deg2Rad)// Yaw
        );
        sensor.AddObservation(eulerNormalized); // 3 observations

        // Normalized linear acceleration
        Vector3 accelNormalized = Vector3.ClampMagnitude(currentAcceleration / maxAcceleration, 1f);
        sensor.AddObservation(accelNormalized); // 3 observations

        // Normalized angular velocity
        Vector3 angVelNormalized = Vector3.ClampMagnitude(currentAngularVelocity / maxAngularVelocity, 1f);
        sensor.AddObservation(angVelNormalized); // 3 observations
                                                 

        // Up vector (gravity alignment)(useful for attitude control)
        
        Vector3 upVector = UAV != null ? UAV.transform.up : Vector3.up;
        sensor.AddObservation(upVector); // 3 observations

        // Motion intensity scalars
        float accelMagnitude = Mathf.Clamp01(currentAcceleration.magnitude / maxAcceleration);
        float angVelMagnitude = Mathf.Clamp01(currentAngularVelocity.magnitude / maxAngularVelocity);
        sensor.AddObservation(accelMagnitude); // 1 observation
        sensor.AddObservation(angVelMagnitude); // 1 observation

        // Additional IMU - derived features.Forward vector for navigation context
        Vector3 forwardVector = UAV != null ? UAV.transform.forward : Vector3.forward;
        sensor.AddObservation(forwardVector); // 3 observations

        // Stability indicator (low values = stable flight)
        float stabilityIndicator = (accelMagnitude + angVelMagnitude) / 2f;
        sensor.AddObservation(stabilityIndicator); // 1 observation

        // Total: 18 observations
    }
    

    public override void CollectObservations(VectorSensor sensor)
    {
        //Ensure CONSISTENT observation count regardless of state

        // Core agent state (always included)
        AddCoreAgentObservations(sensor);           // 9 observations
        // Target information (always included)
        if (ValidateSwarmManager())
        {
            AddAllTargetsObservations(sensor);      // 16 observations
        }
        else
        {
            Debug.LogWarning($"{name}: SwarmManager not available, using zero observations");
            // Add zeros if SwarmManager invalid
            for (int i = 0; i < MAX_OBSERVABLE_TARGETS; i++)
            {
                AddZeroTargetObservation(sensor);   // 16 observations (zeros)
            }
        }
        // Current target assignment
        //int currentTarget = SwarmManager.Instance.GetUAVTarget(this);
        //sensor.AddOneHotObservation(currentTarget, SwarmManager.Instance.GetTargetCount());
        //int targetCount = sm != null ? sm.GetTargetCount() : 0;
        int targetCount = sm != null ? sm.GetTargetCount() : 1; // Safe default
        int currentIdx = (sm != null) ? sm.GetUAVTarget(this) : -1;

        // Safe one - hot that handles edge cases
        int oneHotSize = Mathf.Max(1, targetCount);
        // manual one-hot that's safe if index == -1 or targetCount == 0
        for (int i = 0; i < oneHotSize; i++)
            sensor.AddObservation((currentIdx == i) ? 1f : 0f);

        // Target load distribution with consistent sizing
        //string myPolicy = GetComponent<BehaviorParameters>().BehaviorName;
        string myPolicy = GetComponent<BehaviorParameters>()?.BehaviorName ?? "Unknown";
        //float[] distribution = (sm != null) ? sm.GetTargetDistribution(this) : new float[MAX_OBSERVABLE_TARGETS];

        float[] distribution = (sm != null) ? sm.GetTargetDistributionForPolicy(myPolicy): new float[MAX_OBSERVABLE_TARGETS];

        //float[] distribution = sm.GetTargetDistribution();
       // sensor.AddObservation(distribution);
        // Ensure consistent array size
        for (int i = 0; i < MAX_OBSERVABLE_TARGETS; i++)
        {
            if (i < distribution.Length)
                sensor.AddObservation(distribution[i]);
            else
                sensor.AddObservation(0f);
        }

        // Stage-specific observations
        AddNavigationObservations(sensor);          // 3 observations
        AddFormationObservations(sensor);           // 94 observations  
        
        AddObstacleObservations(sensor);            // 33 observations

        // ALWAYS add these optional features for consistent observation space
        AddIMUObservations(sensor);                 // 18 observations
        AddGPSObservations(sensor);                 // +8 observations
        AddAerialBearingObservations(sensor);       // 8 observations (ALWAYS ADD)
        
    }

    
    public bool ValidateSwarmManager()
    {
        if (sm == null)
        {
            // Try to find SwarmManager in scene (non-singleton approach)
            sm = FindObjectOfType<SwarmManager>();
            if (sm == null)
            {
                Debug.LogError($"{name}: No SwarmManager found in scene!");
                return false;
            }
        }

        return sm.AreTargetsAvailable();
    }
    //=========================
    // ACTION HANDLING
    // ===========================


    public int HandleTargetSelection(int selectedTargetIndex)  //voronoi capable
    {
        if (!ValidateSwarmManager()) return -1;

        var mgr = sm;
        int n = mgr.GetTargetCount();
        if (n <= 0) return -1;

        int idx = Mathf.Clamp(selectedTargetIndex, 0, n - 1);

        // 🔹 PPO no longer requests targets — Voronoi decides externally.
        // So we simply fetch whichever target the SwarmManager (or Voronoi) already assigned.
        int effective = mgr.GetUAVTarget(this);

        // Optional logging:
        Debug.Log($"{name}: current assigned target = {effective} (requested {idx}, ignored)");

        return effective;
    }


    /// <summary>
    /// Advanced PIEAS_UAV-style obstacle avoidance
    /// </summary>
    private Vector3 CalculateAdvancedAvoidanceDirection(Vector3 originalDirection, RaycastHit obstacleHit)
    {
        if (UAV == null) return originalDirection;

        // Reflection is the last resort
        Vector3 reflectionDir = Vector3.Reflect(originalDirection, obstacleHit.normal);

        // Angles to check (in preference order)
        // We prefer smaller deviations from the original path
        float[] checkAngles = new float[] { 30f, -30f, 45f, -45f, 60f, -60f, 90f, -90f };

        float sideCheckRange = ObstacleDetectionRange * 0.8f; // Slightly shorter than main detection
        RaycastHit tempHit;

        foreach (float angle in checkAngles)
        {
            // Rotate original direction by 'angle' around Y axis
            Vector3 testDir = Quaternion.Euler(0, angle, 0) * originalDirection;
            testDir.Normalize();

            // Check if this direction is clear
            // Start slightly outside the UAV to avoid self-collision
            Vector3 origin = UAV.position + testDir * (UAVSize * 0.55f); 
            
            bool isBlocked = Physics.Raycast(origin, testDir, out tempHit, sideCheckRange, ObstacleLayer);

            if (!isBlocked)
            {
                // Found a clear path!
                return testDir;
            }
        }

        // ═══════════════════════════════════════════════════════════
        // EMERGENCY ESCAPE: All horizontal paths blocked
        // ═══════════════════════════════════════════════════════════
        
        // Try moving UP to escape tight spaces
        Vector3 upDir = Vector3.up;
        bool upBlocked = Physics.Raycast(UAV.position, upDir, out tempHit, sideCheckRange, ObstacleLayer);
        
        if (!upBlocked)
        {
            if (DebugMode && StepCount % 50 == 0)
            {
                Debug.Log($"[{name}] EMERGENCY ESCAPE: Moving UP (all horizontal blocked)");
            }
            return upDir;
        }

        // Last resort: reflection with slight upward bias to break deadlock
        Vector3 escapeBias = new Vector3(0, 0.3f, 0); // Bias upward
        Vector3 finalEscape = (reflectionDir + escapeBias).normalized;
        
        if (DebugMode && StepCount % 50 == 0)
        {
            Debug.LogWarning($"[{name}] TRAPPED: Using biased reflection");
        }
        
        return finalEscape;
    }

    /// <summary>
    /// Enhanced obstacle detection combining both approaches
    /// </summary>
    public bool IsObstacleDetectedEnhanced(Vector3 direction, out RaycastHit hitInfo)
    {
        if (UAV == null)
        {
            hitInfo = new RaycastHit();
            return false;
        }
        
        direction = UAV.TransformDirection(direction.normalized);
        Vector3 rayOrigin = UAV.position + direction.normalized * (UAVSize * 0.1f);

        // Use the more comprehensive detection range
        float detectionRange = Mathf.Max(ObstacleDetectionRange, SensorRange * 0.5f);

        if (Physics.Raycast(rayOrigin, direction, out hitInfo, detectionRange, ObstacleLayer))
        {
            // ✅ CRITICAL FIX: Ignore targets for navigation avoidance!
            // If we detect a target, we should NOT steer away from it.
            // Check if layer name contains "Target" or is the Target layer
            if (hitInfo.collider.gameObject.layer == LayerMask.NameToLayer("target") || 
                hitInfo.collider.CompareTag("Target"))
            {
                return false; // It's a target, don't avoid it
            }
            return true; // It's a real obstacle (building/wall)
        }
        return false;
    }


    // Add this helper method for default IMU observations

    public override void OnActionReceived(ActionBuffers actionBuffers)
    {
                
        if (UAV == null )
        {
            Debug.LogWarning("Invalid state — skipping actions.");
            return;
        }
        
        
        HandleTargetSelection(actionBuffers.DiscreteActions[0]);  //NN decides target
       
        HandleMovement(actionBuffers.ContinuousActions);// NN decides movement

    }


    public override void Heuristic(in ActionBuffers actionsOut)
    {
        var discreteActions = actionsOut.DiscreteActions;
        var continuousActions = actionsOut.ContinuousActions;
        
        
        // Random movement for exploration
        continuousActions[0] = UnityEngine.Random.Range(-1f, 1f);
        continuousActions[1] = UnityEngine.Random.Range(-1f, 1f);
        continuousActions[2] = UnityEngine.Random.Range(-1f, 1f);
    }


    
    static readonly Collider[] _spawnHits = new Collider[32];
    static int _fallbackIndex = 0;

    // Pass a proper obstacleMask from inspector (e.g., Buildings, Terrain, Static)
    // and, optionally, a uavMask to avoid spawning on top of teammates.
    
    public static bool RandomizePosition(
    Transform tr,
    float agentRadius,
    float envRadius,
    float minClearance = 1.5f,
    int maxTries = 30,
    LayerMask obstacleMask = default,   // e.g. Buildings, Terrain
    LayerMask uavMask = default,        // optional: other agents
    bool useGroundRaycast = true,
    float fixedY = 2f,
    Vector3? arenaCenterOverride = null // optional custom center
)
    {
        if (tr == null) return false;

        Vector3 center = arenaCenterOverride ?? Vector3.zero;
        float safeR = Mathf.Max(0.1f, agentRadius * minClearance);

        // --- disable self-colliders temporarily (avoids self-hits)
        var ownCols = tr.GetComponentsInChildren<Collider>();
        bool[] prev = null;
        if (ownCols.Length > 0)
        {
            prev = new bool[ownCols.Length];
            for (int i = 0; i < ownCols.Length; i++)
            {
                prev[i] = ownCols[i].enabled;
                ownCols[i].enabled = false;
            }
        }

        try
        {
            for (int i = 0; i < maxTries; i++)
            {
                // --- fast random XZ sampling (efficient)
                Vector2 circle = UnityEngine.Random.insideUnitCircle * (envRadius * 0.8f);
                Vector3 pos = new Vector3(center.x + circle.x, center.y + fixedY, center.z + circle.y);

                // --- optional ground raycast
                if (useGroundRaycast)
                {
                    Vector3 from = pos + Vector3.up * 100f;
                    if (Physics.Raycast(from, Vector3.down, out var hit, 1000f, obstacleMask, QueryTriggerInteraction.Ignore))
                        pos.y = hit.point.y + safeR * 0.667f;
                }

                // --- quick overlap check against obstacles
                int obsCount = Physics.OverlapSphereNonAlloc(pos, safeR, _spawnHits, obstacleMask, QueryTriggerInteraction.Ignore);
                if (obsCount > 0) continue;

                // --- quick overlap check against other UAVs
                if (uavMask.value != 0)
                {
                    int uavCount = Physics.OverlapSphereNonAlloc(pos, safeR, _spawnHits, uavMask, QueryTriggerInteraction.Ignore);
                    if (uavCount > 0) continue;
                }

                // --- clamp inside arena
                Vector3 off = pos - center;
                float r = new Vector2(off.x, off.z).magnitude;
                float maxR = envRadius - safeR;
                if (r > maxR)
                {
                    Vector2 dir = new Vector2(off.x, off.z).normalized * maxR;
                    pos.x = center.x + dir.x;
                    pos.z = center.z + dir.y;
                }

                // --- apply safely (handles Rigidbody)
                var rb = tr.GetComponent<Rigidbody>();
                if (rb && !rb.isKinematic)
                {
                    rb.linearVelocity = Vector3.zero;
                    rb.angularVelocity = Vector3.zero;
                    rb.MovePosition(pos);
                }
                else tr.position = pos;

                return true; // ✅ success
            }

            // --- fallback if all tries failed
            int gridSize = 4;
            int gx = _fallbackIndex % gridSize;
            int gz = _fallbackIndex / gridSize;
            _fallbackIndex++;

            float spacing = Mathf.Max(5f, agentRadius * 4f);
            Vector3 gridPos = new Vector3(
                center.x + (gx - gridSize / 2f) * spacing,
                center.y + fixedY,
                center.z + (gz - gridSize / 2f) * spacing
            );

            var rb2 = tr.GetComponent<Rigidbody>();
            if (rb2 && !rb2.isKinematic)
            {
                rb2.linearVelocity = Vector3.zero;
                rb2.angularVelocity = Vector3.zero;
                rb2.MovePosition(gridPos);
            }
            else tr.position = gridPos;

            Debug.LogWarning($"{tr.name} placed at fallback grid position {gridPos}");
            return false; // used fallback
        }
        finally
        {
            // --- re-enable colliders
            if (ownCols != null)
                for (int i = 0; i < ownCols.Length; i++)
                    ownCols[i].enabled = prev[i];
        }
    }


    protected Vector3[] GetSphereDirections(int numDirections)
    {
        var pts = new Vector3[numDirections];
        var inc = Mathf.PI * (3 - Mathf.Sqrt(5));
        var off = 2f / numDirections;

        foreach (var k in Enumerable.Range(0, numDirections))
        {
            var y = k * off - 1 + (off / 2);
            var r = Mathf.Sqrt(1 - y * y);
            var phi = k * inc;
            var x = (float)(Mathf.Cos(phi) * r);
            var z = (float)(Mathf.Sin(phi) * r);
            pts[k] = new Vector3(x, y, z);
        }

        return pts;
    }
    // Horizontal ring of directions in the XZ plane (world-up reference).
    // Replaces the full-sphere distribution: all rays lie near the horizon,
    // where building walls are, instead of wasting ~2/3 of them on sky/ground.
    protected Vector3[] GetHorizontalFanDirections(int numDirections)
    {
        var pts = new Vector3[numDirections];
        float step = 360f / numDirections;
        for (int i = 0; i < numDirections; i++)
        {
            float a = i * step * Mathf.Deg2Rad;
            pts[i] = new Vector3(Mathf.Sin(a), 0f, Mathf.Cos(a)); // unit vectors in XZ plane
        }
        return pts;
    }
    protected float[] GetSensorData(float range)
    {
        // Safety checks
        if (UAV == null || SensorDirections == null)
        {
            return cachedSensorData ?? new float[SensorDensity];
        }

        float currentTime = Time.time;

        // Only update sensors at specified frequency
        if (currentTime - lastSensorUpdate >= (1f / sensorUpdateFrequency))
        {
            if (cachedSensorData == null)
                cachedSensorData = new float[SensorDirections.Length];

            UpdateSensorDataInternal(range);
            lastSensorUpdate = currentTime;
        }
        return cachedSensorData;
    }

    private void UpdateSensorDataInternal(float range)
    {
        if (cachedSensorData == null || SensorDirections == null || UAV == null) return;
                        
        RaycastHit hit;

        // Heading = horizontal travel direction (yaw only), ignoring body pitch.
        // Falls back to the drone's forward projected onto XZ when nearly stationary.
        Rigidbody sensorRb = UAV != null ? UAV.GetComponent<Rigidbody>() : null;
        Vector3 vel = sensorRb != null ? sensorRb.linearVelocity : Vector3.zero;
        Vector3 flatVel = new Vector3(vel.x, 0f, vel.z);
        Vector3 heading = flatVel.sqrMagnitude > 0.01f
            ? flatVel.normalized
            : Vector3.ProjectOnPlane(UAV.forward, Vector3.up).normalized;
        if (heading.sqrMagnitude < 0.001f) heading = Vector3.forward;
        Quaternion yaw = Quaternion.LookRotation(heading, Vector3.up);

        for (int i = 0; i < SensorDirections.Length && i < cachedSensorData.Length; i++)
        {
            // Rotate the world-horizontal fan to follow the heading (yaw only -> pitch-independent)
            Vector3 dir = yaw * SensorDirections[i];
            Vector3 origin = UAV.position - dir * (UAVSize / 2f);

            bool hasHit = Physics.SphereCast(origin, UAVSize / 2f, dir, out hit, range, ObstacleLayer);
            cachedSensorData[i] = hasHit ? 1f - hit.distance / range : 0f;
        }

        /*for (int i = 0; i < SensorDirections.Length && i < cachedSensorData.Length; i++)
        {
            Vector3 origin = UAV.position - UAV.TransformDirection(SensorDirections[i]) * (UAVSize / 2f);
            Vector3 dir = UAV.TransformDirection(SensorDirections[i]);
            
            //Debug.DrawLine(origin, origin + dir * range, Color.yellow);
            //bool hasHit = Physics.SphereCast(origin, UAVSize / 2f, dir, out hit, range, ObstacleMask);// 30 Physics.SphereCast calls per frame per UAV!
            bool hasHit = Physics.SphereCast(origin, UAVSize/2f, dir, out hit, range, ObstacleLayer);
            cachedSensorData[i] = hasHit ? 1f - hit.distance / range : 0f;
        }*/
        
    }

    public float[] GetAllSensorDistances(float[] sensorData)
    {
        if (sensorData == null)
            return new float[0];

        float[] distances = new float[sensorData.Length]; // Array, not float

        for (int i = 0; i < sensorData.Length; i++)
        {
            if (sensorData[i] > 0) // If an obstacle is detected
            {
                distances[i] = SensorRange * (1f - sensorData[i]); // Convert proximity to distance
            }
            else
            {
                distances[i] = float.MaxValue; // No obstacle detected
            }
        }
        return distances;
    }

    protected float[] GetHistogramOfAxisDistances(Transform transform)
    {
        //if (other == null || other.IsOutOfMission) continue;   // use the loop's variable name
        float[] hist = new float[BinsCount * AxisCount];
        if (UAVSet == null || UAVSet.Length == 0) return hist; // Early exit if no other UAVs
        
        int x, y, z;
        float bin_scalar = (BinsCount - 1f) / (CommunicationRadius * 2f);
        int x_offset = 0, y_offset = BinsCount, z_offset = BinsCount * 2;
        float d;
        
        int validUAVs = 0;
        for (int i=0; i<UAVSet.Length; i++)
        {
            if (UAVSet[i] == null || UAVSet[i].UAV == null) continue; // Skip null UAVs
            validUAVs++;

            // Use agentTransform instead of UAV for the current agent's position
            x = Mathf.RoundToInt((transform.position.x - UAVSet[i].transform.position.x + CommunicationRadius) * bin_scalar) + x_offset;
            y = Mathf.RoundToInt((transform.position.y - UAVSet[i].transform.position.y + CommunicationRadius) * bin_scalar) + y_offset;
            z = Mathf.RoundToInt((transform.position.z - UAVSet[i].transform.position.z + CommunicationRadius) * bin_scalar) + z_offset;

            d = (transform.position - UAVSet[i].transform.position).magnitude;

            if (d >= SafeDistance && d <= CommunicationRadius)
            {
                hist[x] += (1f - Sigmoid(d)) / (UAVSet.Length * AxisCount);
                hist[y] += (1f - Sigmoid(d)) / (UAVSet.Length * AxisCount);
                hist[z] += (1f - Sigmoid(d)) / (UAVSet.Length * AxisCount);
            }
            else if(d < SafeDistance)
            {
                //hist[x] -= 1f;
                //hist[y] -= 1f;
                //hist[z] -= 1f;

                float penalty = (SafeDistance - d) / SafeDistance; // 0 → 1
                hist[x] -= penalty / (UAVSet.Length * AxisCount);
                hist[y] -= penalty / (UAVSet.Length * AxisCount);
                hist[z] -= penalty / (UAVSet.Length * AxisCount);
            }
        }

        return hist;
    }

    protected float Sigmoid(float v)
    {
        return v / (1f + Mathf.Abs(v));
    }

    protected Vector3 Sigmoid(Vector3 v)
    {
        return new Vector3(Sigmoid(v.x), Sigmoid(v.y), Sigmoid(v.z));
    }

    public (float distance, Vector3 force,Vector3 direction) CalculateAttractiveForce()
    {
        if (currentTarget == null || UAV == null)
        {
            return (0f, Vector3.zero, Vector3.zero);
        }

                
        // Use consistent distance calculation
        Vector3 worldDirection = currentTarget.position - UAV.position;
        float distance = worldDirection.magnitude;

        if (distance < MIN_DISTANCE_THRESHOLD)
        {
            return (0f, Vector3.zero, Vector3.zero);
        }

        Vector3 normalizedDirection = worldDirection / distance; // More efficient than .normalized
        // Hybrid: linear growth far away, strong pull near target
        float scaledStrength = Mathf.Clamp(distance, 5f, 30f);
        Vector3 attractiveForce = normalizedDirection * (attractiveGain * scaledStrength);

        return (distance, attractiveForce, worldDirection);

       
    }
    
    public Vector3 CalculateRepulsiveForce(float[] sensorDistances, Vector3[] sensorDirections)
    {
        Vector3 totalRepulsiveForce = Vector3.zero;

        for (int i = 0; i < sensorDistances.Length; i++)
        {
            float distance = sensorDistances[i];

            if (distance <= MAX_OBSTACLE_DISTANCE)
            {
                // Normalized distance: closer to 1 means closer to the obstacle
                float normalizedDist = (MAX_OBSTACLE_DISTANCE - distance) / MAX_OBSTACLE_DISTANCE;

                float repulsiveStrength;

                if (distance <= CRASH_DISTANCE)
                {
                    // Max repulsion to urgently avoid crash
                    repulsiveStrength = rep_gain * 5f; // You can tweak this multiplier
                }
                else
                {
                    // ✅ FIX: Proximity-based (closer = stronger)
                float proximity = 1f - (distance / MAX_OBSTACLE_DISTANCE); // 1 when close, 0 when far
                repulsiveStrength = rep_gain * proximity * proximity * 3f; // Quadratic falloff
                    // Use exponential decay to smoothly scale repulsion based on proximity
                    //repulsiveStrength = rep_gain * Mathf.Exp(-Mathf.Pow(normalizedDist, 2));
                }

                // Apply force in the opposite direction of the sensor (away from obstacle)
                Vector3 repulsiveForce = -sensorDirections[i].normalized * repulsiveStrength;

                // Sum up the repulsive forces
                totalRepulsiveForce += repulsiveForce;
            }
        }

        return totalRepulsiveForce;
    }
    

    public Vector3 CalculateUAVRepulsiveForce()
{
    Vector3 repulsiveForce = Vector3.zero;
    //if (other == null || other.IsOutOfMission) continue;   // use the loop's variable name
    if (UAV == null || UAVSet == null) return repulsiveForce;

    Rigidbody myRb = UAV.GetComponent<Rigidbody>();
    Vector3 myVelocity = myRb != null ? myRb.linearVelocity : Vector3.zero;
    
    foreach (var otherUAV in UAVSet)
    {
        if (otherUAV == null || otherUAV.UAV == null || otherUAV == this)
            continue;

        Vector3 toOther = otherUAV.UAV.position - UAV.position;
        float distance = toOther.magnitude;

        if (distance < SafeDistance * 2f && distance > 0.1f)
        {
            // ═══════════════════════════════════════════════════════════════
            // BASE: Push directly away
            // ═══════════════════════════════════════════════════════════════
            Vector3 pushAway = -toOther.normalized;
            
            // ═══════════════════════════════════════════════════════════════
            // FIX 1: Asymmetric dodge direction (prevents mirroring)
            // ═══════════════════════════════════════════════════════════════
            Vector3 dodgeBias = Vector3.zero;
            
            // Use instance ID for consistent side selection
            // Lower ID goes RIGHT, higher ID goes LEFT
            Vector3 right = Vector3.Cross(Vector3.up, toOther).normalized;
            if (right.sqrMagnitude > 0.01f)
            {
                float sideBias = (GetInstanceID() < otherUAV.GetInstanceID()) ? 1f : -1f;
                dodgeBias = right * sideBias * 0.5f;
            }
            
            // ═══════════════════════════════════════════════════════════════
            // FIX 2: Vertical separation for deadlock breaking
            // ═══════════════════════════════════════════════════════════════
            float verticalBias = (GetInstanceID() < otherUAV.GetInstanceID()) ? 0.3f : -0.3f;
            dodgeBias += Vector3.up * verticalBias;
            
            // ═══════════════════════════════════════════════════════════════
            // FIX 3: Extra urgency if on collision course
            // ═══════════════════════════════════════════════════════════════
            float urgencyMultiplier = 1f;
            Rigidbody otherRb = otherUAV.UAV.GetComponent<Rigidbody>();
            if (myRb != null && otherRb != null)
            {
                Vector3 relativeVelocity = myVelocity - otherRb.linearVelocity;
                float closingSpeed = Vector3.Dot(relativeVelocity, toOther.normalized);
                
                if (closingSpeed > 0.5f)  // Approaching each other
                {
                    urgencyMultiplier = 1f + closingSpeed * 0.5f;  // Up to 2x force
                }
            }
            
            // ═══════════════════════════════════════════════════════════════
            // COMBINE: Push away + Dodge bias
            // ═══════════════════════════════════════════════════════════════
            Vector3 combinedPush = (pushAway + dodgeBias).normalized;
            
            // Force magnitude: quadratic falloff
            float normalizedDist = 1f - (distance / (SafeDistance * 2f));
            float forceMagnitude = repulsiveGain * normalizedDist * normalizedDist * urgencyMultiplier;
            
            // Extra strong when very close
            if (distance < SafeDistance * 0.5f)
            {
                forceMagnitude *= 3f;  // Emergency push
            }
            
            repulsiveForce += combinedPush * forceMagnitude;
        }
    }
    
    return repulsiveForce;
}

    public bool IsSafeFromOtherUAVs()
    {
        foreach (var otherUAV in UAVSet)
        {
            
            if (otherUAV == null || otherUAV.UAV == null || otherUAV == this || otherUAV.IsOutOfMission)
                continue;
            
            float distance = Vector3.Distance(UAV.position, otherUAV.UAV.position);
            if (distance < SafeDistance)
            {
                return false;  // Too close to another UAV
            }
            
        }
        return true;  // Safe distance maintained
    }
 
    public Vector3 GetCurrentTargetBearing()
    {
        // ✅ CRITICAL FIX: Check both target and UAV before proceeding
        if (currentTarget == null || UAV == null)
        {
            return Vector3.zero; // Return zero vector to signal invalid bearing (better than forward)
        }
        
        // Verify target position is valid (not NaN or Infinity)
        if (!IsValidPosition(currentTarget.position))
        {
            Debug.LogWarning($"[{name}] Target has invalid position: {currentTarget.position}");
            return Vector3.forward;
        }

        // Use cache for performance
        return bearingCache.GetCachedRelativeBearing3D(UAV, currentTarget.position);
    }
    
    /// <summary>
    /// Check if a position vector is valid (not NaN or Infinity)
    /// </summary>
    private bool IsValidPosition(Vector3 position)
    {
        return !float.IsNaN(position.x) && !float.IsNaN(position.y) && !float.IsNaN(position.z) &&
               !float.IsInfinity(position.x) && !float.IsInfinity(position.y) && !float.IsInfinity(position.z);
    }

    

    public void AddAerialBearingObservations(VectorSensor sensor)  //Adds observations about the UAV's relationship to its target to the sensor
    {
        if (currentTarget == null || UAV == null || !useBearingBasedObservations)
        {
            // Add zeros for consistent observation count
            for (int i = 0; i < 8; i++) sensor.AddObservation(0f);
            return; // Total: 8 observations
        }
        if (currentTarget == null || UAV == null)
        {
            // Add zeros for consistent observation count
            sensor.AddObservation(Vector3.zero);    // Target bearing (3)
            sensor.AddObservation(0f);              // Azimuth (1)
            sensor.AddObservation(0f);              // Elevation (1) 
            sensor.AddObservation(0f);              // Distance (1)
            sensor.AddObservation(0f);              // Cross-track error (1)
            sensor.AddObservation(0f);              // Required turn rate (1)
            return; // Total: 8 observations
        }

        // 1. 3D relative bearing(cached)
        
        Vector3 relativeBearing = GetCurrentTargetBearing();
        sensor.AddObservation(relativeBearing); // 3 observations

        // 2. Spherical coordinates (normalized)
        var (azimuth, elevation, distance) = AerialBearingCalculations.CalculateSphericalBearing(
            UAV, currentTarget.position);//EnvironmentRadius
        sensor.AddObservation(azimuth / 180f);    // Normalized azimuth [-1,1] (1)
        sensor.AddObservation(elevation / 90f);   // Normalized elevation [-1,1] (1)
        sensor.AddObservation(Mathf.Clamp01(distance / EnvironmentRadius)); // Normalized distance [0,1] (1)

        // 3. Cross-track error (navigation accuracy)   ---Measures how far off the current flight path is from ideal intercept course
        Vector3 velocity = UAV.GetComponent<Rigidbody>()?.linearVelocity ?? Vector3.zero;//.linearVelocity


        float crossTrackError = AerialBearingCalculations.CalculateCrossTrackError(UAV, currentTarget.position, velocity); //Uses current velocity to predict future position
        sensor.AddObservation(Mathf.Clamp(crossTrackError / EnvironmentRadius, -1f, 1f)); // 1 observation
        

        // 4. Turn rate required to face target(normalized)
        Vector3 requiredAngularVel = AerialBearingCalculations.CalculateAngularVelocityToTarget(UAV, currentTarget.position, maxTurnRate);
        sensor.AddObservation(Mathf.Clamp01(requiredAngularVel.magnitude / maxAngularVelocity)); // 1 observation

        // Total: 8 observations
    }
    
    
  
    public void SetCurrentTarget(Transform newTarget)
    {
        if (newTarget == currentTarget) return;

        var old = currentTarget;
        currentTarget = newTarget;

        UpdateGPSTargetData();
        ResetProgressTracking();   // <-- call the (possibly overridden) reset
        InvalidateDistanceCache();

        // Debug.Log($"{name}: target changed {old?.name} -> {newTarget?.name}");

        OnTargetSwitched(old, newTarget);
    }
    protected virtual void ResetProgressTracking()
    {
        
        if (CurrentTarget != null && UAV != null)
            previousDistance = Vector3.Distance(UAV.position, CurrentTarget.position);
        else
            previousDistance = EnvironmentRadius;  // safe default baseline
    }

    // (optional but clean) single place to handle target switch side effects in base
    protected virtual void OnTargetSwitched(Transform oldTarget, Transform newTarget)
    {
        UpdateGPSTargetData();
        ResetProgressTracking();   // <-- call the (possibly overridden) reset
        InvalidateDistanceCache();
    }
    // BASE: virtual stub; learner overrides
    protected virtual void InvalidateDistanceCache()
    {
        // no-op in base; derived classes can clear their caches here
    }

    private void HandleManagerTargetChanged(PIEAS_UAV who, Transform oldT, Transform newT)
    {
        if (who == this) SetCurrentTarget(newT);
    }
    /*public  Vector3 HandleMovement(ActionSegment<float> continuousActions) // ml->bearing fallback
    {
        if (UAV == null) return Vector3.zero;

        // Get ML agent's desired direction
        Vector3 mlDirection = new Vector3(
            continuousActions[0],
            continuousActions[1],
            continuousActions[2]
        );

        Vector3 finalDirection;

        // Choose navigation method based on current mode
        switch (currentNavMode)
        {
            case NavigationMode.GPS:
                finalDirection = GetGPSBasedDirection(mlDirection);
                break;

            case NavigationMode.Hybrid:
                finalDirection = GetHybridDirection(mlDirection);
                break;

            default: // Unity
                finalDirection = GetUnityBasedDirection(mlDirection);
                break;
        }

        // Apply obstacle avoidance if needed
        RaycastHit hitInfo;
        if (IsObstacleDetectedEnhanced(finalDirection, out hitInfo))
        {
            finalDirection = CalculateAdvancedAvoidanceDirection(finalDirection, hitInfo);
        }

        // Apply movement with consistent velocity calculation
        ApplyMovementWithBearing(finalDirection);
        return finalDirection;
    }*/
    public void HandleMovement(ActionSegment<float> continuousActions) // ml->bearing fallback
    {
        if (UAV == null) return ;

        // Get ML agent's desired direction
        Vector3 mlDirection = new Vector3(
            continuousActions[0],
            continuousActions[1],
            continuousActions[2]
        );
        // metrics v2: share of steps with a weak policy action (no fallback in Option B)
        if (SwarmManager.Instance != null)
            SwarmManager.Instance.ReportDirectionSource(mlDirection.sqrMagnitude <= 0.1f);

        Vector3 finalDirection;

        // Choose navigation method based on current mode
        switch (currentNavMode)
        {
            case NavigationMode.GPS:
                finalDirection = GetGPSBasedDirection(mlDirection);
                break;

            case NavigationMode.Hybrid:
                finalDirection = GetHybridDirection(mlDirection);
                break;

            default: // Unity
                finalDirection = GetUnityBasedDirection(mlDirection);
                break;
        }

        // Apply obstacle avoidance if needed
        RaycastHit hitInfo;
        if (IsObstacleDetectedEnhanced(finalDirection, out hitInfo))
        {
            Vector3 avoidanceDirection = CalculateAdvancedAvoidanceDirection(finalDirection, hitInfo);
            float obstacleDistance = hitInfo.distance;
            float blendWeight;

            // ✅ FIX: Stronger avoidance when very close
            if (obstacleDistance < 1.5f)
            {
                blendWeight = 0.95f;  // EMERGENCY - almost full override
            }
            else if (obstacleDistance < 3f)
            {
                blendWeight = 0.8f;   // Strong avoidance
            }
            else
            {
                blendWeight = Mathf.Clamp01(1f - (obstacleDistance / ObstacleDetectionRange)) * 0.7f;
                blendWeight = Mathf.Clamp(blendWeight, 0.3f, 0.7f);
            }

            finalDirection = Vector3.Slerp(finalDirection, avoidanceDirection, blendWeight).normalized;
            
            if (DebugMode && obstacleDistance < 2f)
            {
                Debug.Log($"<color=yellow>[{name}] CLOSE OBSTACLE: {obstacleDistance:F2}m, blend={blendWeight:F2}</color>");
            }
        }

        // Apply swarm separation (perpendicular push) - only if this is a learner
        var learner = this as PIEAS_UAV_LEARNER;
        if (learner != null)
        {
            Vector3 swarmAvoidance = learner.CalculatePerpendicularAvoidance();
            if (swarmAvoidance.sqrMagnitude > 0.01f)
            {
                // ✅ FIX: Reduced from 30% to 20% to minimize direction conflicts
                finalDirection = (finalDirection + swarmAvoidance * 0.2f).normalized; // Blend 20%
                
                if (DebugMode && StepCount % 100 == 0)
                {
                    Debug.Log($"[{name}] SWARM SEPARATION: Applied perpendicular push (mag: {swarmAvoidance.magnitude:F2})");
                }
            }
        }

        // ✅ FIX: Removed target bias Slerp to prevent vector cancellation
        // Target direction is already in observations - PPO can learn to use it
        // This 35% bias was conflicting with ML direction, causing passive hovering
        
         //DISABLED: Target bias causes vector cancellation
        /*if (currentTarget != null && UAV != null)
        {
            // Direction to target in WORLD space
            Vector3 worldToTarget = (currentTarget.position - UAV.position).normalized;

            // Convert to LOCAL (bearing frame) so it mixes correctly with mlDirection
            Vector3 localToTarget = UAV.InverseTransformDirection(worldToTarget);

            // Blend: keep agent's learned direction, but bias ~35% toward target
            const float TARGET_BIAS = 0.25f; // try 0.25–0.5, 0.35
            finalDirection = Vector3.Slerp(finalDirection.normalized, localToTarget, TARGET_BIAS);

            // Keep unit length
            finalDirection = finalDirection.normalized;
        }*/
        

        // Apply movement with consistent velocity calculation
        ApplyMovementWithBearing(finalDirection);
        
    }

    protected virtual void ApplyMovementWithBearing(Vector3 localDirection)
    {
        if (UAV == null || localDirection.sqrMagnitude < 0.001f) return;

        // Convert bearing to world velocity using our utility method
        // ✅ FIX: Use velocidadMax (Inspector value) instead of _speed (hardcoded constant)
        //Vector3 worldVelocity = AerialBearingCalculations.BearingToVelocity(UAV, localDirection, velocidadMax);
        
        // was: BearingToVelocity(UAV, localDirection, velocidadMax)   // always 18
        // ✅ FIX: Use approach speed for more realistic movement
        float govSpeed = GetApproachSpeed(velocidadMax);   // 18 far, reduced near target
        Vector3 worldVelocity = AerialBearingCalculations.BearingToVelocity(UAV, localDirection, govSpeed);
        worldVelocity = LimitClosingSpeed(worldVelocity);   // ← ADD
        if (UAV.GetComponent<Rigidbody>() != null)
        {
            Rigidbody rb = UAV.GetComponent<Rigidbody>();

            if (smoothTurning)
            {
                //rb.velocity = Vector3.Lerp(rb.linearVelocity, worldVelocity, Time.deltaTime * 5f);
                rb.linearVelocity = Vector3.Lerp(rb.linearVelocity, worldVelocity, Time.fixedDeltaTime * 15f);
                rb.linearVelocity = LimitClosingSpeed(rb.linearVelocity);  // enforce hard cap post-Lerp (prevents overshoot rams)
                // Use our improved angular velocity calculation for smooth turning
                if (currentTarget != null)
                {
                    Vector3 angularVel = AerialBearingCalculations.CalculateAngularVelocityToTarget(
                        UAV, currentTarget.position, maxTurnRate);
                    rb.angularVelocity = Vector3.Lerp(rb.angularVelocity, angularVel, Time.fixedDeltaTime * 10f);//3f
                }
            }
            else
            {
                //rb.velocity = worldVelocity;
                rb.linearVelocity = worldVelocity;
            }
        }
        else
        {
            // Kinematic movement
            UAV.Translate(worldVelocity * Time.fixedDeltaTime, Space.World);

            // Smooth rotation using quaternion
            if (worldVelocity.sqrMagnitude > 0.001f)
            {
                Quaternion targetRotation = Quaternion.LookRotation(worldVelocity.normalized, Vector3.up);
                UAV.rotation = Quaternion.Slerp(UAV.rotation, targetRotation, Time.fixedDeltaTime * RotationSpeed);
            }
        }
    }
    private Vector3 GetGPSBasedDirection(Vector3 mlDirection)
    {
        // ✅ DISABLED: GPS blending causes vector cancellation with ML direction
        // GPS was blending at 70% weight, conflicting with PPO's learned actions
        // Now returns pure ML direction for full PPO control
        
        return mlDirection.normalized;
        
        /* DISABLED: GPS blending (70% weight) conflicts with PPO
        if (!isGPSValid || currentTarget == null || !targetGPS.isValid)
            return mlDirection.normalized;

        // Use GPS bearing for navigation
        Vector3 gpsBearing = AerialBearingCalculations.GPSBearingToUnityBearing(UAV, currentGPSBearing);

        // Blend ML direction with GPS bearing
        if (mlDirection.sqrMagnitude > 0.1f)
        {
            // Blend GPS bearing with ML direction, favoring GPS for long-range navigation
            float gpsWeight = Mathf.Clamp01((float)gpsDistanceToTarget / gpsToUnitySwitch);
            return Vector3.Lerp(mlDirection.normalized, gpsBearing, gpsWeight * 0.7f).normalized;
        }

        return gpsBearing;
        */
    }

    private Vector3 GetHybridDirection(Vector3 mlDirection)
    {
        if (gpsDistanceToTarget > gpsToUnitySwitch)
        {
            return GetGPSBasedDirection(mlDirection);
        }
        else
        {
            return GetUnityBasedDirection(mlDirection);
        }
    }

    /*private Vector3 GetUnityBasedDirection(Vector3 mlDirection)
    {
        // metrics v2: share of directions taken over by the weak-action fallback
        if (SwarmManager.Instance != null)
            SwarmManager.Instance.ReportDirectionSource(mlDirection.sqrMagnitude <= 0.1f);
        
        // ✅ FIX: Only use ML direction if it's actually significant
        if (mlDirection.sqrMagnitude > 0.1f)
            return mlDirection.normalized;

        // ✅ CRITICAL FIX: Ensure target exists before following it
        if (currentTarget != null && UAV != null)
        {
            Vector3 bearing = GetCurrentTargetBearing();
            // If bearing is valid (not the fallback), use it
            if (bearing.sqrMagnitude > 0.01f)
            {
                return bearing.normalized;
            }
        }
        else if (currentTarget == null && DebugMode && StepCount % 100 == 0)
        {
            Debug.LogWarning($"[{name}] No target available for navigation (currentTarget={currentTarget})");
        }

        // Fallback: maintain forward direction
        return UAV != null ? UAV.forward : Vector3.forward;
    }*/
    private Vector3 GetUnityBasedDirection(Vector3 mlDirection)
    {
        // Option B: pure policy direction at any distance (weak-action fallback removed)
        return mlDirection.normalized;
    }


    private Vector3 GetBearingToSwarmCenter()
    {
        if (sm == null || UAV == null || sm.allUAVs == null)
            return Vector3.zero;

        Vector3 centerOfMass = Vector3.zero;
        int validAgentCount = 0;

        foreach (var agent in sm.allUAVs)
        {
            if (agent != null && agent != this && agent.UAV != null)
            {
                float distance = Vector3.Distance(UAV.position, agent.UAV.position);
                if (distance <= CommunicationRadius && distance > 0.001f) // Avoid self and very close agents
                {
                    centerOfMass += agent.UAV.position;
                    validAgentCount++;
                }
            }
        }

        if (validAgentCount == 0) return Vector3.zero;

        centerOfMass /= validAgentCount;

        // Use our consistent bearing calculation
        return AerialBearingCalculations.CalculateRelativeBearing3D(UAV, centerOfMass);
    }

    public void ReceiveIMUData(Vector3 eulerAngles, Vector3 linearAcceleration, Vector3 angularVelocity)
    {
         // Store the IMU data for use in your UAV control logic
         // You can use this data for:
         // - Attitude control
         // - Navigation
         // - State estimation
         // - Machine learning observations

         // Example usage:
         //Debug.Log($"Received IMU - Euler: {eulerAngles}, Acceleration: {linearAcceleration}");

         // Store for later use
         this.currentEulerAngles = eulerAngles;
         this.currentAcceleration = linearAcceleration;
         this.currentAngularVelocity = angularVelocity;
         lastIMUUpdate = Time.time;

         if (DebugMode && Time.time % 2.0f < Time.fixedDeltaTime)
         {
            //Debug.Log($"{name} - IMU Updated - Euler: {eulerAngles:F2}, Accel: {linearAcceleration:F2}, AngVel: {angularVelocity:F2}");
         }
    }
    #region GPS Event Handlers (ADD THESE NEW METHODS)

    public void ReceiveGPSData(GPSData gpsData)
    {
        currentGPS = gpsData;
        isGPSValid = gpsData.isValid;
        lastGPSUpdate = Time.time;
  
        if (isGPSValid && currentTarget != null)
        {
            UpdateGPSTargetData(); // Update target-specific GPS data
        }

        if (DebugMode && Time.time % 2.0f < Time.fixedDeltaTime)
        {
            //Debug.Log($"{name} GPS Updated - Lat: {gpsData.latitude:F6}, Lon: {gpsData.longitude:F6}, Alt: {gpsData.altitude:F1}m, Mode: {currentNavMode}");
        }

    }

    private void OnGPSSignalLost()
    {
        isGPSValid = false;
        currentNavMode = NavigationMode.Unity;
        Debug.LogWarning($"{name}: GPS signal lost, switching to Unity navigation");
    }

    private void OnGPSSignalAcquired()
    {
        isGPSValid = true;
        if (useGPSNavigation)
        {
            currentNavMode = hybridNavigation ? NavigationMode.Hybrid : NavigationMode.GPS;
            Debug.Log($"{name}: GPS signal acquired, switching to {currentNavMode} navigation");
        }
    }

    /*private void UpdateGPSNavigation()
    {
        if (!isGPSValid || currentTarget == null) return;

        // Get GPS coordinates for current target
        if (gpsSensor != null)
        {
            targetGPS = gpsSensor.GetGPSForWorldPosition(currentTarget.position);
            currentGPSBearing = AerialBearingCalculations.CalculateGPSBearing(currentGPS, targetGPS);
            gpsDistanceToTarget = AerialBearingCalculations.CalculateGPSDistance(currentGPS, targetGPS);

            // Determine navigation mode based on distance
            if (hybridNavigation)
            {
                currentNavMode = gpsDistanceToTarget > gpsToUnitySwitch ? NavigationMode.GPS : NavigationMode.Unity;
            }
        }
    }*/
    #endregion

    #region GPS Utilities (ADD THESE HELPER METHODS)

    /// <summary>
    /// Get current GPS coordinates
    /// </summary>
    public GPSData GetCurrentGPS()
    {
        return currentGPS;
    }

    /// <summary>
    /// Get GPS coordinates for any world position
    /// </summary>
    public GPSData GetGPSForPosition(Vector3 worldPosition)
    {
        if (gpsSensor != null)
        {
            return gpsSensor.GetGPSForWorldPosition(worldPosition);
        }
        return GPSData.Invalid;
    }

    /// <summary>
    /// Set GPS waypoint as target
    /// </summary>
    public void SetGPSTarget(double latitude, double longitude, float altitude)
    {
        if (gpsSensor != null)
        {
            targetGPS = new GPSData
            {
                latitude = latitude,
                longitude = longitude,
                altitude = altitude,
                isValid = true
            };

            // Convert to Unity position and update current target
            Vector3 unityPosition = GPSCoordinates.GPSToUnityPosition(latitude, longitude, altitude, gpsSensor.OriginGPS);

            // You might want to create a temporary target transform or update an existing one
            // This depends on how your target system works
        }
    }
    // <summary>
    /// Calculate GPS cross-track error for navigation accuracy
    /// </summary>
    public double GetCrossTrackError(GPSData waypointStart, GPSData waypointEnd)
    {
        if (!isGPSValid) return 0;

        return AerialBearingCalculations.CalculateCrossTrackError(currentGPS, waypointStart, waypointEnd);
    }

    #endregion
    private void DebugNavigationStatus()
    {
        if (DebugMode && StepCount % 500 == 0)
        {
            //Debug.Log($"=== {name} NAVIGATION DEBUG ===");
            //Debug.Log($"Current Target: {(currentTarget != null ? currentTarget.name : "None")}");
            //Debug.Log($"GPS Valid: {isGPSValid}");
            //Debug.Log($"Target GPS Valid: {targetGPS.isValid}");
            //Debug.Log($"Navigation Mode: {currentNavMode}");
            //Debug.Log($"GPS Distance to Target: {gpsDistanceToTarget:F1}m");
            //Debug.Log($"Unity Distance to Target: {(currentTarget != null ? Vector3.Distance(UAV.position, currentTarget.position) : 0):F1}m");
            //Debug.Log($"GPS Bearing: {currentGPSBearing:F1}°");
            //Debug.Log($"Use GPS Navigation: {useGPSNavigation}");

            if (currentTarget != null)
            {
                GPSData targetGPSDebug = sm?.GetTargetGPSData(currentTarget) ?? GPSData.Invalid;
                //Debug.Log($"Target GPS from SwarmManager: Valid={targetGPSDebug.isValid}, Lat={targetGPSDebug.latitude:F6}, Lon={targetGPSDebug.longitude:F6}");
            }
        }
    }
    
    
    public void SetTargetFromPPO(Transform newTarget)
    {
        if (allowPPOTargetOverride && newTarget != null)
        {
            currentTarget = newTarget;
            hasReachedTarget = false; // Reset when target changes

            // Trigger any existing target change logic
            //OnTargetChanged?.Invoke(newTarget);
            sm?.OnTargetChanged?.Invoke(this, currentTarget, newTarget);
        }
    }

    public virtual void SetSwarmManagerReference(SwarmManager manager)
    {
        sm = manager;

        if (sm != null)
        {
            Debug.Log($"{name}: SwarmManager reference set successfully");

            // Subscribe to manager events if needed
            if (sm.OnTargetChanged != null)
            {
                sm.OnTargetChanged += HandleManagerTargetChanged;
            }
        }
        else
        {
            Debug.LogWarning($"{name}: SwarmManager reference is null");
        }
    }

    public bool IsAtTarget(Transform target, float radiusWorld)
    {
        if (UAV == null || target == null) return false;
        return Vector3.Distance(UAV.position, target.position) < radiusWorld;
    }

    // Returns the allowed ABSOLUTE drone speed for the current distance to target.
    // baseSpeed is normally velocidadMax (18). Far from target -> baseSpeed;
    // near target -> ~12 (target pace) so the drone shadows instead of ramming.
    protected float GetApproachSpeed(float baseSpeed)
    {
        if (currentTarget == null) return baseSpeed;

        float distance = Vector3.Distance(UAV.position, currentTarget.position);

        const float targetPaceSpeed = 12f;   // near-target floor = target speed (keep pace, don't ram)
        const float midSpeed        = 13f;   // strong-braking band, slight edge over target
        const float easeSpeed       = 15f;   // partial-reduction band

        if (distance > 30f) return baseSpeed;                                                         // >30m: full cruise 18
        if (distance > 20f) return Mathf.Lerp(easeSpeed, baseSpeed, Mathf.InverseLerp(20f, 30f, distance)); // 30->20: 18->15
        if (distance > 12f) return Mathf.Lerp(midSpeed,  easeSpeed, Mathf.InverseLerp(12f, 20f, distance)); // 20->12: 15->13
        if (distance > 8f)  return Mathf.Lerp(targetPaceSpeed, midSpeed, Mathf.InverseLerp(8f, 12f, distance)); // 12->8: 13->12
        return targetPaceSpeed;                                                                        // <8m: match 12
    }
        // Removes only the excess approach component (relative to the target's motion),
    // so the drone can still move sideways and shadow the target, but cannot hit it at ram speed.
    protected Vector3 LimitClosingSpeed(Vector3 desiredVel)
    {
        if (!limitClosingSpeed || currentTarget == null) return desiredVel;

        Vector3 toTarget = currentTarget.position - UAV.position;
        float dist = toTarget.magnitude;
        // Sweet-spot SafeBrake (overrides legacy Inspector 10m/6m/s values):
        // Full pursuit speed until 8 m, then caps closing speed from 7.0 m/s down to 2.5 m/s at contact
        // (~3.3 m/s at 1.5 m impact radius — well below the 8.0 m/s fatal-ram threshold).
        float effRadius = 8f;
        float effMaxClosing = 7.0f;
        if (dist > effRadius || dist < 0.01f) return desiredVel;

        Vector3 dir = toTarget / dist;
        Vector3 targetVel = Vector3.zero;
        var ts = currentTarget.GetComponent<MovingTargetWithSensors>();
        if (ts != null) targetVel = ts.GetTargetVelocity();

        // Allowed closing speed shrinks from 7.0 m/s at 8 m to 2.5 m/s at contact
        float allowed = Mathf.Lerp(2.5f, effMaxClosing, dist / effRadius);
        float closing = Vector3.Dot(desiredVel - targetVel, dir);
        if (closing > allowed) desiredVel -= (closing - allowed) * dir;   // also backs off if the target charges

        return Vector3.ClampMagnitude(desiredVel, velocidadMax);
    }
    /*void OnDrawGizmosSelected()
    {
        Gizmos.color = Color.yellow;
        Gizmos.DrawWireSphere(Vector3.zero, PIEAS_UAV.EnvironmentRadius);
    }*/


}
