using UnityEngine;
using System;
using UnityEngine.Events;
using System.Linq;

/// <summary>
/// GPS Data Structure - Core GPS information
/// </summary>
[Serializable]
public struct GPSData
{
    public double latitude;        // Degrees (-90 to +90)
    public double longitude;       // Degrees (-180 to +180)
    public float altitude;         // Meters above sea level
    public float horizontalAccuracy; // GPS accuracy in meters
    public float verticalAccuracy;   // Altitude accuracy in meters
    public float speed;            // Ground speed in m/s
    public float course;           // Heading in degrees (0-360)
    public DateTime timestamp;     // When this GPS reading was taken
    public bool isValid;           // Is this GPS data reliable?

    public static GPSData Invalid => new GPSData { isValid = false };
}

/// <summary>
/// GPS Coordinate System Utilities
/// </summary>
public static class GPSCoordinates
{
    // Earth radius constants
    public const double EARTH_RADIUS_METERS = 6378137.0; // WGS84 equatorial radius
    public const double EARTH_RADIUS_KM = 6378.137;

    // Degree to meter conversion (approximate)
    public const double METERS_PER_DEGREE_LAT = 111319.9; // Constant

    /// <summary>
    /// Calculate distance between two GPS coordinates using Haversine formula
    /// </summary>
    public static double DistanceBetweenCoordinates(double lat1, double lon1, double lat2, double lon2)
    {
        double dLat = ToRadians(lat2 - lat1);
        double dLon = ToRadians(lon2 - lon1);

        double a = Math.Sin(dLat / 2) * Math.Sin(dLat / 2) +
                   Math.Cos(ToRadians(lat1)) * Math.Cos(ToRadians(lat2)) *
                   Math.Sin(dLon / 2) * Math.Sin(dLon / 2);

        double c = 2 * Math.Atan2(Math.Sqrt(a), Math.Sqrt(1 - a));

        return EARTH_RADIUS_METERS * c; // Distance in meters
    }

    /// <summary>
    /// Calculate bearing from one GPS coordinate to another (0-360 degrees)
    /// </summary>
    public static double BearingBetweenCoordinates(double lat1, double lon1, double lat2, double lon2)
    {
        double dLon = ToRadians(lon2 - lon1);
        double lat1Rad = ToRadians(lat1);
        double lat2Rad = ToRadians(lat2);

        double y = Math.Sin(dLon) * Math.Cos(lat2Rad);
        double x = Math.Cos(lat1Rad) * Math.Sin(lat2Rad) -
                   Math.Sin(lat1Rad) * Math.Cos(lat2Rad) * Math.Cos(dLon);

        double bearingRad = Math.Atan2(y, x);
        double bearingDeg = ToDegrees(bearingRad);

        return (bearingDeg + 360) % 360; // Normalize to 0-360
    }

    /// <summary>
    /// Convert GPS coordinates to Unity world position relative to origin
    /// </summary>
    public static Vector3 GPSToUnityPosition(double lat, double lon, float alt, GPSData origin)
    {
        // Calculate offset in meters from origin
        double deltaLat = lat - origin.latitude;
        double deltaLon = lon - origin.longitude;

        // Convert to meters (simplified flat-earth approximation for local areas)
        double metersPerDegreeLon = METERS_PER_DEGREE_LAT * Math.Cos(ToRadians(origin.latitude));

        float x = (float)(deltaLon * metersPerDegreeLon);
        float z = (float)(deltaLat * METERS_PER_DEGREE_LAT);
        float y = alt - origin.altitude;

        return new Vector3(x, y, z);
    }

    /// <summary>
    /// Convert Unity world position to GPS coordinates
    /// </summary>
    public static GPSData UnityPositionToGPS(Vector3 unityPos, GPSData origin)
    {
        double metersPerDegreeLon = METERS_PER_DEGREE_LAT * Math.Cos(ToRadians(origin.latitude));

        double deltaLat = unityPos.z / METERS_PER_DEGREE_LAT;
        double deltaLon = unityPos.x / metersPerDegreeLon;

        return new GPSData
        {
            latitude = origin.latitude + deltaLat,
            longitude = origin.longitude + deltaLon,
            altitude = origin.altitude + unityPos.y,
            isValid = true,
            timestamp = DateTime.Now
        };
    }

    private static double ToRadians(double degrees) => degrees * Math.PI / 180.0;
    private static double ToDegrees(double radians) => radians * 180.0 / Math.PI;
}

/// <summary>
/// Core GPS Sensor Component for Unity
/// </summary>
public class GPSSensor : MonoBehaviour
{
    [Header("GPS Configuration")]
    public bool enableGPS = true;
    public bool useRealGPS = false; // Toggle between real GPS and simulated
    public float updateFrequency = 1f; // GPS updates per second (1Hz is typical)

    [Header("GPS Accuracy Simulation")]
    public float horizontalAccuracyRange = 3f; // �3 meters typical for consumer GPS
    public float verticalAccuracyRange = 5f;   // �5 meters typical for altitude

    [Header("GPS Origin (World Reference Point)")]
    public double originLatitude = 33.6844; // Islamabad, Pakistan (example)
    public double originLongitude = 73.0479;
    public float originAltitude = 500f; // meters above sea level

    [Header("Simulated GPS Path (for testing)")]
    public bool useSimulatedPath = true;
    public Transform[] waypoints; // Unity waypoints for simulated GPS path
    public float simulatedSpeed = 10f; // m/s

    // Events
    [Header("Events")]
    public UnityEvent<GPSData> OnGPSDataUpdated = new UnityEvent<GPSData>();
    public UnityEvent OnGPSSignalLost = new UnityEvent();
    public UnityEvent OnGPSSignalAcquired = new UnityEvent();

    // Current GPS state
    private GPSData currentGPSData;
    private GPSData originGPSData;
    private bool isGPSActive = false;
    private float lastUpdateTime;

    // Simulated GPS variables
    private int currentWaypointIndex = 0;
    private Vector3 simulatedPosition;
    private Vector3 lastSimulatedPosition;

    // GPS noise simulation
    private Vector3 gpsNoise = Vector3.zero;
    //private float noiseUpdateTimer = 0f;

    public GPSData CurrentGPSData => currentGPSData;
    public GPSData OriginGPS => originGPSData;
    public bool IsGPSActive => isGPSActive;
    
    [Header("GPS Noise Model")]
    [Tooltip("Correlation time of the GPS error in seconds. Real receivers drift slowly, not jump every fix.")]
    public float noiseCorrelationTime = 5f;

    private float lastFixTime = -1f;

    public PIEAS_UAV PIEAS_UAV;

    void Start()
    {
        InitializeGPS();
    }

    void Update()
    {
        if (!enableGPS) return;

        // Update at specified frequency
        if (Time.time - lastUpdateTime >= (1f / updateFrequency))
        {
            UpdateGPSData();
            lastUpdateTime = Time.time;
        }
    }

    private void InitializeGPS()
    {
        // Set up origin GPS data
        originGPSData = new GPSData
        {
            latitude = originLatitude,
            longitude = originLongitude,
            altitude = originAltitude,
            isValid = true,
            timestamp = DateTime.Now
        };

        // Initialize simulated position
        simulatedPosition = transform.position;
        lastSimulatedPosition = simulatedPosition;


        // Start with a realistic error instead of zero
        gpsNoise = new Vector3(
            Gaussian() * horizontalAccuracyRange,
            Gaussian() * verticalAccuracyRange,
            Gaussian() * horizontalAccuracyRange);
        lastFixTime = -1f;

        if (useRealGPS)
        {
            StartRealGPS();
        }
        else
        {
            StartSimulatedGPS();
        }
    }

    private void StartRealGPS()
    {
        // Unity's location service initialization
        if (Input.location.isEnabledByUser)
        {
            Input.location.Start(horizontalAccuracyRange);
            isGPSActive = true;
            Debug.Log("GPS: Real GPS started");
        }
        else
        {
            Debug.LogWarning("GPS: Location services not enabled by user");
            FallbackToSimulatedGPS();
        }
    }

    private void StartSimulatedGPS()
    {
        isGPSActive = true;
        currentGPSData = GetSimulatedGPSData();
        //Debug.Log("GPS: Simulated GPS started");
    }

    private void FallbackToSimulatedGPS()
    {
        useRealGPS = false;
        StartSimulatedGPS();
        Debug.Log("GPS: Falling back to simulated GPS");
    }

    private void UpdateGPSData()
    {
        GPSData newGPSData;

        if (useRealGPS && Input.location.status == LocationServiceStatus.Running)
        {
            newGPSData = GetRealGPSData();
        }
        else
        {
            newGPSData = GetSimulatedGPSData();
        }

        if (newGPSData.isValid)
        {
            bool wasInactive = !currentGPSData.isValid;
            currentGPSData = newGPSData;

            // Fire events
            OnGPSDataUpdated.Invoke(currentGPSData);

            if (wasInactive)
            {
                OnGPSSignalAcquired.Invoke();
                Debug.Log("GPS: Signal acquired");
            }
        }
        else if (currentGPSData.isValid)
        {
            currentGPSData.isValid = false;
            OnGPSSignalLost.Invoke();
            Debug.Log("GPS: Signal lost");
        }
    }

    private GPSData GetRealGPSData()
    {
        LocationInfo location = Input.location.lastData;

        return new GPSData
        {
            latitude = location.latitude,
            longitude = location.longitude,
            altitude = location.altitude,
            horizontalAccuracy = location.horizontalAccuracy,
            verticalAccuracy = location.verticalAccuracy,
            timestamp = DateTime.Now,
            isValid = location.horizontalAccuracy < 20f // Consider valid if accuracy < 20m
        };
    }

    /*private GPSData GetSimulatedGPSData()
    {
        // Update simulated position
        UpdateSimulatedPosition();

        // Add GPS noise for realism
        UpdateGPSNoise();
        Vector3 noisyPosition = simulatedPosition + gpsNoise;

        // Convert Unity position to GPS coordinates
        GPSData gpsData = GPSCoordinates.UnityPositionToGPS(noisyPosition, originGPSData);

        // Add realistic GPS properties
        gpsData.horizontalAccuracy = horizontalAccuracyRange * UnityEngine.Random.Range(0.5f, 1.5f);
        gpsData.verticalAccuracy = verticalAccuracyRange * UnityEngine.Random.Range(0.5f, 2f);
        gpsData.speed = CalculateSpeed();
        gpsData.course = CalculateCourse();
        gpsData.timestamp = DateTime.Now;
        gpsData.isValid = true;

        return gpsData;
    }*/
    private GPSData GetSimulatedGPSData()
    {
        // Real time since the previous fix (≈ 1 / updateFrequency)
        float dt = (lastFixTime < 0f) ? (1f / updateFrequency) : Mathf.Max(Time.time - lastFixTime, 1e-3f);
        lastFixTime = Time.time;

        UpdateSimulatedPosition(dt);
        UpdateGPSNoise(dt);

        Vector3 noisyPosition = simulatedPosition + gpsNoise;
        GPSData gpsData = GPSCoordinates.UnityPositionToGPS(noisyPosition, originGPSData);

        // Reported accuracy = the configured 1-sigma error (what a receiver estimates)
        gpsData.horizontalAccuracy = horizontalAccuracyRange;
        gpsData.verticalAccuracy   = verticalAccuracyRange;

        // Ground speed over the real interval between fixes (horizontal only)
        Vector3 d = simulatedPosition - lastSimulatedPosition;
        gpsData.speed  = new Vector2(d.x, d.z).magnitude / dt;
        gpsData.course = CalculateCourse();
        gpsData.timestamp = DateTime.Now;
        gpsData.isValid = true;
        return gpsData;
    }
    private void UpdateSimulatedPosition(float dt)
    {
        lastSimulatedPosition = simulatedPosition;

        if (useSimulatedPath && waypoints != null && waypoints.Length > 0)
        {
            Transform targetWaypoint = waypoints[currentWaypointIndex % waypoints.Length];
            Vector3 direction = (targetWaypoint.position - simulatedPosition).normalized;
            simulatedPosition += direction * simulatedSpeed * dt;

            if (Vector3.Distance(simulatedPosition, targetWaypoint.position) < 2f)
                currentWaypointIndex++;
        }
        else
        {
            simulatedPosition = transform.position;   // follow the drone
        }
    }
    /*private void UpdateSimulatedPosition()
    {
        if (useSimulatedPath && waypoints != null && waypoints.Length > 0)
        {
            // Follow waypoint path
            Transform targetWaypoint = waypoints[currentWaypointIndex % waypoints.Length];
            Vector3 direction = (targetWaypoint.position - simulatedPosition).normalized;

            lastSimulatedPosition = simulatedPosition;
            simulatedPosition += direction * simulatedSpeed * Time.deltaTime;

            // Check if reached waypoint
            if (Vector3.Distance(simulatedPosition, targetWaypoint.position) < 2f)
            {
                currentWaypointIndex++;
            }
        }
        else
        {
            // Follow Unity transform
            lastSimulatedPosition = simulatedPosition;
            simulatedPosition = transform.position;
        }
    }*/


    // First-order Gauss–Markov error: drifts smoothly, stays around the configured sigma
    private void UpdateGPSNoise(float dt)
    {
        float a = Mathf.Exp(-dt / Mathf.Max(noiseCorrelationTime, 1e-3f));
        float b = Mathf.Sqrt(1f - a * a);
        gpsNoise = new Vector3(
            a * gpsNoise.x + b * Gaussian() * horizontalAccuracyRange,
            a * gpsNoise.y + b * Gaussian() * verticalAccuracyRange,
            a * gpsNoise.z + b * Gaussian() * horizontalAccuracyRange);
    }
    /*private void UpdateGPSNoise()
    {
        noiseUpdateTimer += Time.deltaTime;

        if (noiseUpdateTimer >= 1f) // Update noise every second
        {
            gpsNoise = new Vector3(
                UnityEngine.Random.Range(-horizontalAccuracyRange, horizontalAccuracyRange),
                UnityEngine.Random.Range(-verticalAccuracyRange, verticalAccuracyRange),
                UnityEngine.Random.Range(-horizontalAccuracyRange, horizontalAccuracyRange)
            );
            noiseUpdateTimer = 0f;
        }
    }*/

    /*private float CalculateSpeed()
    {
        float deltaTime = Time.deltaTime;
        if (deltaTime > 0)
        {
            return Vector3.Distance(simulatedPosition, lastSimulatedPosition) / deltaTime;
        }
        return 0f;
    }*/

    private float CalculateCourse()
    {
        Vector3 direction = simulatedPosition - lastSimulatedPosition;
        if (direction.magnitude > 0.1f)
        {
            return Mathf.Atan2(direction.x, direction.z) * Mathf.Rad2Deg;
        }
        //return currentGPSData.course; // Keep previous course
        return (Mathf.Atan2(direction.x, direction.z) * Mathf.Rad2Deg + 360f) % 360f;
    }

    /// <summary>
    /// Get current Unity world position based on GPS
    /// </summary>
    public Vector3 GetUnityWorldPosition()
    {
        if (!currentGPSData.isValid) return Vector3.zero;

        return GPSCoordinates.GPSToUnityPosition(
            currentGPSData.latitude,
            currentGPSData.longitude,
            currentGPSData.altitude,
            originGPSData
        );
    }

    /// <summary>
    /// Get GPS coordinates for any Unity world position
    /// </summary>
    public GPSData GetGPSForWorldPosition(Vector3 worldPosition)
    {
        return GPSCoordinates.UnityPositionToGPS(worldPosition, originGPSData);
    }

    /// <summary>
    /// Calculate GPS bearing to target coordinates
    /// </summary>
    public double GetGPSBearingToTarget(double targetLat, double targetLon)
    {
        if (!currentGPSData.isValid) return 0;

        return GPSCoordinates.BearingBetweenCoordinates(
            currentGPSData.latitude,
            currentGPSData.longitude,
            targetLat,
            targetLon
        );
    }

    /// <summary>
    /// Calculate distance to GPS target
    /// </summary>
    public double GetDistanceToGPSTarget(double targetLat, double targetLon)
    {
        if (!currentGPSData.isValid) return 0;

        return GPSCoordinates.DistanceBetweenCoordinates(
            currentGPSData.latitude,
            currentGPSData.longitude,
            targetLat,
            targetLon
        );
    }

    void OnDestroy()
    {
        if (useRealGPS && Input.location.status == LocationServiceStatus.Running)
        {
            Input.location.Stop();
        }
    }
    private static float Gaussian()
    {
        float u1 = Mathf.Max(UnityEngine.Random.value, 1e-6f);
        float u2 = UnityEngine.Random.value;
        return Mathf.Sqrt(-2f * Mathf.Log(u1)) * Mathf.Cos(2f * Mathf.PI * u2);
    }
    // Debug visualization
    /*void OnDrawGizmos()
    {
        if (!isGPSActive) return;

        Gizmos.color = Color.green;
        Gizmos.DrawWireSphere(transform.position, horizontalAccuracyRange);

        Gizmos.color = Color.blue;
        Gizmos.DrawWireSphere(simulatedPosition, 1f);

        if (waypoints != null)
        {
            Gizmos.color = Color.yellow;
            for (int i = 0; i < waypoints.Length; i++)
            {
                if (waypoints[i] != null)
                {
                    Gizmos.DrawSphere(waypoints[i].position, 0.5f);
                    if (i < waypoints.Length - 1 && waypoints[i + 1] != null)
                    {
                        Gizmos.DrawLine(waypoints[i].position, waypoints[i + 1].position);
                    }
                }
            }
        }
    }*/
}
