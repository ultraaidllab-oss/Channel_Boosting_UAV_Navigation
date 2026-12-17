using UnityEngine;
using System.Collections.Generic;

public class StaticTargetWithGPS : MonoBehaviour
{
    [Header("GPS Settings")]
    [SerializeField] private bool enableGPS = true;
    [SerializeField] private double fixedLatitude = 0;
    [SerializeField] private double fixedLongitude = 0;
    [SerializeField] private float fixedAltitude = 0;

    [Header("Position Constraints")]
    [SerializeField] private float minDistanceFromCenter = 20f;
    [SerializeField] private float minDistanceBetweenTargets = 30f;
    [SerializeField] private LayerMask obstacleMask;

    private GPSSensor gpsComponent;
    private static List<StaticTargetWithGPS> allTargets = new List<StaticTargetWithGPS>();

    void OnEnable()
    {
        allTargets.Add(this);
    }

    void OnDisable()
    {
        allTargets.Remove(this);
    }

    void Start()
    {
        //InitializeTarget();// DISABLED: SwarmManager.RandomizeTargetPositionsAgentAware
        InitializeGPS();
    }

    private void InitializeTarget()
    {
        Vector3 validPosition = GetValidRandomPosition();
        transform.position = validPosition;

        //Debug.Log($"Target {name} placed at {validPosition}");
    }

    private void InitializeGPS()
    {
        if (!enableGPS) return;

        // For static targets, we don't need a GPSSensor component
        // We'll calculate GPS coordinates based on Unity position and store them locally

        if (fixedLatitude != 0 && fixedLongitude != 0)
        {
            // Use manually set coordinates
            //Debug.Log($"Using fixed GPS coordinates: {fixedLatitude:F6}, {fixedLongitude:F6}, {fixedAltitude:F1}m");
        }
        else
        {
            // Auto-convert Unity position to GPS using the GPS coordinate system
            // We need to get the origin GPS data - you can set this or get it from a GPS manager
            GPSData originGPS = GetOriginGPS();
            GPSData gpsData = GPSCoordinates.UnityPositionToGPS(transform.position, originGPS);

            fixedLatitude = gpsData.latitude;
            fixedLongitude = gpsData.longitude;
            fixedAltitude = gpsData.altitude;
        }

        //Debug.Log($"Target {name} GPS: {fixedLatitude:F6}, {fixedLongitude:F6}, {fixedAltitude:F1}m");
    }

    // Get the GPS origin - this should match your GPS sensor's origin
    private GPSData GetOriginGPS()
    {
        // Try to find a GPSSensor in the scene to get consistent origin
        GPSSensor gpsSensor = FindObjectOfType<GPSSensor>();
        if (gpsSensor != null)
        {
            return gpsSensor.OriginGPS;
        }

        // Fallback to default origin (Islamabad, Pakistan - matching GPSSensor default)
        return new GPSData
        {
            latitude = 33.6844,
            longitude = 73.0479,
            altitude = 500f,
            isValid = true,
            timestamp = System.DateTime.Now
        };
    }

    private Vector3 GetValidRandomPosition()
    {
        int attempts = 0;
        const int maxAttempts = 100;

        while (attempts < maxAttempts)
        {
            // Generate uniform sphere distribution
            float r = PIEAS_UAV.EnvironmentRadius * Mathf.Sqrt(Random.value);
            float theta = Random.value * 2 * Mathf.PI;

            Vector3 position = new Vector3(
                r * Mathf.Cos(theta),
                0f, // Keep at ground level
                r * Mathf.Sin(theta)
            );

            // Ensure minimum distance from center
            if (position.magnitude < minDistanceFromCenter)
            {
                position = position.normalized * minDistanceFromCenter;
            }

            if (IsValidPosition(position))
            {
                return position;
            }

            attempts++;
        }

        Debug.LogWarning($"Failed to find valid position for {name}");
        return Vector3.forward * minDistanceFromCenter;
    }

    private bool IsValidPosition(Vector3 position)
    {
        // Check obstacles
        if (Physics.CheckSphere(position, PIEAS_UAV.TargetSize, obstacleMask))
        {
            return false;
        }

        // Check distance to other targets
        foreach (var other in allTargets)
        {
            if (other != this && other != null)
            {
                float distance = Vector3.Distance(position, other.transform.position);
                if (distance < minDistanceBetweenTargets)
                {
                    return false;
                }
            }
        }

        return true;
    }

    // Public method for UAVs to get GPS data
    public GPSData GetTargetGPSData()
    {
        if (!enableGPS) return GPSData.Invalid;

        // Recompute from CURRENT position each read — the target may have been
        // repositioned by SwarmManager since Start(), so the stored fixedLatitude/
        // fixedLongitude (computed once in InitializeGPS) would be stale.
        GPSData originGPS = GetOriginGPS();
        GPSData live = GPSCoordinates.UnityPositionToGPS(transform.position, originGPS);

        return new GPSData
        {
            latitude = live.latitude,
            longitude = live.longitude,
            altitude = live.altitude,
            isValid = true,
            horizontalAccuracy = 1f,
            verticalAccuracy = 1f,
            speed = 0f,
            course = 0f,
            timestamp = System.DateTime.Now
        };
    }
    
    /*public GPSData GetTargetGPSData()
    {
        if (!enableGPS) return GPSData.Invalid;

        return new GPSData
        {
            latitude = fixedLatitude,
            longitude = fixedLongitude,
            altitude = fixedAltitude,
            isValid = true,
            horizontalAccuracy = 1f, // Perfect accuracy for static targets
            verticalAccuracy = 1f,
            speed = 0f, // Static target has no speed
            course = 0f, // No movement direction
            timestamp = System.DateTime.Now
        };
    }*/

    // Helper method to get distance to this target from a GPS position
    public double GetDistanceFromGPS(double lat, double lon)
    {
        if (!enableGPS) return 0;

        return GPSCoordinates.DistanceBetweenCoordinates(
            lat, lon, fixedLatitude, fixedLongitude);
    }

    // Helper method to get bearing to this target from a GPS position
    public double GetBearingFromGPS(double lat, double lon)
    {
        if (!enableGPS) return 0;

        return GPSCoordinates.BearingBetweenCoordinates(
            lat, lon, fixedLatitude, fixedLongitude);
    }

    // Alternative approach: Create GPS data without relying on GPSSensor for static targets
    private void InitializeGPSAlternative()
    {
        if (!enableGPS) return;

        if (fixedLatitude != 0 && fixedLongitude != 0)
        {
            // Use manually set coordinates - no need to set them in GPSSensor
            Debug.Log($"Using fixed GPS coordinates: {fixedLatitude:F6}, {fixedLongitude:F6}, {fixedAltitude:F1}m");
        }
        else
        {
            // For static targets, you might want to calculate GPS coordinates
            // based on their world position using a conversion method
            ConvertWorldPositionToGPS(transform.position);
        }

        Debug.Log($"Target {name} GPS: {fixedLatitude:F6}, {fixedLongitude:F6}, {fixedAltitude:F1}m");
    }

    private void ConvertWorldPositionToGPS(Vector3 worldPosition)
    {
        // This is a simplified conversion - you may need to implement
        // proper coordinate transformation based on your world origin
        // and coordinate system

        // Example: If your world origin represents a specific GPS coordinate
        double originLatitude = 33.6844;  // Example: Islamabad latitude
        double originLongitude = 73.0479; // Example: Islamabad longitude

        // Convert meters to degrees (approximate)
        double latOffset = worldPosition.z / 111000.0; // ~111km per degree latitude
        double lonOffset = worldPosition.x / (111000.0 * Mathf.Cos((float)(originLatitude * Mathf.Deg2Rad)));

        fixedLatitude = originLatitude + latOffset;
        fixedLongitude = originLongitude + lonOffset;
        fixedAltitude = worldPosition.y;
    }
}