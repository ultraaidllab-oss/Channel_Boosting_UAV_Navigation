using UnityEngine;
using System.Linq;
using System.Collections.Generic;


public enum NavigationMode { Unity, GPS, Hybrid }

public static class AerialBearingCalculations
{
    private const float MIN_DISTANCE_THRESHOLD = 0.001f;
    private const float ANGLE_EPSILON = 0.999f;

   
    #region Original Unity-based Bearing Calculations (preserved)

    /// <summary>
    /// Calculate 3D relative bearing for aerial navigation (Unity coordinates)
    /// Returns bearing in UAV's local coordinate frame
    /// </summary>
    public static Vector3 CalculateRelativeBearing3D(Transform uav, Vector3 targetPosition)
    {
        if (uav == null)
        {
            Debug.LogWarning("UAV transform is null in bearing calculation");
            return Vector3.forward;
        }

        // Get direction vector from UAV to target
        Vector3 worldDelta = (targetPosition - uav.position);
        float sqrDist = worldDelta.sqrMagnitude;
        
        // ✅ IMPROVED: Handle very small distances more gracefully
        // When distance is near zero, return forward to avoid jitter, but this shouldn't prevent target following
        if (sqrDist < MIN_DISTANCE_THRESHOLD * MIN_DISTANCE_THRESHOLD)
        {
            // At target - don't prevent movement, just use current forward
            // The agent should still be able to hover or move based on ML decisions
            return uav.forward;  // better than hardcoded global forward
        }

        // Normalize world direction
        Vector3 worldDirection = worldDelta / Mathf.Sqrt(sqrDist);
        Vector3 localDirection = uav.InverseTransformDirection(worldDirection);

        // Safety re-normalize (floating-point robustness)
        float localMag = localDirection.magnitude;
        if (localMag > 0.001f)
        {
            localDirection = localDirection / localMag;
        }
        else
        {
            // Fallback if normalization fails
            localDirection = uav.forward;
        }

        return localDirection; // This IS the relative bearing in 3D space
    }

    /// <summary>
    /// Calculate spherical coordinates (azimuth, elevation, distance) from UAV to target--unity based
    /// Azimuth: -180 to +180 degrees (left/right)
    /// Elevation: -90 to +90 degrees (down/up)
    /// </summary>
    public static (float azimuth, float elevation, float distance) CalculateSphericalBearing(Transform uav, Vector3 targetPosition)
    {
        // Null safety
        if (uav == null)
        {
            Debug.LogWarning("UAV transform is null in spherical bearing calculation");
            return (0f, 0f, float.MaxValue);
        }

        Vector3 directionToTarget = targetPosition - uav.position;
        float distance = directionToTarget.magnitude;

        // Handle zero distance
        if (distance < MIN_DISTANCE_THRESHOLD)
        {
            return (0f, 0f, 0f);
        }

        // Convert to UAV's local coordinate system
        Vector3 localDirection = uav.InverseTransformDirection(directionToTarget.normalized);

        // Calculate azimuth (horizontal angle)
        float azimuth = Mathf.Atan2(localDirection.x, localDirection.z) * Mathf.Rad2Deg;
        float clampedY = Mathf.Clamp(localDirection.y, -1f, 1f);// Calculate elevation (vertical angle)
        float elevation = Mathf.Asin(clampedY) * Mathf.Rad2Deg;

        return (azimuth, elevation, distance);
    }

    public static Vector3 CalculateAngularVelocityToTarget(Transform uav, Vector3 targetPosition, float maxTurnRate)
    {
        if (uav == null)
        {
            Debug.LogWarning("UAV transform is null in angular velocity calculation");
            return Vector3.zero;
        }

        // Calculate the bearing to target
        Vector3 targetBearing = CalculateRelativeBearing3D(uav, targetPosition);

        // Calculate the angle between current forward and target direction
        float angle = Vector3.Angle(Vector3.forward, targetBearing);

        // Early exit if already facing target
        if (angle < 1f)
        {
            return Vector3.zero;
        }

        // Calculate axis of rotation (cross product gives perpendicular axis)
        Vector3 rotationAxis = Vector3.Cross(Vector3.forward, targetBearing.normalized);

        // Calculate angular velocity (proportional to angle, clamped to max turn rate)
        float angularSpeed = Mathf.Min(angle, maxTurnRate) * Mathf.Deg2Rad;

        return rotationAxis.normalized * angularSpeed;
    }


    #endregion

    #region GPS-Based Bearing Calculations (NEW)
    // <summary>
    /// Calculate GPS bearing from UAV to target GPS coordinates
    /// Returns true GPS bearing (0-360 degrees from North)
    /// </summary>
    public static double CalculateGPSBearing(GPSData uavGPS, GPSData targetGPS)
    {
        if (!uavGPS.isValid || !targetGPS.isValid)
        {
            Debug.LogWarning("Invalid GPS data in bearing calculation");
            return 0;
        }

        return GPSCoordinates.BearingBetweenCoordinates(
            uavGPS.latitude, uavGPS.longitude,
            targetGPS.latitude, targetGPS.longitude
        );
    }
    /// <summary>
    /// Calculate GPS bearing from UAV to target GPS coordinates (overload with lat/lon)
    /// </summary>
    public static double CalculateGPSBearing(GPSData uavGPS, double targetLat, double targetLon)
    {
        if (!uavGPS.isValid)
        {
            Debug.LogWarning("Invalid UAV GPS data in bearing calculation");
            return 0;
        }

        return GPSCoordinates.BearingBetweenCoordinates(
            uavGPS.latitude, uavGPS.longitude,
            targetLat, targetLon
        );
    }

    /// <summary>
    /// Calculate GPS distance between UAV and target
    /// </summary>
    public static double CalculateGPSDistance(GPSData uavGPS, GPSData targetGPS)
    {
        if (!uavGPS.isValid || !targetGPS.isValid)
            return 0;

        return GPSCoordinates.DistanceBetweenCoordinates(
            uavGPS.latitude, uavGPS.longitude,
            targetGPS.latitude, targetGPS.longitude
        );
    }

    /// <summary>
    /// Convert GPS bearing to Unity local bearing (relative to UAV's orientation)
    /// </summary>
    public static Vector3 GPSBearingToUnityBearing(Transform uav, double gpsBearing)
    {
        if (uav == null) return Vector3.forward;

        // GPS bearing is from North (0°), Unity forward is typically Z-axis
        // Convert GPS bearing to Unity world direction
        float bearingRad = (float)(gpsBearing * Mathf.Deg2Rad);

        // GPS: North = 0°, East = 90°
        // Unity: Z+ = North, X+ = East (typical setup)
        Vector3 worldDirection = new Vector3(
            Mathf.Sin(bearingRad),  // East component
            0f,                     // No vertical component from GPS bearing
            Mathf.Cos(bearingRad)   // North component
        );

        // Convert to UAV's local coordinate system
        return uav.InverseTransformDirection(worldDirection);
    }

    /// <summary>
    /// Calculate 3D GPS bearing including altitude difference
    /// </summary>
    public static (double horizontalBearing, float elevationAngle, double distance3D) CalculateGPS3DBearing(
        GPSData uavGPS, GPSData targetGPS)
    {
        if (!uavGPS.isValid || !targetGPS.isValid)
            return (0, 0, 0);

        // Horizontal bearing (standard GPS bearing)
        double horizontalBearing = CalculateGPSBearing(uavGPS, targetGPS);

        // Horizontal distance
        double horizontalDistance = CalculateGPSDistance(uavGPS, targetGPS);

        // Vertical distance (altitude difference)
        float verticalDistance = targetGPS.altitude - uavGPS.altitude;

        // Calculate elevation angle
        float elevationAngle = 0f;
        if (horizontalDistance > 0.001)
        {
            elevationAngle = Mathf.Atan2(verticalDistance, (float)horizontalDistance) * Mathf.Rad2Deg;
        }

        // 3D distance using Pythagoras
        double distance3D = System.Math.Sqrt(horizontalDistance * horizontalDistance + verticalDistance * verticalDistance);

        return (horizontalBearing, elevationAngle, distance3D);
    }

    /// <summary>
    /// Hybrid bearing calculation: GPS for long range, Unity for short range
    /// </summary>
    public static Vector3 CalculateHybridBearing(Transform uav, Vector3 unityTarget, GPSSensor gpsSensor, GPSData targetGPS, float switchoverDistance = 100f)
    {
        if (uav == null) return Vector3.forward;

        // Calculate Unity distance
        float unityDistance = Vector3.Distance(uav.position, unityTarget);

        // Use Unity bearing for short distances (more accurate for local navigation)
        if (unityDistance <= switchoverDistance)
        {
            return CalculateRelativeBearing3D(uav, unityTarget);
        }

        // Use GPS bearing for long distances (accounts for Earth curvature)
        if (gpsSensor != null && gpsSensor.IsGPSActive && targetGPS.isValid)
        {
            var (horizontalBearing, elevationAngle, distance3D) = CalculateGPS3DBearing(gpsSensor.CurrentGPSData, targetGPS);

            // Convert to Unity bearing
            Vector3 gpsBearing = GPSBearingToUnityBearing(uav, horizontalBearing);

            // Add elevation component
            gpsBearing.y = Mathf.Sin(elevationAngle * Mathf.Deg2Rad);
            gpsBearing = gpsBearing.normalized;

            return gpsBearing;
        }

        // Fallback to Unity bearing
        return CalculateRelativeBearing3D(uav, unityTarget);
    }

    #endregion
    #region Navigation Utilities with GPS

    /// <summary>
    /// Calculate cross-track error using GPS coordinates
    /// </summary>
    public static double CalculateCrossTrackError(GPSData currentGPS, GPSData startGPS, GPSData endGPS)
    {
        if (!currentGPS.isValid || !startGPS.isValid || !endGPS.isValid)
            return 0;

        // Calculate bearings
        double trackBearing = GPSCoordinates.BearingBetweenCoordinates(
            startGPS.latitude, startGPS.longitude,
            endGPS.latitude, endGPS.longitude);

        double bearingToWaypoint = GPSCoordinates.BearingBetweenCoordinates(
            startGPS.latitude, startGPS.longitude,
            currentGPS.latitude, currentGPS.longitude);

        double distanceToStart = GPSCoordinates.DistanceBetweenCoordinates(
            startGPS.latitude, startGPS.longitude,
            currentGPS.latitude, currentGPS.longitude);

        // Cross-track error calculation
        double bearingDiff = (bearingToWaypoint - trackBearing + 540) % 360 - 180;
        return distanceToStart * System.Math.Sin(bearingDiff * System.Math.PI / 180);
    }

    /// <summary>
    /// Calculate required course correction to GPS target
    /// </summary>
    public static float CalculateGPSCourseCorrection(GPSData currentGPS, double targetBearing, float currentHeading)
    {
        if (!currentGPS.isValid) return 0f;

        float bearingDiff = (float)((targetBearing - currentHeading + 540) % 360 - 180);
        return bearingDiff;
    }

    /// <summary>
    /// Get GPS waypoint from Unity transform (for mixed GPS/Unity navigation)
    /// </summary>
    public static GPSData GetGPSWaypointFromTransform(Transform waypoint, GPSSensor gpsSensor)
    {
        if (waypoint == null || gpsSensor == null) return GPSData.Invalid;

        return gpsSensor.GetGPSForWorldPosition(waypoint.position);
    }

    #endregion

    #region Formation Flying with GPS

    /// <summary>
    /// Calculate GPS-based formation position
    /// </summary>
    public static GPSData GetGPSFormationPosition(GPSData leaderGPS, int agentIndex, int totalAgents, double formationRadiusMeters)
    {
        if (!leaderGPS.isValid || totalAgents <= 0) return GPSData.Invalid;

        // Calculate formation bearing from leader
        double angle = (agentIndex / (double)totalAgents) * 360.0;
        double angleRad = angle * System.Math.PI / 180.0;

        // Calculate offset in meters
        double northOffset = System.Math.Cos(angleRad) * formationRadiusMeters;
        double eastOffset = System.Math.Sin(angleRad) * formationRadiusMeters;

        // Convert meter offsets to GPS coordinate offsets
        double latOffset = northOffset / GPSCoordinates.METERS_PER_DEGREE_LAT;
        double lonOffset = eastOffset / (GPSCoordinates.METERS_PER_DEGREE_LAT * System.Math.Cos(leaderGPS.latitude * System.Math.PI / 180.0));

        return new GPSData
        {
            latitude = leaderGPS.latitude + latOffset,
            longitude = leaderGPS.longitude + lonOffset,
            altitude = leaderGPS.altitude, // Same altitude as leader
            isValid = true,
            timestamp = System.DateTime.Now
        };
    }

    #endregion
    #region Compatibility Methods (preserves existing API)

    // These methods maintain compatibility with your existing code
    // while optionally using GPS when available

    /// <summary>
    /// Enhanced relative bearing calculation with optional GPS
    /// </summary>
    public static Vector3 CalculateRelativeBearing3DEnhanced(Transform uav, Vector3 targetPosition, GPSSensor gpsSensor = null, GPSData targetGPS = default)
    {
        if (gpsSensor != null && gpsSensor.IsGPSActive && targetGPS.isValid)
        {
            return CalculateHybridBearing(uav, targetPosition, gpsSensor, targetGPS);
        }

        return CalculateRelativeBearing3D(uav, targetPosition);
    }

    /// <summary>
    /// Enhanced spherical bearing with GPS option
    /// </summary>
    public static (float azimuth, float elevation, float distance) CalculateSphericalBearing(
        Transform uav, Vector3 targetPosition, GPSSensor gpsSensor = null, GPSData targetGPS = default)
    {
        if (gpsSensor != null && gpsSensor.IsGPSActive && targetGPS.isValid)
        {
            var (horizontalBearing, elevationAngle, distance3D) = CalculateGPS3DBearing(gpsSensor.CurrentGPSData, targetGPS);

            // Convert GPS bearing to local azimuth
            Vector3 localBearing = GPSBearingToUnityBearing(uav, horizontalBearing);
            float localAzimuth = Mathf.Atan2(localBearing.x, localBearing.z) * Mathf.Rad2Deg;

            return (localAzimuth, elevationAngle, (float)distance3D);
        }

        return CalculateSphericalBearing(uav, targetPosition);
    }

    
    /// <summary>
    /// Convert bearing to world velocity
    /// </summary>
    public static Vector3 BearingToVelocity(Transform uav, Vector3 localBearing, float speed)
    {
        if (uav == null) return Vector3.zero;

        Vector3 worldDirection = uav.TransformDirection(localBearing.normalized);
        return worldDirection * speed;
    }

    /// <summary>
    /// Calculate Unity-based cross-track error
    /// </summary>
    public static float CalculateCrossTrackError(Transform uav, Vector3 targetPosition, Vector3 velocity)
    {
        if (uav == null || velocity.sqrMagnitude < 0.01f) return 0f;

        Vector3 toTarget = (targetPosition - uav.position);
        Vector3 velocityDirection = velocity.normalized;

        return Vector3.Cross(velocityDirection, toTarget.normalized).magnitude * toTarget.magnitude;
    }
    #endregion

    /// <summary>
    /// Get bearing quality indicator (0 = poor, 1 = excellent)
    /// Based on distance, angle clarity, and coordinate validity
    /// </summary>
    public static float GetBearingQuality(Transform uav, Vector3 targetPosition)
    {
        if (uav == null) return 0f;

        float distance = Vector3.Distance(uav.position, targetPosition);

        // Quality decreases as distance approaches zero or becomes very large
        float distanceQuality = 1f - Mathf.Exp(-distance * 0.1f); // Near penalty
        distanceQuality *= Mathf.Exp(-distance * 0.01f);           // Far penalty

        return Mathf.Clamp01(distanceQuality);
    }
}

// Aerial formation utilities
public static class AerialFormationUtils
{
    /// <summary>
    /// Calculate desired formation position relative to leader
    /// </summary>
    public static Vector3 GetFormationPosition(Transform leader, int agentIndex, int totalAgents, float formationRadius)
    {
        if (leader == null) return Vector3.zero;

        // Prevent division by zero
        if (totalAgents <= 0) totalAgents = 1;

        // Circular formation around leader
        float angle = (agentIndex / (float)totalAgents) * 360f * Mathf.Deg2Rad;

        Vector3 offset = new Vector3(
            Mathf.Sin(angle) * formationRadius,
            0f, // Same altitude as leader
            Mathf.Cos(angle) * formationRadius
        );

        // Transform offset to world space relative to leader
        return leader.position + leader.TransformDirection(offset);
    }

    /// <summary>
    /// Calculate V-formation position (like birds)
    /// </summary>
    public static Vector3 GetVFormationPosition(Transform leader, int agentIndex, float spacing)
    {
        if (leader == null) return Vector3.zero;
        if (agentIndex == 0) return leader.position; // Leader stays in place

        // Alternate left/right sides
        float side = (agentIndex % 2 == 1) ? 1f : -1f;
        int row = (agentIndex + 1) / 2;

        Vector3 offset = new Vector3(
            side * spacing * row * 0.7f, // Slightly closer horizontally
            -spacing * row * 0.3f,       // Slightly lower
            -spacing * row               // Behind leader
        );

        return leader.position + leader.TransformDirection(offset);
    }

    /// <summary>
    /// Calculate line abreast formation position
    /// </summary>
    public static Vector3 GetLineAbreastPosition(Transform leader, int agentIndex, int totalAgents, float spacing)
    {
        if (leader == null) return Vector3.zero;
        if (totalAgents <= 0) totalAgents = 1;

        // Center the formation around the leader
        float totalWidth = (totalAgents - 1) * spacing;
        float startOffset = -totalWidth * 0.5f;
        float xOffset = startOffset + (agentIndex * spacing);

        Vector3 offset = new Vector3(xOffset, 0f, 0f);
        return leader.position + leader.TransformDirection(offset);
    }
}
// <summary>
/// Cached bearing calculations for performance optimization
/// </summary>
public class GPSBearingCache
{
    private const float CACHE_LIFETIME = 1.0f; // or appropriate value
    private struct GPSCachedBearing
    {
        public Vector3 unityBearing;
        public double gpsBearing;
        public double gpsDistance;
        public float timestamp;
        public bool isValid;
        public NavigationMode mode;
    }

    private readonly System.Collections.Generic.Dictionary<string, GPSCachedBearing> gpsCache =
        new System.Collections.Generic.Dictionary<string, GPSCachedBearing>();

    public Vector3 GetCachedRelativeBearing3D(Transform uav, Vector3 targetPosition)
    {
        // Simple implementation - you can enhance this with proper caching
        return AerialBearingCalculations.CalculateRelativeBearing3D(uav, targetPosition);
    }

    

    public Vector3 GetCachedGPSBearing(Transform uav, GPSData targetGPS, GPSSensor gpsSensor, float switchDistance)
    {
        string key = GetGPSCacheKey(uav, targetGPS);
        float currentTime = Time.time;

        if (gpsCache.TryGetValue(key, out GPSCachedBearing cached) &&
            cached.isValid &&
            (currentTime - cached.timestamp) < CACHE_LIFETIME)
        {
            return cached.unityBearing;
        }

        // Calculate new GPS-enhanced bearing
        Vector3 unityPos = GPSCoordinates.GPSToUnityPosition(targetGPS.latitude, targetGPS.longitude, targetGPS.altitude, gpsSensor.OriginGPS);
        Vector3 newBearing = AerialBearingCalculations.CalculateHybridBearing(uav, unityPos, gpsSensor, targetGPS, switchDistance);
        double gpsBearing = AerialBearingCalculations.CalculateGPSBearing(gpsSensor.CurrentGPSData, targetGPS);
        double distance = AerialBearingCalculations.CalculateGPSDistance(gpsSensor.CurrentGPSData, targetGPS);

        gpsCache[key] = new GPSCachedBearing
        {
            unityBearing = newBearing,
            gpsBearing = gpsBearing,
            gpsDistance = distance,
            timestamp = currentTime,
            isValid = true,
            mode = distance > switchDistance ? NavigationMode.GPS : NavigationMode.Unity
        };

        return newBearing;
    }

     /// <summary>
    /// Clean up stale cache entries
    /// </summary>
    public void CleanupCache()
    {
        float currentTime = Time.time;
        List<string> keysToRemove = new List<string>();

        // Find all expired cache entries
        foreach (var entry in gpsCache)
        {
            if (currentTime - entry.Value.timestamp > CACHE_LIFETIME)
            {
                keysToRemove.Add(entry.Key);
            }
        }

        // Remove expired entries
        foreach (string key in keysToRemove)
        {
            gpsCache.Remove(key);
        }

        if (Debug.isDebugBuild && keysToRemove.Count > 0)
        {
            Debug.Log($"GPSBearingCache: Cleaned up {keysToRemove.Count} stale entries");
        }
    }
    private string GetGPSCacheKey(Transform uav, GPSData targetGPS)
    {
        return $"{uav.GetInstanceID()}_{targetGPS.latitude:F6}_{targetGPS.longitude:F6}";
    }
}


