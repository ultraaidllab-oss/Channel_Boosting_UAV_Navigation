using UnityEngine;
using System.Collections.Generic;

public class MovingTargetWithSensors : MonoBehaviour
{
    
    [Header("Sensor Settings")]
    [SerializeField] private bool enableGPS = true;
    [SerializeField] private bool enableIMU = true;

    // Components
    private GPSSensor gpsComponent;
    private IMUSensor imuComponent;

    private TargetPositionRandomizer targetRandomizer;


    // Movement tracking
    private Vector3 lastPosition;
    private Vector3 currentVelocity;

    
    void Start()
    {
        // ✅ Get the TargetPositionRandomizer on same GameObject
        targetRandomizer = GetComponent<TargetPositionRandomizer>();

        if (targetRandomizer == null)
        {
            Debug.LogError($"{name}: MovingTargetWithSensors requires TargetPositionRandomizer component!");
            enabled = false;
            return;
        }

        InitializeSensors();

        lastPosition = transform.position;
    }

    private void InitializeSensors()
    {
        // Initialize GPS
        if (enableGPS)
        {
            gpsComponent = GetComponent<GPSSensor>();
            if (gpsComponent == null)
            {
                gpsComponent = gameObject.AddComponent<GPSSensor>();
            }
        }

        // Initialize IMU
        if (enableIMU)
        {
            imuComponent = GetComponent<IMUSensor>();
            if (imuComponent == null)
            {
                imuComponent = gameObject.AddComponent<IMUSensor>();
            }
        }
    }

    //void Update()
    void FixedUpdate() 
    {
        UpdateSensorData();
    }


    private void UpdateSensorData()
    {
        // Calculate velocity for IMU
        //currentVelocity = (transform.position - lastPosition) / Mathf.Max(Time.deltaTime, 1e-6f);
        currentVelocity = (transform.position - lastPosition) / Mathf.Max(Time.fixedDeltaTime, 1e-6f);
        lastPosition = transform.position;

        // GPS updates automatically based on world position
        // IMU provides motion data that UAVs can use for prediction

        // Optional: Notify UAVs that target has moved significantly
        // This could trigger re-planning or updated target acquisition
    }

    
    // Public methods for UAVs to get sensor data
    public GPSData GetTargetGPSData()
    {
        if (!enableGPS || gpsComponent == null)
            return GPSData.Invalid;

        return gpsComponent.GetGPSForWorldPosition(transform.position);
    }

    public Vector3 GetTargetVelocity()
    {
        return currentVelocity;
    }

    public Vector3 GetTargetDestination()
    {
        // ✅ Read from TargetPositionRandomizer, don't calculate independently
        if (targetRandomizer != null)
            return targetRandomizer.targetDestination;

        return transform.position;
    }

    public float GetMoveSpeed()
    {
        // ✅ Read from TargetPositionRandomizer
        if (targetRandomizer != null)
            return targetRandomizer.moveSpeed;

        return 0f;
    }

    // ===========================
    // NEW API - Boundary Validation
    // ===========================

    /// <summary>
    /// Check if target is in valid boundary space
    /// NEW: Works with unified boundary system
    /// </summary>
    public bool IsInValidSpace()
    {
        if (targetRandomizer == null)
            return true; // Assume valid if no randomizer

        // Try to call the new method if it exists
        // This uses reflection to maintain compatibility
        var method = targetRandomizer.GetType().GetMethod("IsInValidSpace");
        if (method != null)
        {
            return (bool)method.Invoke(targetRandomizer, null);
        }

        // Fallback: assume valid if method doesn't exist (old version)
        return true;
    }

    /// <summary>
    /// Force target to safe position (emergency correction)
    /// NEW: Works with unified boundary system
    /// </summary>
    public void ForceToSafePosition()
    {
        if (targetRandomizer == null)
            return;

        // Try to call the new method if it exists
        var method = targetRandomizer.GetType().GetMethod("ForceToSafePosition");
        if (method != null)
        {
            method.Invoke(targetRandomizer, null);
            Debug.Log($"[{name}] Forced to safe position");
        }
    }

    /// <summary>
    /// Get boundary manager reference (if using new system)
    /// </summary>
    public UnifiedBoundaryManager GetBoundaryManager()
    {
        if (targetRandomizer == null)
            return null;

        // Try to get the boundary manager if it exists
        var method = targetRandomizer.GetType().GetMethod("GetBoundaryManager");
        if (method != null)
        {
            return (UnifiedBoundaryManager)method.Invoke(targetRandomizer, null);
        }

        return null;
    }

    // ===========================
    // VALIDATION & DEBUG
    // ===========================

    /// <summary>
    /// Validate target configuration at runtime
    /// </summary>
    public bool ValidateConfiguration()
    {
        bool isValid = true;

        if (targetRandomizer == null)
        {
            Debug.LogError($"[{name}] No TargetPositionRandomizer found!");
            isValid = false;
        }

        if (enableGPS && gpsComponent == null)
        {
            Debug.LogWarning($"[{name}] GPS enabled but component missing!");
            isValid = false;
        }

        if (enableIMU && imuComponent == null)
        {
            Debug.LogWarning($"[{name}] IMU enabled but component missing!");
            isValid = false;
        }

        // Check if using new boundary system
        var boundaryMgr = GetBoundaryManager();
        if (boundaryMgr != null)
        {
            Debug.Log($"[{name}] ✅ Using unified boundary system");
        }
        else
        {
            Debug.LogWarning($"[{name}] Not using unified boundary system (old version?)");
        }

        return isValid;
    }

    /// <summary>
    /// Get sensor status for debugging
    /// </summary>
    public string GetSensorStatus()
    {
        return $"GPS: {(enableGPS ? "ON" : "OFF")}, " +
               $"IMU: {(enableIMU ? "ON" : "OFF")}, " +
               $"Velocity: {currentVelocity.magnitude:F2} m/s, " +
               $"Valid Space: {IsInValidSpace()}";
    }

    // ===========================
    // GIZMOS - Visual Debugging
    // ===========================

    void OnDrawGizmos()
    {
        if (!Application.isPlaying || targetRandomizer == null)
            return;

        // Draw velocity vector
        if (currentVelocity.magnitude > 0.1f)
        {
            Gizmos.color = Color.cyan;
            Gizmos.DrawRay(transform.position, currentVelocity.normalized * 2f);
        }

        // Draw destination line
        Vector3 destination = GetTargetDestination();
        /*if (destination != transform.position)
        {
            Gizmos.color = new Color(1f, 1f, 0f, 0.5f);
            Gizmos.DrawLine(transform.position, destination);
        }*/

        // Draw sensor status
        Gizmos.color = IsInValidSpace() ? Color.green : Color.red;
        Gizmos.DrawWireSphere(transform.position, 0.5f);
    }

    void OnDrawGizmosSelected()
    {
        // Draw sensor range (example)
        Gizmos.color = new Color(0f, 1f, 1f, 0.2f);
        Gizmos.DrawWireSphere(transform.position, 10f); // GPS range visualization
    }

}
