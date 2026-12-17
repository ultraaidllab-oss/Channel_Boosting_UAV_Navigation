using UnityEngine;
using UnityEngine.Events;
using System.Linq;

[System.Serializable]
public class IMUDataEvent : UnityEvent<Vector3, Vector3, Vector3> { }

public class IMUSensor : MonoBehaviour
{
    private Rigidbody UAVRigidbody; // Reference to the Rigidbody
    private Vector3 lastVelocity; // Store the previous velocity for calculating acceleration
    private Vector3 lastAngularVelocity; // Store the previous angular velocity for changes
    private Quaternion lastRotation; // Store the previous rotation for orientation tracking

    [Header("IMU Output Data")]
    public Vector3 linearAcceleration; // Simulated acceleration (m/s^2) - includes gravity
    public Vector3 angularVelocity; // Simulated angular velocity (rad/s)
    public Quaternion orientation; // Orientation (quaternion)
    public Vector3 eulerAngles; // Euler angles (roll, pitch, yaw)

    [Header("IMU Settings")]
    public float accelerometerNoise = 0.02f; // Realistic accelerometer noise (m/s^2)
    public float gyroscopeNoise = 0.01f; // Realistic gyroscope noise (rad/s)
    public float linearScale = 1f;
    public bool useLocalCoordinates = true; // IMUs typically work in local coordinate system

    [Header("Events")]
    public IMUDataEvent OnIMUDataUpdated = new IMUDataEvent();


    [Header("References")]
    public PIEAS_UAV PIEAS_UAV;

    void Start()
    {
        // Get the Rigidbody component for physics-based calculations
        UAVRigidbody = GetComponent<Rigidbody>();

        if (UAVRigidbody == null)
        {
            Debug.LogError("IMUSensor: No Rigidbody found on " + gameObject.name);
            return;
        }

        // Log initial Rigidbody data
        // Debug.Log("Initial Linear Velocity: " + UAVRigidbody.linearVelocity);
        // Debug.Log("Initial Angular Velocity: " + UAVRigidbody.angularVelocity);

        // Initialize variables
        lastVelocity = UAVRigidbody.linearVelocity;
        lastAngularVelocity = UAVRigidbody.angularVelocity;
        lastRotation = transform.rotation;

        // Find and reference the agent's script
        /*if (PIEAS_UAV == null)
        {
            PIEAS_UAV = FindFirstObjectByType<PIEAS_UAV>();
            if (PIEAS_UAV == null)
            {
                Debug.LogWarning("IMUSensor: PIEAS_UAV script not found");
            }
        }*/

        // Only use a UAV on this object or its parent — never a scene-wide search.
        // On targets this stays null, which is correct.
        if (PIEAS_UAV == null)
            PIEAS_UAV = GetComponentInParent<PIEAS_UAV>();
    }

    void FixedUpdate()
    {
        if (UAVRigidbody == null) return;

        // Calculate linear acceleration: (current velocity - last velocity) / time
        Vector3 dynamicAcceleration = (UAVRigidbody.linearVelocity - lastVelocity) / Time.fixedDeltaTime;

        // CLAMP ACCELERATION TO REALISTIC VALUES FIRST
        dynamicAcceleration = Vector3.ClampMagnitude(dynamicAcceleration, 500f); // 50G limit

        // Add gravity to simulate what a real IMU would measure
        Vector3 gravityInLocalFrame;
        if (useLocalCoordinates)
        {
            // Transform gravity to local coordinate system
            gravityInLocalFrame = transform.InverseTransformDirection(Physics.gravity);
            linearAcceleration = transform.InverseTransformDirection(dynamicAcceleration) - gravityInLocalFrame;
        }
        else
        {
            linearAcceleration = dynamicAcceleration - Physics.gravity;
        }

        // CLAMP FINAL ACCELERATION TOO
        //linearAcceleration = Vector3.ClampMagnitude(linearAcceleration, 100f); // 10G limit for IMU output
       
        // IMPROVED: More robust final clamping with explicit magnitude check
        float accelMagnitude = linearAcceleration.magnitude;
        if (accelMagnitude > 100f)
        {
            linearAcceleration = (linearAcceleration / accelMagnitude) * 100f; // Ensure exactly 100f max
        }


        // Add realistic Gaussian noise to acceleration
        linearAcceleration += new Vector3(
            GaussianRandom() * accelerometerNoise,
            GaussianRandom() * accelerometerNoise,
            GaussianRandom() * accelerometerNoise
        );

        // Angular velocity: Use the Rigidbody's angular velocity
        Vector3 rawAngularVelocity;
        if (useLocalCoordinates)
        {
            rawAngularVelocity = transform.InverseTransformDirection(UAVRigidbody.angularVelocity);
        }
        else
        {
            rawAngularVelocity = UAVRigidbody.angularVelocity;
        }

        // CLAMP ANGULAR VELOCITY TO REALISTIC VALUES
        //angularVelocity = Vector3.ClampMagnitude(rawAngularVelocity, 50f); // 50 rad/s limit
        
        // IMPROVED: More robust angular velocity clamping
        float angVelMagnitude = rawAngularVelocity.magnitude;
        if (angVelMagnitude > 50f)
        {
            angularVelocity = (rawAngularVelocity / angVelMagnitude) * 50f; // Ensure exactly 50f max
        }
        else
        {
            angularVelocity = rawAngularVelocity;
        }


        // Add realistic Gaussian noise to angular velocity
        angularVelocity += new Vector3(
            GaussianRandom() * gyroscopeNoise,
            GaussianRandom() * gyroscopeNoise,
            GaussianRandom() * gyroscopeNoise
        );

        // Orientation: Use the GameObject's rotation
        orientation = transform.rotation;

        // Convert Quaternion to Euler angles (in degrees)
        eulerAngles = orientation.eulerAngles;

        // Update last values for next frame
        lastVelocity = UAVRigidbody.linearVelocity;
        lastAngularVelocity = UAVRigidbody.angularVelocity;
        lastRotation = transform.rotation;

        // Debug IMU data (reduce frequency to avoid spam)
        if (Time.fixedTime % 1.0f < Time.fixedDeltaTime)
        {
            // Debug.Log($"IMU - Accel: {linearAcceleration:F3}, AngVel: {angularVelocity:F3}, Euler: {eulerAngles:F1}");
        }

        // Send data to UAV controller (if method exists)
        /*if (PIEAS_UAV != null)
        {
            try
            {
                // PIEAS_UAV.ReceiveIMUData(eulerAngles, linearAcceleration);
                PIEAS_UAV.ReceiveIMUData(eulerAngles, linearAcceleration, angularVelocity);
            }
            catch (System.Exception)
            {
                // Method doesn't exist, but that's okay - we're using events instead
            }
        }*/
        

        // Send data via events (more flexible)
        OnIMUDataUpdated.Invoke(eulerAngles, linearAcceleration, angularVelocity);
    }

    // Generate Gaussian random numbers for more realistic noise
    private float GaussianRandom()
    {
        float u1 = Random.Range(0.001f, 0.999f);
        float u2 = Random.Range(0.001f, 0.999f);
        return Mathf.Sqrt(-2 * Mathf.Log(u1)) * Mathf.Cos(2 * Mathf.PI * u2);
    }

    // Optional: Method to get IMU data in a structured format
    public IMUData GetIMUData()
    {
        return new IMUData
        {
            acceleration = linearAcceleration,
            angularVelocity = angularVelocity,
            orientation = orientation,
            eulerAngles = eulerAngles,
            timestamp = Time.time
        };
    }
}

// Optional: Structured data class for IMU readings
[System.Serializable]
public class IMUData
{
    public Vector3 acceleration;
    public Vector3 angularVelocity;
    public Quaternion orientation;
    public Vector3 eulerAngles;
    public float timestamp;
}